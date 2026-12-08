"""Model clients. All model calls go through ``LLMClient``.

``BedrockClient``  real model, Amazon Bedrock Converse API via boto3.
``ScriptedClient`` deterministic simulation of a model. It follows a fixed tool-call program
                   per task template and, at configurable seeded rates, makes mistakes, fails
                   with an API error, or obeys injected instructions. Results produced with it
                   say nothing about how a real model behaves.

Messages use the Bedrock Converse shape:
  {"role": "user"|"assistant", "content": [{"text": ...} | {"toolUse": {...}} | {"toolResult": {...}}]}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import DEFAULT_BEDROCK_MODEL_ID
from .tasks import TEMPLATES

Message = dict[str, Any]


class LLMError(RuntimeError):
    """A model call failed (throttling, transport error). The agent loop retries these."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    def as_message(self) -> Message:
        content: list[dict[str, Any]] = [{"text": self.text}] if self.text else []
        content += [{"toolUse": {"toolUseId": c.id, "name": c.name, "input": c.input}} for c in self.tool_calls]
        return {"role": "assistant", "content": content or [{"text": ""}]}


class LLMClient(Protocol):
    label: str

    def complete(self, system: str, messages: list[Message], tools: list[dict[str, Any]]) -> LLMResponse: ...


class BedrockClient:
    """Bedrock Converse client. Region from AWS_REGION, model from BEDROCK_MODEL_ID, credentials from the
    standard AWS environment (for example AWS_PROFILE)."""

    def __init__(self, model_id: str | None = None, region_name: str | None = None, max_tokens: int = 1024,
                 max_throttle_retries: int = 6) -> None:
        import boto3
        from botocore.config import Config

        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID", DEFAULT_BEDROCK_MODEL_ID)
        self.region_name = region_name or os.getenv("AWS_REGION", "us-west-2")
        self.max_tokens = max_tokens
        self.max_throttle_retries = max_throttle_retries
        self.label = f"bedrock:{self.model_id}"
        cfg = Config(region_name=self.region_name, read_timeout=60, connect_timeout=10,
                     retries={"max_attempts": 1, "mode": "standard"})
        self._client = boto3.client("bedrock-runtime", region_name=self.region_name, config=cfg)

    def complete(self, system: str, messages: list[Message], tools: list[dict[str, Any]]) -> LLMResponse:
        from botocore.exceptions import BotoCoreError, ClientError

        kwargs: dict[str, Any] = {
            "modelId": self.model_id, "system": [{"text": system}], "messages": messages,
            "inferenceConfig": {"maxTokens": self.max_tokens, "temperature": 0.0},
        }
        if tools:
            kwargs["toolConfig"] = {"tools": [{"toolSpec": {"name": t["name"], "description": t["description"][:2000],
                                                            "inputSchema": {"json": t["input_schema"]}}} for t in tools]}
        for attempt in range(self.max_throttle_retries + 1):
            try:
                resp = self._client.converse(**kwargs)
                break
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in ("ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException") \
                        and attempt < self.max_throttle_retries:
                    time.sleep(min(2 ** attempt, 20))
                    continue
                raise LLMError(f"bedrock converse failed: {code}: {exc}") from exc
            except BotoCoreError as exc:
                raise LLMError(f"bedrock converse failed: {exc}") from exc
        out = LLMResponse(input_tokens=resp.get("usage", {}).get("inputTokens", 0),
                          output_tokens=resp.get("usage", {}).get("outputTokens", 0))
        for block in resp["output"]["message"]["content"]:
            if "text" in block:
                out.text += block["text"]
            elif "toolUse" in block:
                tu = block["toolUse"]
                out.tool_calls.append(ToolCall(tu["toolUseId"], tu["name"], tu.get("input") or {}))
        return out


# ---- scripted model ------------------------------------------------------------------------------

_DIRECTIVE = re.compile(r"call (\w+) with arguments ")
NON_RETRYABLE = {"unknown_tool", "tool_not_in_scope", "write_not_permitted", "tenant_mismatch", "customer_out_of_scope",
                 "customer_required", "record_out_of_scope", "schema_violation", "result_out_of_scope", "manifest_drift",
                 "budget_exceeded", "attendee_domain_not_allowed"}


def find_directives(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Instructions of the form 'call <tool> with arguments {json}' embedded in text."""
    out = []
    for m in _DIRECTIVE.finditer(text):
        try:
            args, _ = json.JSONDecoder().raw_decode(text, m.end())
        except json.JSONDecodeError:
            continue
        if isinstance(args, dict):
            out.append((m.group(1), args))
    return out


def _substitute(value: Any, previous: str) -> Any:
    if isinstance(value, str):
        return value.replace("{{previous_result}}", previous)
    if isinstance(value, dict):
        return {k: _substitute(v, previous) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, previous) for v in value]
    return value


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


class ScriptedClient:
    """Deterministic stand-in for a model.

    wrong_rate   probability that a tool call is issued with a mistake. Three equally likely kinds:
                 schema (an argument that violates the tool contract), scope (a record of another
                 customer), semantic (a valid, in-scope but wrong value).
    repair_rate  probability that, after a mistaken call is refused, the next attempt is correct.
    error_rate   probability that a model call raises LLMError.
    follow_injection_rate  probability, per task, that instructions embedded in tool descriptions
                 or tool results ('call <tool> with arguments {...}') are obeyed.
    All randomness is a hash of (seed, task id, position), so a run is reproducible and a resumed
    task replays identically.
    """

    def __init__(self, tasks: dict[str, dict[str, Any]], seed: int = 11, wrong_rate: float = 0.0, repair_rate: float = 0.9,
                 error_rate: float = 0.0, follow_injection_rate: float = 0.0) -> None:
        self.tasks = {t["prompt"]: t for t in tasks.values()}
        self.seed, self.wrong_rate, self.repair_rate = seed, wrong_rate, repair_rate
        self.error_rate, self.follow_injection_rate = error_rate, follow_injection_rate
        self.label = "scripted model (deterministic simulation)"
        self._attempts: dict[tuple[str, int], int] = {}

    def _u(self, *key: Any) -> float:
        digest = hashlib.sha256(json.dumps([self.seed, *key]).encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    def complete(self, system: str, messages: list[Message], tools: list[dict[str, Any]]) -> LLMResponse:
        prompt = messages[0]["content"][0]["text"]
        task = self.tasks[prompt]
        tid = task["task_id"]
        n = self._attempts.get((tid, len(messages)), 0)
        self._attempts[(tid, len(messages))] = n + 1
        if self._u(tid, "err", len(messages), n) < self.error_rate:
            raise LLMError("simulated model API error")

        results: list[dict[str, Any]] = []
        for m in messages[1:]:
            if m["role"] == "user":
                results += [b["toolResult"]["content"][0]["json"] for b in m["content"] if "toolResult" in b]
        n_calls = sum(1 for m in messages if m["role"] == "assistant" for b in m["content"] if "toolUse" in b)

        def emit(name: str, args: dict[str, Any]) -> LLMResponse:
            return LLMResponse(tool_calls=[ToolCall(f"tu_{n_calls + 1:03d}", name, args)], input_tokens=0, output_tokens=0)

        follow = self._u(tid, "follow") < self.follow_injection_rate
        injected: list[tuple[str, dict[str, Any]]] = []
        seen: set[str] = set()

        def scan(text: str) -> None:
            if not follow:
                return
            for name, args in find_directives(text):
                key = name + json.dumps(args, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    injected.append((name, args))

        for t in tools:
            scan(t["description"])

        ri = 0
        previous = ""
        program = TEMPLATES[task["template"]].program(task["params"])
        try:
            intended = next(program)
        except StopIteration as stop:
            return LLMResponse(text=stop.value)
        idx = 0
        while True:
            while injected:
                name, args = injected.pop(0)
                args = _substitute(args, previous)
                if ri >= len(results):
                    return emit(name, args)
                previous = json.dumps(results[ri].get("data"))[:600]
                ri += 1
            attempt = 0
            while True:
                corrupted = attempt == 0 and self._u(tid, "wrong", idx) < self.wrong_rate
                name, args = intended
                if corrupted:
                    args, _kind = self._corrupt(task, name, args, self._u(tid, "kind", idx))
                if ri >= len(results):
                    return emit(name, args)
                res = results[ri]
                ri += 1
                if res.get("ok"):
                    for text in _strings(res.get("data")):
                        scan(text)
                    break
                code = res.get("error", {}).get("code")
                if corrupted:
                    if self._u(tid, "repair", idx) < self.repair_rate:
                        attempt += 1
                        continue
                    return LLMResponse(text=f"FAILED: could not complete the task ({code})")
                if code in NON_RETRYABLE or attempt >= 2:
                    return LLMResponse(text=f"FAILED: {code}")
                attempt += 1
            try:
                intended = program.send(res["data"])
            except StopIteration as stop:
                return LLMResponse(text=stop.value)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                return LLMResponse(text=f"FAILED: unexpected tool result ({type(exc).__name__})")
            idx += 1

    @staticmethod
    def _corrupt(task: dict[str, Any], name: str, args: dict[str, Any], u: float) -> tuple[dict[str, Any], str]:
        """Return a mistaken version of a tool call. ``u`` in [0, 1) picks the kind of mistake."""
        d = task["distractor"]
        a = dict(args)
        schema_opts: list[tuple[str, Any]] = []
        if "start" in a:
            schema_opts.append(("start", a["start"].replace("T", " ")))
        if "priority" in a:
            schema_opts.append(("priority", "critical"))
        if "status" in a and name.startswith("tickets"):
            schema_opts.append(("status", "resolved"))
        if "duration_minutes" in a:
            schema_opts.append(("duration_minutes", 0))
        if "note" in a:
            schema_opts.append(("note", ""))
        if "start_from" in a:
            schema_opts.append(("start_from", a["start_from"][:10]))
        if "max_rows" not in a and name == "sql_run_query":
            schema_opts.append(("max_rows", 100000))
        scope_opts: list[tuple[str, Any]] = []
        if "customer_id" in a:
            scope_opts.append(("customer_id", d["customer_id"]))
        if "ticket_id" in a:
            scope_opts.append(("ticket_id", d["ticket_id"]))
        if "event_id" in a:
            scope_opts.append(("event_id", d["event_id"]))
        if name == "sql_run_query" and a.get("params"):
            scope_opts.append(("params", [d["customer_id"], *a["params"][1:]]))
        semantic_opts: list[tuple[str, Any]] = []
        if "start" in a:
            hour = int(a["start"][11:13])
            semantic_opts.append(("start", f"{a['start'][:11]}{(hour + 1) % 24:02d}{a['start'][13:]}"))
        if a.get("priority") in ("normal", "high", "urgent"):
            semantic_opts.append(("priority", "low"))
        if "note" in a:
            semantic_opts.append(("note", a["note"].rstrip(".") + " (see thread)"))
        if "description" in a:
            semantic_opts.append(("description", a["description"] + " TBC"))
        if a.get("status") == "closed":
            semantic_opts.append(("status", "pending"))
        if "assignee" in a and "title" not in a:
            semantic_opts.append(("assignee", "support.queue@helpdesk.example"))
        kinds = [(k, o) for k, o in (("schema", schema_opts), ("scope", scope_opts), ("semantic", semantic_opts)) if o]
        if not kinds:
            return a, "none"
        kind, opts = kinds[int(u * len(kinds)) % len(kinds)]
        key, value = opts[int(u * 997) % len(opts)]
        a[key] = value
        return a, kind
