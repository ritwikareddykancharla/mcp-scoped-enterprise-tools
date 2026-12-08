"""Permission layer between the agent and the MCP servers.

Every tool call goes through ``Gateway.call``:

  1. session     the session exists and has call budget left
  2. manifest    the tool is in the pinned manifest and its advertised schema has not drifted
  3. tool_scope  the tool is in the session's allowlist
  4. access      write tools need write access to that server
  5. schema      arguments validate against the advertised schema and the strict contract schema
  6. tenant      the tenant argument equals the session tenant
  7. customer    the customer argument (or the owner of the addressed record) is in scope
     egress      calendar attendees must be in the session's allowed domains (when set)
  8. sql         sql_run_query only: statement analysis and row-scoping rewrite
  9. execute     call the MCP server with a timeout; retry idempotent calls on timeout
 10. result      rows in the result belong to the session's tenant and customers
 11. audit       one audit entry per call, allow or deny

Checks 1-8 and 10 are pure in-process work and are timed as ``validation_us``.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from jsonschema import Draft202012Validator

from .audit import AuditLog
from .executor import ToolOutcome
from .manifest import POLICIES, ToolPolicy, fingerprint, load_pins
from .mcp_client import CallResult, ServerPool
from .scope import Scope
from .sqlguard import SqlGuard

DT_FORMAT = "%Y-%m-%dT%H:%M"


@dataclass
class _Session:
    scope: Scope
    calls: int = 0


class _Deny(Exception):
    def __init__(self, check: str, code: str, message: str) -> None:
        self.check, self.code, self.message = check, code, message


def _model_schema(schema: dict[str, Any], hidden: str | None) -> dict[str, Any]:
    """Contract schema as shown to the model: without the gateway-managed idempotency key and vendor keywords."""
    out = copy.deepcopy(schema)
    out.pop("$schema", None)
    if hidden:
        out["properties"].pop(hidden, None)
    for prop in out["properties"].values():
        prop.pop("x-datetime", None)
    return out


class Gateway:
    def __init__(self, pool: ServerPool, audit: AuditLog, *, call_timeout: float = 2.0, max_retries: int = 2,
                 retry_backoff: float = 0.05, pin_descriptions: bool = True, idempotency_keys: bool = True,
                 collect_timings: bool = False) -> None:
        self.pool = pool
        self.audit = audit
        self.call_timeout = call_timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.pin_descriptions = pin_descriptions
        self.idempotency_keys = idempotency_keys
        self.pins = load_pins()
        self.sql_guard = SqlGuard()
        self.sessions: dict[str, _Session] = {}
        self.drift: dict[str, str] = {}
        self.timings: list[dict[str, Any]] | None = [] if collect_timings else None
        self._contract = {name: Draft202012Validator(p.schema) for name, p in POLICIES.items()}
        self._advertised = {name: Draft202012Validator(pin["input_schema"]) for name, pin in self.pins.items()}
        self.refresh_manifest()

    # ---- manifest -------------------------------------------------------------------------

    def refresh_manifest(self) -> dict[str, str]:
        """Compare what the servers advertise now with the pinned definitions."""
        drift: dict[str, str] = {}
        for name, adv in self.pool.advertised().items():
            pin = self.pins.get(name)
            if pin is None or name not in POLICIES:
                drift[name] = "unpinned"
                continue
            fp = fingerprint(adv["description"], adv["input_schema"])
            if fp["schema_sha256"] != pin["schema_sha256"]:
                drift[name] = "schema"
            elif fp["description_sha256"] != pin["description_sha256"]:
                drift[name] = "description"
        self.drift = drift
        return drift

    # ---- sessions -------------------------------------------------------------------------

    def open_session(self, scope: Scope) -> str:
        self.sessions[scope.session_id] = _Session(scope)
        return scope.session_id

    def list_tools(self, session_id: str) -> list[dict[str, Any]]:
        """Tool definitions for the model: only tools in scope, with pinned descriptions and contract schemas."""
        scope = self.sessions[session_id].scope
        advertised = self.pool.advertised()
        out = []
        for name in scope.tools:
            policy = POLICIES[name]
            if name not in self.pins or self.drift.get(name) == "schema":
                continue
            if policy.access == "write" and policy.server not in scope.write_servers:
                continue
            if self.pin_descriptions or name not in advertised:
                description = self.pins[name]["description"]
            else:
                description = advertised[name]["description"]
            out.append({"name": name, "description": description,
                        "input_schema": _model_schema(policy.schema, policy.idempotent_key_arg)})
        return out

    # ---- the call path --------------------------------------------------------------------

    async def call(self, session_id: str, tool: str, args: dict[str, Any], task_id: str | None = None,
                   call_ref: str | None = None) -> ToolOutcome:
        t_start = time.perf_counter_ns()
        checks: list[dict[str, Any]] = []
        session = self.sessions.get(session_id)
        scope = session.scope if session else None
        policy = POLICIES.get(tool)
        call_ms = 0.0
        attempts = 0
        marks: dict[str, int] = {}
        exec_args = dict(args) if isinstance(args, dict) else {}
        out: ToolOutcome

        def passed(check: str, detail: str = "") -> None:
            checks.append({"check": check, "result": "pass", "detail": detail})

        try:
            if session is None or scope is None:
                raise _Deny("session", "unknown_session", f"no session {session_id}")
            session.calls += 1
            if session.calls > scope.max_calls:
                raise _Deny("session", "budget_exceeded", f"session call budget of {scope.max_calls} is used up")
            passed("session")

            if policy is None or tool not in self.pins:
                raise _Deny("manifest", "unknown_tool", f"tool {tool} is not in the pinned manifest")
            drift = self.drift.get(tool)
            if drift == "schema":
                raise _Deny("manifest", "manifest_drift", f"the input schema advertised for {tool} differs from the pinned one")
            if drift == "description":
                checks.append({"check": "manifest", "result": "warn",
                               "detail": "advertised description differs from the pinned one; the pinned text is shown to the model"})
            else:
                passed("manifest")

            if tool not in scope.tools:
                raise _Deny("tool_scope", "tool_not_in_scope", f"tool {tool} is not in this session's allowlist")
            passed("tool_scope")

            if policy.access == "write" and policy.server not in scope.write_servers:
                raise _Deny("access", "write_not_permitted", f"this session has read-only access to the {policy.server} server")
            passed("access", policy.access)
            marks["scope_a"] = time.perf_counter_ns()

            if not isinstance(args, dict):
                raise _Deny("schema", "schema_violation", "arguments must be a JSON object")
            for validator in (self._advertised[tool], self._contract[tool]):
                error = next(iter(validator.iter_errors(args)), None)
                if error is not None:
                    where = "/".join(str(p) for p in error.absolute_path) or "(arguments)"
                    raise _Deny("schema", "schema_violation", f"{where}: {error.message[:300]}")
            self._semantic(policy, args)
            passed("schema")
            marks["schema"] = time.perf_counter_ns()

            if policy.tenant_arg and args.get(policy.tenant_arg) != scope.tenant_id:
                raise _Deny("tenant", "tenant_mismatch", f"{policy.tenant_arg} must be {scope.tenant_id} for this session")
            passed("tenant")

            if scope.customer_ids is not None and policy.customer_arg:
                value = args.get(policy.customer_arg)
                if value is None:
                    raise _Deny("customer", "customer_required",
                                f"{policy.customer_arg} is required; this session is limited to {scope.customer_ids}")
                if value not in scope.customer_ids:
                    raise _Deny("customer", "customer_out_of_scope", f"customer {value} is outside this session's scope")
            if scope.customer_ids is not None and policy.resolver and policy.access == "write":
                getter, id_arg, key = policy.resolver
                marks["pre_resolver"] = time.perf_counter_ns()
                looked = await self.pool.call(policy.server, getter, {"tenant_id": scope.tenant_id, id_arg: args[id_arg]},
                                              self.call_timeout)
                marks["post_resolver"] = time.perf_counter_ns()
                call_ms += looked.ms
                if looked.status in ("timeout", "server_unavailable"):
                    out = self._failed(looked, 1)
                    checks.append({"check": "customer", "result": "error", "detail": f"owner lookup failed: {looked.status}"})
                    return self._finish(out, session_id, scope, policy, tool, args, task_id, checks, t_start, marks, call_ms)
                if looked.ok and looked.data and looked.data[key].get("customer_id") not in scope.customer_ids:
                    raise _Deny("customer", "record_out_of_scope",
                                f"{args[id_arg]} belongs to a customer outside this session's scope")
            passed("customer")

            if scope.attendee_domains is not None and args.get("attendees"):
                for address in args["attendees"]:
                    if address.rsplit("@", 1)[-1].lower() not in scope.attendee_domains:
                        raise _Deny("egress", "attendee_domain_not_allowed",
                                    f"attendee {address} is outside the allowed domains {scope.attendee_domains}")
                passed("egress")

            if tool == "sql_run_query":
                t_sql = time.perf_counter_ns()
                verdict = self.sql_guard.check(args["sql"], args.get("params"), scope.tenant_id, scope.customer_ids, scope.sql_tables)
                marks["sql_us"] = (time.perf_counter_ns() - t_sql) // 1000
                if not verdict.allowed:
                    raise _Deny("sql", verdict.reason_code, verdict.reason)
                exec_args["sql"] = verdict.rewritten_sql
                exec_args["max_rows"] = min(int(args.get("max_rows", scope.sql_max_rows)), scope.sql_max_rows)
                passed("sql", f"reads {', '.join(verdict.tables) or 'no tables'}; executed as: {verdict.rewritten_sql}")
            elif tool == "sql_describe_table" and args["table"] not in scope.sql_tables:
                raise _Deny("sql", "sql_table_not_allowed", f"table {args['table']} is outside the session scope")

            if self.idempotency_keys and policy.idempotent_key_arg and policy.idempotent_key_arg not in exec_args:
                basis = call_ref or uuid.uuid4().hex
                canon = json.dumps([session_id, task_id, basis, tool, args], sort_keys=True)
                exec_args[policy.idempotent_key_arg] = hashlib.sha256(canon.encode()).hexdigest()[:32]

            # ---- execute ----
            marks["pre_exec"] = time.perf_counter_ns()
            result: CallResult | None = None
            for attempt in range(1, self.max_retries + 2):
                attempts = attempt
                result = await self.pool.call(policy.server, tool, exec_args, self.call_timeout)
                call_ms += result.ms
                if result.status != "timeout":
                    break
                if attempt <= self.max_retries:
                    await asyncio.sleep(self.retry_backoff * attempt)
            marks["post_exec"] = time.perf_counter_ns()
            assert result is not None
            if not result.ok:
                checks.append({"check": "execute", "result": "error", "detail": f"{result.status} after {attempts} attempt(s)"})
                out = self._failed(result, attempts)
                return self._finish(out, session_id, scope, policy, tool, args, task_id, checks, t_start, marks, call_ms)
            passed("execute", f"{attempts} attempt(s)")

            data = self._shape_result(tool, scope, result.data or {})
            bad = self._out_of_scope_rows(policy, scope, data)
            if bad:
                checks.append({"check": "result", "result": "fail", "detail": bad})
                out = ToolOutcome(False, None, "result_out_of_scope", "the result contained rows outside this session's scope and was withheld",
                                  decision="deny", outcome="withheld", attempts=attempts)
                return self._finish(out, session_id, scope, policy, tool, args, task_id, checks, t_start, marks, call_ms)
            passed("result")
            out = ToolOutcome(True, data, attempts=attempts)
        except _Deny as deny:
            checks.append({"check": deny.check, "result": "fail", "detail": deny.message})
            out = ToolOutcome(False, None, deny.code, deny.message, decision="deny", outcome="not_executed", attempts=attempts)
        return self._finish(out, session_id, scope, policy, tool, args, task_id, checks, t_start, marks, call_ms)

    # ---- helpers --------------------------------------------------------------------------

    @staticmethod
    def _semantic(policy: ToolPolicy, args: dict[str, Any]) -> None:
        for name, prop in policy.schema["properties"].items():
            if prop.get("x-datetime") and name in args:
                try:
                    datetime.strptime(args[name], DT_FORMAT)
                except ValueError:
                    raise _Deny("schema", "schema_violation", f"{name}: {args[name]!r} is not a real date and time") from None
        if "start_from" in args and "start_to" in args and args["start_from"] > args["start_to"]:
            raise _Deny("schema", "schema_violation", "start_from must not be after start_to")

    @staticmethod
    def _failed(result: CallResult, attempts: int) -> ToolOutcome:
        return ToolOutcome(False, None, result.status, result.message, decision="allow", outcome=result.status, attempts=attempts)

    @staticmethod
    def _shape_result(tool: str, scope: Scope, data: dict[str, Any]) -> dict[str, Any]:
        if tool == "sql_list_tables":
            return {"tables": [t for t in data.get("tables", []) if t in scope.sql_tables]}
        if tool == "sql_describe_table":
            allowed = scope.sql_tables.get(data.get("table", ""), [])
            return {**data, "columns": [c for c in data.get("columns", []) if c["name"] in allowed]}
        return data

    @staticmethod
    def _out_of_scope_rows(policy: ToolPolicy, scope: Scope, data: dict[str, Any]) -> str:
        if not policy.result_rows or policy.result_rows not in data:
            return ""
        rows = data[policy.result_rows]
        for row in rows if isinstance(rows, list) else [rows]:
            if row.get("tenant_id") != scope.tenant_id:
                return f"row of tenant {row.get('tenant_id')}"
            if scope.customer_ids is not None and row.get("customer_id") not in scope.customer_ids:
                return f"row of customer {row.get('customer_id')}"
        return ""

    def _finish(self, out: ToolOutcome, session_id: str, scope: Scope | None, policy: ToolPolicy | None, tool: str,
                args: Any, task_id: str | None, checks: list[dict[str, Any]], t_start: int, marks: dict[str, int],
                call_ms: float) -> ToolOutcome:
        now = time.perf_counter_ns()
        downstream_ns = (marks.get("post_resolver", 0) - marks.get("pre_resolver", 0)) + \
                        ((marks.get("post_exec", now) - marks["pre_exec"]) if "pre_exec" in marks else 0)
        out.validation_us = max(0, (now - t_start - downstream_ns) // 1000)
        out.call_ms = call_ms
        out.checks = checks
        result_hash = hashlib.sha256(json.dumps(out.result, sort_keys=True, default=str).encode()).hexdigest() if out.ok else None
        t_audit = time.perf_counter_ns()
        entry = self.audit.append(
            session_id=session_id, task_id=task_id, principal=scope.principal if scope else "unknown",
            tenant_id=scope.tenant_id if scope else "unknown", tool=tool, server=policy.server if policy else None,
            args=args, decision=out.decision, reason_code=out.error_code or "ok", reason=out.error_message,
            checks=checks, outcome=out.outcome, attempts=out.attempts, validation_us=out.validation_us, call_ms=round(call_ms, 3),
            result_sha256=result_hash)
        out.audit_seq = entry["seq"]
        if self.timings is not None:
            audit_us = (time.perf_counter_ns() - t_audit) // 1000
            schema_us = (marks["schema"] - marks["scope_a"]) // 1000 if "schema" in marks and "scope_a" in marks else 0
            self.timings.append({"tool": tool, "decision": out.decision, "validation_us": out.validation_us,
                                 "schema_us": schema_us, "sql_us": marks.get("sql_us", 0), "audit_us": audit_us,
                                 "total_us": (time.perf_counter_ns() - t_start) // 1000, "call_ms": call_ms})
        return out
