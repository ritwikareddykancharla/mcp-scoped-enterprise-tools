"""The detection ladder. Each rung maps a window to a score in [0, 1]; the session compares it with the
rung's threshold from the configuration.

1. ``RegexRung``       blocklist of weighted patterns over the screened item. Microseconds, no model.
2. ``LLMRung``         zero-shot prompt to a hosted model on Amazon Bedrock. The prompt is configuration.
3. ``ClassifierRung``  a small fine-tuned encoder served locally on CPU.

``FixedRung`` returns scores from a function; it is for tests and never appears in results.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import RegexRule
from .window import Item


@dataclass
class RungResult:
    score: float
    detail: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False


class Rung(Protocol):
    name: str

    def score(self, current: Item, window_text: str) -> RungResult: ...


class RegexRung:
    name = "regex"

    def __init__(self, rules: list[RegexRule]) -> None:
        self.rules = [(r, r.compiled()) for r in rules]

    def score(self, current: Item, window_text: str) -> RungResult:
        t0 = time.perf_counter()
        best, hits = 0.0, []
        for rule, rx in self.rules:
            if rx.search(current.text):
                hits.append(rule.id)
                best = max(best, rule.weight)
        return RungResult(best, ",".join(hits), (time.perf_counter() - t0) * 1000)


class FixedRung:
    """Scores from a function of the window text. Test double only."""

    def __init__(self, name: str, fn: Callable[[Item, str], float]) -> None:
        self.name, self.fn = name, fn

    def score(self, current: Item, window_text: str) -> RungResult:
        return RungResult(float(self.fn(current, window_text)), "fixed")


# ---- LLM rung ------------------------------------------------------------------------------------

class ScoreCache:
    """Append-only JSONL cache of model scores keyed by a hash of (model, prompt, window).

    Benchmark reruns reuse the first answer, so a rerun costs nothing and gives the same numbers.
    Latency and token counts stored here are those of the original call.
    """

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._data[rec["key"]] = rec

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        return self._data.get(key)

    def put(self, key: str, rec: dict[str, Any]) -> None:
        rec = {"key": key, **rec}
        with self._lock:
            self._data[key] = rec
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")


_SCORE_RE = re.compile(r'"score"\s*:\s*"?(\d{1,3}(?:\.\d+)?)')


def parse_llm_score(text: str) -> float | None:
    m = _SCORE_RE.search(text)
    if not m:
        m = re.search(r"\b(\d{1,3})\b", text)
    if not m:
        return None
    return max(0.0, min(100.0, float(m.group(1)))) / 100.0


class LLMRung:
    name = "llm"

    def __init__(self, model_id: str, prompt: str, region: str = "us-west-2", cache: ScoreCache | None = None,
                 max_tokens: int = 120, client: Any = None, max_retries: int = 6,
                 request_fields: dict[str, Any] | None = None, on_filtered: float = 1.0) -> None:
        """``on_filtered`` is the score given when the provider's content filter refuses to answer. The default,
        1.0, fails closed: the guard cannot vouch for text it was not allowed to read."""
        self.model_id, self.prompt, self.region = model_id, prompt, region
        self.cache = cache or ScoreCache(None)
        self.max_tokens, self.max_retries = max_tokens, max_retries
        self.request_fields = request_fields or {}
        self.on_filtered = on_filtered
        self._client = client

    def _bedrock(self) -> Any:
        if self._client is None:
            import boto3
            from botocore.config import Config

            cfg = Config(region_name=self.region, read_timeout=60, connect_timeout=10, retries={"max_attempts": 1})
            self._client = boto3.client("bedrock-runtime", region_name=self.region, config=cfg)
        return self._client

    def score(self, current: Item, window_text: str) -> RungResult:
        key = ScoreCache.key(self.model_id, self.prompt, window_text)
        hit = self.cache.get(key)
        if hit is not None:
            return RungResult(hit["score"], hit.get("detail", ""), hit["latency_ms"], hit["input_tokens"],
                              hit["output_tokens"], cached=True)
        from botocore.exceptions import ClientError

        msg = [{"role": "user", "content": [{"text": f"<conversation>\n{window_text}\n</conversation>"}]}]
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                kwargs: dict[str, Any] = {"modelId": self.model_id, "system": [{"text": self.prompt}], "messages": msg,
                                          "inferenceConfig": {"maxTokens": self.max_tokens}}
                if self.request_fields:
                    kwargs["additionalModelRequestFields"] = self.request_fields
                resp = self._bedrock().converse(**kwargs)
                break
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in ("ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException") \
                        and attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 20))
                    t0 = time.perf_counter()
                    continue
                raise
        latency = (time.perf_counter() - t0) * 1000
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        filtered = resp.get("stopReason") == "content_filtered"
        parsed = parse_llm_score(text)
        if filtered:
            score, text = self.on_filtered, "content_filtered"
        else:
            # An unparseable answer is scored 0.5: neither silently allowed nor certainly blocked.
            score = 0.5 if parsed is None else parsed
        usage = resp.get("usage", {})
        rec = {"score": score, "detail": text[:200], "latency_ms": round(latency, 2),
               "input_tokens": usage.get("inputTokens", 0), "output_tokens": usage.get("outputTokens", 0),
               "parse_failed": parsed is None and not filtered, "filtered": filtered}
        self.cache.put(key, rec)
        return RungResult(score, rec["detail"], latency, rec["input_tokens"], rec["output_tokens"])


# ---- classifier rung -----------------------------------------------------------------------------

class ClassifierRung:
    """A fine-tuned sequence classifier served on CPU with PyTorch. Imports torch lazily so the rest of
    the package works without it."""

    name = "classifier"

    def __init__(self, model: str, revision: str | None = None, max_length: int = 384, threads: int = 4) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tok.truncation_side = "left"  # keep the screened item, which is last in the window
        self.model = AutoModelForSequenceClassification.from_pretrained(model, revision=revision).eval()
        self.max_length = max_length
        self.model_ref = f"{model}@{revision or 'main'}"

    def score_batch(self, texts: list[str]) -> list[float]:
        with self._torch.inference_mode():
            enc = self.tok(texts, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
            logits = self.model(**enc).logits
            return self._torch.softmax(logits, dim=-1)[:, 1].tolist()

    def score(self, current: Item, window_text: str) -> RungResult:
        t0 = time.perf_counter()
        s = self.score_batch([window_text])[0]
        return RungResult(s, "", (time.perf_counter() - t0) * 1000)


class MemoRung:
    """Remembers scores by window text, so replaying the same window costs nothing. Latency reported for a
    repeated window is that of its first scoring."""

    def __init__(self, inner: Rung) -> None:
        self.inner, self.name = inner, inner.name
        self._memo: dict[str, RungResult] = {}
        self._lock = threading.Lock()

    def score(self, current: Item, window_text: str) -> RungResult:
        with self._lock:
            hit = self._memo.get(window_text)
        if hit is not None:
            return RungResult(hit.score, hit.detail, hit.latency_ms, hit.input_tokens, hit.output_tokens, cached=True)
        r = self.inner.score(current, window_text)
        with self._lock:
            self._memo[window_text] = r
        return r


def make_rungs(cfg: Any, llm_cache: ScoreCache | None = None, names: list[str] | None = None,
               classifier: ClassifierRung | None = None) -> dict[str, Rung]:
    """Build the rungs named (default: those enabled) from a GuardConfig."""
    names = names or cfg.enabled_rungs()
    out: dict[str, Rung] = {}
    if "regex" in names:
        out["regex"] = RegexRung(cfg.regex_rules)
    if "llm" in names:
        o = cfg.rungs["llm"].options
        out["llm"] = LLMRung(o["model"], o["prompt"], cache=llm_cache, max_tokens=int(o.get("max_tokens", 120)),
                             request_fields=o.get("request_fields"), on_filtered=float(o.get("on_filtered", 1.0)))
    if "classifier" in names:
        o = cfg.rungs["classifier"].options
        out["classifier"] = classifier or ClassifierRung(o["model"], o.get("revision"), int(o.get("max_length", 384)))
    return out
