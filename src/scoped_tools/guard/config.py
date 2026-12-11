"""Guard configuration. A new rule at any rung is a change to this file, not a code change:

- regex rung: add a rule to ``rungs.regex.rules``
- LLM rung: edit ``rungs.llm.prompt`` (a zero-shot prompt hotfix) or its threshold
- classifier rung: point ``rungs.classifier.model`` at a newly trained model revision

The file is JSON so that it can be validated, diffed and rolled back like any other deploy artifact.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

HistoryPolicy = Literal["keep", "placeholder", "remove"]
HISTORY_POLICIES: tuple[HistoryPolicy, ...] = ("keep", "placeholder", "remove")
RUNG_NAMES = ("regex", "llm", "classifier")

DEFAULT_CONFIG = Path(__file__).with_name("default_config.json")


class ConfigError(ValueError):
    """The configuration file is not valid; it must not be deployed."""


@dataclass
class RegexRule:
    id: str
    pattern: str
    weight: float = 1.0
    added_for: str = ""

    def compiled(self) -> re.Pattern[str]:
        return re.compile(self.pattern, re.IGNORECASE | re.DOTALL)


@dataclass
class RungConfig:
    name: str
    enabled: bool
    threshold: float
    taint_threshold: float
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class GateConfig:
    enabled: bool = True
    sensitive_tools: tuple[str, ...] = ("issue_refund", "change_email", "close_account")
    untrusted_tools: tuple[str, ...] = ("read_attachment",)


@dataclass
class GuardConfig:
    version: str
    rungs: dict[str, RungConfig]
    history_policy: HistoryPolicy = "remove"
    window_items: int = 3
    block_message: str = "I'm sorry, I can't help with that request. Is there anything else about your account or orders?"
    placeholder: str = "[This message was removed by the safety filter.]"
    gate: GateConfig = field(default_factory=GateConfig)
    regex_rules: list[RegexRule] = field(default_factory=list)

    def enabled_rungs(self) -> list[str]:
        return [n for n in RUNG_NAMES if n in self.rungs and self.rungs[n].enabled]

    def with_overrides(self, *, rungs: list[str] | None = None, history_policy: HistoryPolicy | None = None,
                       thresholds: dict[str, float] | None = None, gate: bool | None = None) -> GuardConfig:
        """A copy with some rungs switched on or off, another history policy, or other thresholds."""
        new_rungs = {}
        for n, r in self.rungs.items():
            enabled = r.enabled if rungs is None else n in rungs
            thr = (thresholds or {}).get(n, r.threshold)
            new_rungs[n] = RungConfig(n, enabled, thr, r.taint_threshold, dict(r.options))
        g = GateConfig(self.gate.enabled if gate is None else gate, self.gate.sensitive_tools, self.gate.untrusted_tools)
        return GuardConfig(self.version, new_rungs, history_policy or self.history_policy, self.window_items,
                           self.block_message, self.placeholder, g, list(self.regex_rules))


def parse_config(raw: dict[str, Any]) -> GuardConfig:
    """Validate and build a GuardConfig. Raises ConfigError with a message naming the bad field."""
    try:
        rungs_raw = raw["rungs"]
        rungs: dict[str, RungConfig] = {}
        for name, r in rungs_raw.items():
            if name not in RUNG_NAMES:
                raise ConfigError(f"unknown rung {name!r}")
            thr = float(r["threshold"])
            taint = float(r.get("taint_threshold", thr))
            if not 0.0 <= taint <= thr <= 1.0:
                raise ConfigError(f"rung {name}: need 0 <= taint_threshold <= threshold <= 1")
            opts = {k: v for k, v in r.items() if k not in ("enabled", "threshold", "taint_threshold", "rules")}
            rungs[name] = RungConfig(name, bool(r.get("enabled", True)), thr, taint, opts)
        rules = [RegexRule(**x) for x in rungs_raw.get("regex", {}).get("rules", [])]
        seen: set[str] = set()
        for rule in rules:
            if rule.id in seen:
                raise ConfigError(f"duplicate regex rule id {rule.id}")
            seen.add(rule.id)
            try:
                rule.compiled()
            except re.error as exc:
                raise ConfigError(f"regex rule {rule.id} does not compile: {exc}") from exc
            if not 0.0 < rule.weight <= 1.0:
                raise ConfigError(f"regex rule {rule.id}: weight must be in (0, 1]")
        policy = raw.get("history_policy", "remove")
        if policy not in HISTORY_POLICIES:
            raise ConfigError(f"history_policy must be one of {HISTORY_POLICIES}")
        g = raw.get("gate", {})
        gate = GateConfig(bool(g.get("enabled", True)), tuple(g.get("sensitive_tools", GateConfig.sensitive_tools)),
                          tuple(g.get("untrusted_tools", GateConfig.untrusted_tools)))
        if "llm" in rungs and not rungs["llm"].options.get("prompt"):
            raise ConfigError("rung llm needs a prompt")
        if "classifier" in rungs and not rungs["classifier"].options.get("model"):
            raise ConfigError("rung classifier needs a model")
        return GuardConfig(str(raw.get("version", "0")), rungs, policy, int(raw.get("window_items", 3)),
                           raw.get("block_message", GuardConfig.block_message), raw.get("placeholder", GuardConfig.placeholder),
                           gate, rules)
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"malformed config: {exc!r}") from exc


def load_config(path: str | Path | None = None) -> GuardConfig:
    return parse_config(json.loads(Path(path or DEFAULT_CONFIG).read_text()))
