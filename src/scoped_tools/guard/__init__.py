"""Multi-turn guardrail for a support agent that can take account actions.

Pieces, each usable on its own:

- ``rungs``     the detection ladder: regex blocklist, LLM prompt classifier, small trained classifier
- ``window``    the multi-turn text a rung scores (current item plus earlier visible items)
- ``history``   what the agent model sees after a block: keep, placeholder or remove
- ``gate``      the Rule-of-Two action gate for consequential tools
- ``session``   one guarded conversation: screening, taint state, visible context, gate
- ``agent``     the support agent loop, its tools and its fake account backend
- ``config``    the guard configuration file; every rung ships as configuration
"""

from .config import GuardConfig, load_config
from .session import Decision, GuardedSession

__all__ = ["Decision", "GuardConfig", "GuardedSession", "load_config"]
