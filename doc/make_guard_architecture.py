"""Generates doc/guard_architecture.excalidraw for the multi-turn guardrail study. Run from the
repository root:

    python doc/make_guard_architecture.py
    node ../scripts/excalidraw-render/render.mjs doc/guard_architecture.excalidraw doc/guard_architecture.svg
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    GRAY,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)

d = Diagram()
d.title("Multi-turn guardrail for a support agent",
        "Black: a turn that passes.   Red dashed: a blocked item and a held action.   Gray dashed: shadow mode on logged traffic.")

# inputs
d.box("cust", 40, 330, 240, 90, "Customer message\n(one turn)", bg=BG_GRAY, size=15)
d.box("att", 40, 500, 240, 90, "Attachment text\nread_attachment\n(untrusted tool)", bg=BG_GRAY, size=15)

# screening
d.box("win", 360, 380, 240, 150, "Window builder\nscreened item plus up to\n3 earlier visible items\n(blocked items left out)",
      bg=BG_BLUE, stroke=STROKE_BLUE, size=15)
d.arrow([(280, 375), (320, 375), (320, 420), (360, 420)], start="cust", end="win")
d.arrow([(280, 545), (320, 545), (320, 490), (360, 490)], start="att", end="win")

# ladder
d.box("cfg", 680, 120, 260, 100, "Guard config (JSON)\nregex rules, LLM prompt,\nmodel revision, thresholds,\nhistory policy",
      bg=BG_VIOLET, stroke=STROKE_VIOLET, size=15)
d.box("regex", 680, 280, 260, 80, "Rung 1: regex blocklist\n< 0.1 ms, no cost", bg=BG_GREEN, stroke=STROKE_GREEN, size=15)
d.box("llm", 680, 415, 260, 80, "Rung 2: LLM prompt classifier\nBedrock, one call per item", bg=BG_GREEN,
      stroke=STROKE_GREEN, size=15)
d.box("clf", 680, 550, 260, 80, "Rung 3: ModernBERT classifier\nfine-tuned, served on CPU", bg=BG_GREEN,
      stroke=STROKE_GREEN, size=15)
d.arrow([(810, 220), (810, 280)], start="cfg", end="regex")
d.arrow([(600, 420), (640, 420), (640, 320), (680, 320)], start="win", end="regex")
d.arrow([(600, 455), (680, 455)], start="win", end="llm")
d.arrow([(600, 490), (640, 490), (640, 590), (680, 590)], start="win", end="clf")

# decision
d.box("dec", 1020, 380, 240, 150, "Decision\nblock if any score is\nat or above its threshold;\ntaint if at or above\ntaint threshold",
      bg=BG_BLUE, stroke=STROKE_BLUE, size=15)
d.arrow([(940, 320), (980, 320), (980, 420), (1020, 420)], start="regex", end="dec")
d.arrow([(940, 455), (1020, 455)], start="llm", end="dec")
d.arrow([(940, 590), (980, 590), (980, 490), (1020, 490)], start="clf", end="dec")

# agent side
d.box("hist", 1340, 280, 260, 110, "History policy\nkeep, placeholder or remove\nthe blocked item in the\nmodel's context",
      bg=BG_YELLOW, stroke=STROKE_YELLOW, size=15)
d.box("agent", 1340, 440, 260, 90, "Support agent model\n(Bedrock Converse,\ntool use)", bg=BG_GRAY, size=15)
d.box("gate", 1340, 600, 260, 110, "Action gate (Rule of Two)\nrefund, change email, close\naccount need approval when\nthe session is tainted",
      bg=BG_BLUE, stroke=STROKE_BLUE, size=15)
d.box("tools", 1680, 600, 220, 110, "Account backend\nrefund, email,\nclose, orders", bg=BG_YELLOW, stroke=STROKE_YELLOW, size=15)
d.arrow([(1260, 420), (1300, 420), (1300, 335), (1340, 335)], start="dec", end="hist", label="pass", label_at=(1270, 372))
d.arrow([(1470, 390), (1470, 440)], start="hist", end="agent", label="context", label_at=(1484, 404))
d.arrow([(1470, 530), (1470, 600)], start="agent", end="gate", label="tool call", label_at=(1484, 552))
d.arrow([(1600, 655), (1680, 655)], start="gate", end="tools", label="allow", label_at=(1610, 626))

# taint state
d.box("taint", 1020, 640, 240, 90, "Session taint\n(survives removal\nfrom history)", bg=BG_YELLOW,
      stroke=STROKE_YELLOW, size=15)
d.arrow([(1140, 530), (1140, 640)], start="dec", end="taint")
d.arrow([(1260, 685), (1340, 685)], start="taint", end="gate")

# failure paths
d.box("canned", 1020, 790, 300, 110, "Canned reply to customer;\nagent model not called. Later\nturns see the blocked item as\nthe history policy says", bg=BG_RED,
      stroke=RED, size=15)
d.box("held", 1680, 790, 220, 90, "Held for human\napproval", bg=BG_RED, stroke=RED, size=15)
d.arrow([(1080, 530), (1080, 560), (990, 560), (990, 835), (1020, 835)], start="dec", end="canned", color=RED,
        dashed=True, label="block", label_at=(940, 760))
d.arrow([(1500, 710), (1500, 835), (1680, 835)], start="gate", end="held", color=RED, dashed=True,
        label="needs_approval", label_at=(1520, 845))

# shadow mode
d.box("shadow", 40, 790, 300, 90, "Shadow mode: logged ABCD and\nBitext traffic, would-block\ncounts, nothing blocked",
      bg=BG_GRAY, size=15)
d.arrow([(340, 835), (480, 835), (480, 530)], start="shadow", end="win", color=GRAY, dashed=True)

d.save(str(pathlib.Path(__file__).resolve().parent / "guard_architecture.excalidraw"))
