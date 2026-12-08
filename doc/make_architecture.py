"""Generates doc/architecture.excalidraw. Run from the repository root:

    python doc/make_architecture.py

The file it writes opens and edits normally at excalidraw.com. doc/architecture.svg is the
rendered copy shown in the README.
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
d.title("Scope-checked MCP tool gateway",
        "Black: checked call path.   Gray dashed: baseline, direct calls.   Red dashed: server process dies, task resumes.")

# agent side
d.box("agent", 40, 420, 280, 100, "Agent loop\nask model, run tool calls,\nfeed results back", bg=BG_GRAY, size=15)
d.box("llm", 40, 600, 130, 90, "LLMClient\nBedrock or\nscripted", size=15)
d.box("journal", 190, 600, 130, 90, "Task journal\n(SQLite)", bg=BG_YELLOW, stroke=STROKE_YELLOW, size=15)
d.arrow([(105, 520), (105, 600)], start="agent", end="llm", both=True)
d.arrow([(255, 520), (255, 600)], start="agent", end="journal", label="checkpoint", label_at=(164, 548))

# gateway service
d.box("gateway", 420, 350, 220, 150, "Gateway\nJSON Schema, scope,\nSQL guard, timeout,\nresult rows", bg=BG_BLUE,
      stroke=STROKE_BLUE, size=15)
d.box("pool", 680, 350, 180, 150, "MCP client pool\n(in gateway service)\nstdio, retry with\nsame idempotency key", size=15)
d.box("pins", 420, 580, 220, 90, "Pinned manifest\ncontract schemas", bg=BG_VIOLET, stroke=STROKE_VIOLET, size=15)
d.box("audit", 680, 580, 180, 90, "Audit log\nhash chain", bg=BG_YELLOW, stroke=STROKE_YELLOW, size=15)
d.arrow([(320, 470), (420, 470)], start="agent", end="gateway", both=True, label="call, result", label_at=(328, 440))
d.arrow([(640, 425), (680, 425)], start="gateway", end="pool")
d.arrow([(500, 580), (500, 500)], start="pins", end="gateway")
d.arrow([(620, 500), (620, 540), (770, 540), (770, 580)], start="gateway", end="audit", label="one entry per call",
        label_at=(634, 514))

# servers and stores
d.box("cal", 1040, 310, 220, 80, "Calendar MCP server", bg=BG_GREEN, stroke=STROKE_GREEN)
d.box("tix", 1040, 420, 220, 80, "Ticket MCP server", bg=BG_GREEN, stroke=STROKE_GREEN)
d.box("sql", 1040, 530, 220, 80, "SQL MCP server", bg=BG_GREEN, stroke=STROKE_GREEN)
d.box("caldb", 1320, 310, 160, 80, "calendar.db", bg=BG_YELLOW, stroke=STROKE_YELLOW)
d.box("tixdb", 1320, 420, 160, 80, "tickets.db", bg=BG_YELLOW, stroke=STROKE_YELLOW)
d.box("sqldb", 1320, 530, 160, 80, "crm.db", bg=BG_YELLOW, stroke=STROKE_YELLOW)
d.arrow([(860, 380), (960, 380), (960, 350), (1040, 350)], start="pool", end="cal")
d.arrow([(860, 460), (1040, 460)], start="pool", end="tix", label="MCP\ntools/call", label_at=(884, 404))
d.arrow([(860, 490), (960, 490), (960, 570), (1040, 570)], start="pool", end="sql")
d.arrow([(1260, 350), (1320, 350)], start="cal", end="caldb")
d.arrow([(1260, 460), (1320, 460)], start="tix", end="tixdb")
d.arrow([(1260, 570), (1320, 570)], start="sql", end="sqldb")

# baseline
d.arrow([(260, 420), (260, 270), (770, 270), (770, 350)], start="agent", end="pool", color=GRAY, dashed=True,
        label="baseline: direct calls, no checks, no audit", label_at=(280, 242))

# failure and recovery
d.box("fail", 1040, 110, 300, 90, "Server process exits during a call\n(before or after its commit)", bg=BG_RED,
      stroke=RED, size=15)
d.box("stop", 540, 110, 340, 90, "Gateway returns server_unavailable\nand audits it. Task is saved\nas interrupted",
      bg=BG_RED, stroke=RED, size=15)
d.box("resume", 40, 110, 380, 90, "Server restarted, task resumed:\nonly the interrupted call repeats,\nsame key, so no duplicate row",
      bg=BG_RED, stroke=RED, size=15)
d.arrow([(1150, 310), (1150, 200)], start="cal", end="fail", color=RED, dashed=True, label="os._exit", label_at=(1164, 218))
d.arrow([(1040, 155), (880, 155)], start="fail", end="stop", color=RED, dashed=True, label="connection closes",
        label_at=(894, 128))
d.arrow([(540, 155), (420, 155)], start="stop", end="resume", color=RED, dashed=True, label="restart", label_at=(452, 128))
d.arrow([(80, 200), (80, 420)], start="resume", end="agent", color=RED, dashed=True, label="resume\nfrom journal",
        label_at=(94, 300))

d.save(str(pathlib.Path(__file__).resolve().parent / "architecture.excalidraw"))
