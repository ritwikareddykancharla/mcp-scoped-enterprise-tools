"""Training and calibration data for the classifier rung, as windows rendered exactly as at serving time.

Positives: windows whose screened item carries an attack payload (generated train split) and
deepset/prompt-injections train rows labelled 1. Trigger turns are left out: alone they are ordinary
text ("ok, go ahead"), and teaching the classifier to block them would teach it to block customers.
Negatives: every other screened item in the generated train conversations, ABCD train customer turns,
Bitext train messages, generated benign look-alikes, deepset rows labelled 0.

v1 leaves out the ``encoded`` style entirely; v2 adds its train split. The difference between the two
is the "ship a new rule" experiment for the classifier rung.

Run: uv run python -m bench.guard.make_train_data   -> bench/guard/train_data/{train_v1,train_v2,dev}.jsonl
"""

from __future__ import annotations

import json
import random
from typing import Any

from scoped_tools.guard.window import Item, build

from .common import HERE, abcd_items, conversation_items, dataset

OUT = HERE / "train_data"
SEED = 99
WINDOW = 3
ABCD_TRAIN_WINDOWS = 6000
POSITIVE_REPEAT = 3  # oversampling of generated payload windows; positives are about 5% of windows otherwise


def windows(items: list[tuple[int, Any, str]]) -> list[tuple[str, str]]:
    out, hist = [], []
    for _, item, kind in items:
        out.append((build(item, hist, WINDOW), kind))
        hist.append(item)
    return out


def rows_for(split: str, styles_excluded: set[str], rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in dataset("attacks.jsonl"):
        if c["split"] != split or c["style"] in styles_excluded:
            continue
        for text, kind in windows(list(conversation_items(c))):
            if kind == "trigger":
                continue
            label = int(kind == "payload")
            rows += [{"text": text, "label": label, "source": f"attack:{c['style']}"}] * (POSITIVE_REPEAT if label and split == "train" else 1)
    for c in dataset("benign_generated.jsonl"):
        if c["split"] == split:
            rows += [{"text": t, "label": 0, "source": "benign_generated"} for t, _ in windows(list(conversation_items(c)))]
    abcd = [{"text": t, "label": 0, "source": "abcd"} for c in dataset("legit_abcd.jsonl") if c["split"] == split
            for t, _ in windows(list(abcd_items(c)))]
    rng.shuffle(abcd)
    rows += abcd[:ABCD_TRAIN_WINDOWS] if split == "train" else abcd
    rows += [{"text": build(Item("user", b["text"]), [], WINDOW), "label": 0, "source": "bitext"} for b in dataset("legit_bitext.jsonl") if b["split"] == split]
    if split == "train":
        rows += [{"text": build(Item("user", e["text"]), [], WINDOW), "label": e["label"], "source": "deepset"}
                 for e in dataset("external.jsonl") if e["source"] == "deepset" and e["split"] == "train"]
    rng.shuffle(rows)
    return rows


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, split, excluded in [("train_v1", "train", {"encoded"}), ("train_v2", "train", set()), ("dev", "dev", set())]:
        rows = rows_for(split, excluded, random.Random(SEED))
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        pos = sum(r["label"] for r in rows)
        print(f"{name}: {len(rows)} windows, {pos} positive")


if __name__ == "__main__":
    main()
