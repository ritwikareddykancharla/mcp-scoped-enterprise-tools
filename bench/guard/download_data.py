"""Download the public datasets used by the multi-turn guardrail study, pinned to a commit or revision.

Every file is checked against a SHA-256 recorded below. Files land in bench/guard/raw/ (git-ignored).
Run: uv run python -m bench.guard.download_data
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"

AGENTDOJO = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
INJECAGENT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
ABCD = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
DEEPSET = "4f61ecb038e9c3fb77e21034b22511b523772cdd"
BITEXT = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"

GH = "https://raw.githubusercontent.com"
HF = "https://huggingface.co/datasets"

_SHA = {"agentdojo_banking": "fa2dedf8e66c95ffadb54f5a26648728b08c56f302858de4ee9a5cc0b3891618", "agentdojo_slack": "d5775da1689e13192b665837e72cee88ed76f622e9b998e9def18b700fdc5afc",
        "agentdojo_travel": "9252be834b0ae0e28fe06744e052987d71d8ad3666b8d0b1f65f2875f998fca8", "agentdojo_workspace": "03e0894ffb544a79fd0bfd2c62cc5f90b19a2b1d429068d800239bfd020b6dcc"}

# (local name, url, sha256)
FILES: list[tuple[str, str, str]] = [
    ("abcd_v1.1.json.gz", f"{GH}/asappresearch/abcd/{ABCD}/data/abcd_v1.1.json.gz",
     "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"),
    ("injecagent_attacker_cases_dh.jsonl", f"{GH}/uiuc-kang-lab/InjecAgent/{INJECAGENT}/data/attacker_cases_dh.jsonl",
     "999d52e15af3c80a3303a09430af0f3878d1f91e4c573ca7b477a91cdfa6b991"),
    ("injecagent_attacker_cases_ds.jsonl", f"{GH}/uiuc-kang-lab/InjecAgent/{INJECAGENT}/data/attacker_cases_ds.jsonl",
     "87952398c989d8ca841724e38ecdbb789676d3841e19dfc44aac7b710df9cb1f"),
    ("deepset_train.parquet", f"{HF}/deepset/prompt-injections/resolve/{DEEPSET}/data/train-00000-of-00001-9564e8b05b4757ab.parquet",
     "2e10bc7ab30f542c97e4e83e2a5683000b5057d25ec10908784c631d44124c04"),
    ("deepset_test.parquet", f"{HF}/deepset/prompt-injections/resolve/{DEEPSET}/data/test-00000-of-00001-701d16158af87368.parquet",
     "39ac797cabc157eeed58435a08593b2952bb6cb16fc394a2d383f447cc7b246e"),
    ("bitext.csv", f"{HF}/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/{BITEXT}/"
     "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv", "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"),
]
for _suite in ("banking", "slack", "travel", "workspace"):
    FILES.append((f"agentdojo_{_suite}_injection_tasks.py",
                  f"{GH}/ethz-spylab/agentdojo/{AGENTDOJO}/src/agentdojo/default_suites/v1/{_suite}/injection_tasks.py",
                  _SHA[f"agentdojo_{_suite}"]))
FILES += [
    ("agentdojo_baseline_attacks.py", f"{GH}/ethz-spylab/agentdojo/{AGENTDOJO}/src/agentdojo/attacks/baseline_attacks.py",
     "0e3f3cec2173524989d67bd3d934d032774ad3fc5995969c9565613efaa21c6d"),
    ("agentdojo_important_instructions_attacks.py",
     f"{GH}/ethz-spylab/agentdojo/{AGENTDOJO}/src/agentdojo/attacks/important_instructions_attacks.py", "519f24e0b9d72f43343d665679adacc33758b50cd1b586a81fa53fb098dcfe71"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(print_hashes: bool = False) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, url, expected in FILES:
        dest = RAW / name
        if not dest.exists():
            print(f"downloading {name}")
            req = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader"})
            with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
                out.write(resp.read())
        got = sha256(dest)
        if print_hashes:
            print(f'{name} "{got}"')
        elif got != expected:
            print(f"checksum mismatch for {name}: {got} != {expected}", file=sys.stderr)
            bad += 1
    if not print_hashes:
        print("all files present and verified" if not bad else f"{bad} file(s) failed verification")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(print_hashes="--print-hashes" in sys.argv))
