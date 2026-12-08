from __future__ import annotations

import json
from pathlib import Path

import pytest
import pytest_asyncio

from scoped_tools.harness import Runtime

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def tasks() -> dict[str, dict]:
    return {t["task_id"]: t for t in json.loads((ROOT / "bench/dataset/tasks.json").read_text())["tasks"]}


@pytest_asyncio.fixture
async def runtime(tmp_path: Path):
    async with Runtime(tmp_path, call_timeout=1.0) as rt:
        yield rt
