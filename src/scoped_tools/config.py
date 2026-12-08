"""Paths and constants shared by the servers, the gateway and the benchmark."""

from __future__ import annotations

import os
from pathlib import Path

# The dataset is generated relative to this fixed "current time" so that runs are reproducible.
NOW = os.environ.get("SCOPED_TOOLS_NOW", "2026-03-02T09:00")

SERVER_NAMES = ("calendar", "tickets", "sql")
DB_FILES = {"calendar": "calendar.db", "tickets": "tickets.db", "sql": "crm.db"}

# Bedrock settings follow the conventions of the other repos in this portfolio.
DEFAULT_BEDROCK_MODEL_ID = "us.anthropic.claude-sonnet-4-6"


def data_dir() -> Path:
    return Path(os.environ.get("SCOPED_TOOLS_DATA_DIR", "data")).resolve()


def db_path(server: str, base: Path | None = None) -> Path:
    return (base or data_dir()) / DB_FILES[server]


def fault_path(server: str, base: Path | None = None) -> Path:
    return (base or data_dir()) / "faults" / f"{server}.json"
