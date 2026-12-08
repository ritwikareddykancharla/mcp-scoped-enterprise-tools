"""Approve the tool definitions the servers currently advertise: python -m scoped_tools.pin"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from .manifest import write_pins
from .mcp_client import ServerPool
from .stores import write_seed


async def _main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        write_seed(Path(tmp))
        async with ServerPool(Path(tmp)) as pool:
            advertised = pool.advertised()
    write_pins(advertised)
    print(f"pinned {len(advertised)} tool definitions")


if __name__ == "__main__":
    asyncio.run(_main())
