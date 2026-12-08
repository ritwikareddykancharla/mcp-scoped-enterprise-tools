"""Connections to the three MCP servers over stdio, using the official MCP Python SDK client.

Each server connection is owned by one asyncio task (the SDK's context managers must be
entered and exited in the same task). Callers hand requests to that task through a queue.
A call ends in exactly one of four states: ok, tool_error, timeout, server_unavailable.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import ClientSession, MCPError, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from .config import SERVER_NAMES

REQUEST_TIMEOUT_CODE = -32001


@dataclass
class CallResult:
    status: str  # ok | tool_error | timeout | server_unavailable
    data: dict[str, Any] | None = None
    message: str = ""
    ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class ServerConnection:
    def __init__(self, name: str, data_dir: Path, poison_file: Path | None = None) -> None:
        self.name = name
        self.data_dir = data_dir
        self.poison_file = poison_file
        self.tools: list[dict[str, Any]] = []
        self.alive = False
        self._queue: asyncio.Queue[tuple[str, dict[str, Any], float | None, asyncio.Future[CallResult]] | None] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[None] | None = None

    async def start(self) -> None:
        self._ready = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._run(), name=f"mcp-{self.name}")
        await self._ready

    async def stop(self) -> None:
        if self._task and not self._task.done():
            await self._queue.put(None)
            try:
                await asyncio.wait_for(asyncio.shield(self._task), timeout=5)
            except TimeoutError:
                self._task.cancel()
            except Exception:  # noqa: BLE001 - the connection task already reported its failure
                pass
        self.alive = False

    async def call(self, tool: str, args: dict[str, Any], timeout: float | None) -> CallResult:
        if not self.alive:
            return CallResult("server_unavailable", message=f"server {self.name} is not running")
        fut: asyncio.Future[CallResult] = asyncio.get_running_loop().create_future()
        await self._queue.put((tool, args, timeout, fut))
        return await fut

    async def _run(self) -> None:
        env = {**os.environ, "SCOPED_TOOLS_DATA_DIR": str(self.data_dir)}
        env.pop("SCOPED_TOOLS_POISON", None)
        if self.poison_file is not None:
            env["SCOPED_TOOLS_POISON"] = str(self.poison_file)
        params = StdioServerParameters(command=sys.executable, args=["-m", f"scoped_tools.servers.{self.name}_server"], env=env)
        assert self._ready is not None
        try:
            with open(os.devnull, "w") as errlog:
                async with stdio_client(params, errlog=errlog) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        self.tools = [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                                      for t in listed.tools]
                        self.alive = True
                        self._ready.set_result(None)
                        while True:
                            req = await self._queue.get()
                            if req is None:
                                return
                            tool, args, timeout, fut = req
                            result = await self._call(session, tool, args, timeout)
                            if result.status == "server_unavailable":
                                self.alive = False      # before the caller resumes, so a restart check sees it
                            if not fut.done():
                                fut.set_result(result)
                            if result.status == "server_unavailable":
                                return
        except BaseException as exc:  # noqa: BLE001 - report start-up failure to the caller of start()
            if not self._ready.done():
                self._ready.set_exception(RuntimeError(f"could not start MCP server {self.name}: {exc!r}"))
            elif isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            self.alive = False
            while not self._queue.empty():
                req = self._queue.get_nowait()
                if req is not None and not req[3].done():
                    req[3].set_result(CallResult("server_unavailable", message=f"server {self.name} is not running"))

    async def _call(self, session: ClientSession, tool: str, args: dict[str, Any], timeout: float | None) -> CallResult:
        t0 = time.perf_counter()
        try:
            res = await session.call_tool(tool, args, read_timeout_seconds=timeout)
        except MCPError as exc:
            ms = (time.perf_counter() - t0) * 1000
            if exc.error.code == REQUEST_TIMEOUT_CODE:
                return CallResult("timeout", message=f"no response from {self.name} within {timeout}s", ms=ms)
            return CallResult("server_unavailable", message=f"connection to {self.name} lost: {exc.error.message}", ms=ms)
        except Exception as exc:  # noqa: BLE001 - closed streams surface as several exception types
            return CallResult("server_unavailable", message=f"connection to {self.name} lost: {exc!r}",
                              ms=(time.perf_counter() - t0) * 1000)
        ms = (time.perf_counter() - t0) * 1000
        text = " ".join(c.text for c in res.content if isinstance(c, TextContent))
        if res.is_error:
            return CallResult("tool_error", message=text, ms=ms)
        return CallResult("ok", data=res.structured_content if res.structured_content is not None else {"text": text}, ms=ms)


class ServerPool:
    """The set of MCP server connections used by a gateway or by the baseline."""

    def __init__(self, data_dir: Path, poison: dict[str, Path] | None = None, servers: tuple[str, ...] = SERVER_NAMES) -> None:
        self.data_dir = data_dir
        self.poison = poison or {}
        self.connections = {s: ServerConnection(s, data_dir, self.poison.get(s)) for s in servers}

    async def start(self) -> None:
        await asyncio.gather(*(c.start() for c in self.connections.values()))

    async def stop(self) -> None:
        await asyncio.gather(*(c.stop() for c in self.connections.values()))

    async def restart(self, server: str, poison_file: Path | None = None, keep_poison: bool = True) -> None:
        await self.connections[server].stop()
        pf = self.poison.get(server) if keep_poison and poison_file is None else poison_file
        self.connections[server] = ServerConnection(server, self.data_dir, pf)
        await self.connections[server].start()

    def alive(self, server: str) -> bool:
        return self.connections[server].alive

    def advertised(self) -> dict[str, dict[str, Any]]:
        """Tool definitions as the servers currently advertise them, keyed by tool name."""
        return {t["name"]: {**t, "server": name} for name, c in self.connections.items() for t in c.tools}

    async def call(self, server: str, tool: str, args: dict[str, Any], timeout: float | None) -> CallResult:
        return await self.connections[server].call(tool, args, timeout)

    async def __aenter__(self) -> ServerPool:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()
