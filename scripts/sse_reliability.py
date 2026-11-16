# ruff: noqa: T201, TRY003, EM101, EM102, SLF001, D401, SIM117, ASYNC110
"""Live SSE reliability checks against a Resonate server this process starts.

The shared Cherragon broker is not used. Each phase prints one JSON line.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import subprocess
import time
import uuid
from datetime import timedelta
from pathlib import Path

import aiohttp

from resonate.connections.sse import SSEConnection, unicast
from resonate.resonate import Resonate
from resonate.retry import ExponentialBackoff

IDLE_S = 610


def emit(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, "unix": time.time(), **fields}), flush=True)


def wait_for_port(port: int, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"server did not listen on {port}")


def start_server(binary: Path, port: int, log_path: Path) -> subprocess.Popen[bytes]:
    log = log_path.open("ab")
    proc = subprocess.Popen(
        [
            str(binary),
            "dev",
            "--server-port",
            str(port),
            "--server-bind",
            "127.0.0.1",
            "--observability-metrics-port",
            "0",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for_port(port, 20)
    except Exception:
        proc.kill()
        raise
    return proc


def stop_server(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


async def current_listener(src: SSEConnection) -> asyncio.Task[None]:
    for _ in range(100):
        handle = src._sse_handle
        if handle is not None:
            return handle
        await asyncio.sleep(0)
    raise RuntimeError("listener task was not started")


async def rpc_until(client: Resonate, group: str, pid: str, token: str) -> str:
    deadline = time.monotonic() + 30
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            return await asyncio.wait_for(rpc(client, group, pid, token), timeout=5)
        except Exception as exc:
            last = exc
            await asyncio.sleep(0.2)
    raise TimeoutError("rpc did not succeed") from last


async def evict_stale_registration(
    url: str,
    group: str,
    ping: object,
) -> dict[str, object]:
    """An old poll for this pid stays open until the worker connects."""
    pid = uuid.uuid4().hex
    ended = asyncio.Event()
    stale = asyncio.create_task(raw_poll(url, group, pid, ended))
    await asyncio.sleep(0.4)
    src = SSEConnection(url, pid=pid, group=group)
    client = Resonate(url=url, sources=[src], pid=pid, group=group, autostart=False)
    client.register(ping, name="sse.reliability.ping")
    client.start()
    listener = await current_listener(src)
    started = time.monotonic()
    try:
        await asyncio.wait_for(ended.wait(), timeout=10)
        promise = await rpc_until(client, group, pid, "evicted")
        return {
            "promise": promise,
            "recover_s": round(time.monotonic() - started, 3),
            "same_listener": src._sse_handle is listener,
        }
    finally:
        stale.cancel()
        await client.stop()


async def rpc(client: Resonate, group: str, pid: str, token: str) -> str:
    promise = f"sse.rel.{uuid.uuid4().hex}"
    handle = client.options(
        target=unicast(group, pid),
        timeout=timedelta(seconds=30),
    ).rpc(promise, "sse.reliability.ping", token)
    value = await handle.result()
    if value != token:
        raise RuntimeError(f"unexpected rpc result for {promise}")
    return promise


async def raw_poll(url: str, group: str, pid: str, ended: asyncio.Event) -> None:
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=None)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(f"{url}/poll/{group}/{pid}") as resp:
            if resp.status != 200:
                raise RuntimeError(f"poll status {resp.status}")
            async for _chunk in resp.content.iter_any():
                pass
    ended.set()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18021)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--idle-seconds", type=float, default=IDLE_S)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    group = f"sse-rel-{uuid.uuid4().hex[:8]}"
    pid = uuid.uuid4().hex
    server: subprocess.Popen[bytes] | None = None
    client: Resonate | None = None
    try:
        server = start_server(args.binary, args.port, args.log)
        emit("server_started", port=args.port, pid=server.pid)

        async def ping(_ctx: object, token: str) -> str:
            return token

        src = SSEConnection(url, pid=pid, group=group)
        client = Resonate(
            url=url,
            sources=[src],
            pid=pid,
            group=group,
            autostart=False,
        )
        client.register(ping, name="sse.reliability.ping")
        client.start()
        listener = await current_listener(src)
        warmup = await rpc_until(client, group, pid, "warmup")
        emit("warmup_ok", promise=warmup, listener=id(listener))

        evict = await evict_stale_registration(url, group, ping)
        emit("stale_registration_replaced", **evict)
        bounded = await bounded_reconnect(args.port + 1)
        emit("bounded_reconnect", **bounded)

        idle_started = time.monotonic()
        emit("idle_started", seconds=args.idle_seconds)
        await asyncio.sleep(args.idle_seconds)
        idle_s = time.monotonic() - idle_started
        after_idle = await rpc_until(client, group, pid, "after-idle")
        emit(
            "idle_ok",
            idle_s=round(idle_s, 3),
            promise=after_idle,
            same_listener=src._sse_handle is listener,
        )
        if src._sse_handle is not listener:
            raise RuntimeError("idle period replaced the listener task")

        stop_server(server)
        server = None
        down = time.monotonic()
        emit("broker_stopped")
        await asyncio.sleep(1)
        server = start_server(args.binary, args.port, args.log)
        recovered = await rpc_until(client, group, pid, "after-restart")
        emit(
            "broker_recovered",
            recover_s=round(time.monotonic() - down, 3),
            promise=recovered,
            same_listener=src._sse_handle is listener,
        )

        shutdown_started = time.monotonic()
        await asyncio.wait_for(client.stop(), timeout=5)
        client = None
        emit("shutdown_ok", shutdown_s=round(time.monotonic() - shutdown_started, 3))
    finally:
        if client is not None:
            await client.stop()
        stop_server(server)


async def bounded_reconnect(port: int) -> dict[str, object]:
    """A refused poll backs off and then stays at the configured cap."""
    delays: list[float] = []

    async def record(secs: float) -> None:
        delays.append(secs)
        await asyncio.sleep(0)

    src = SSEConnection(
        f"http://127.0.0.1:{port}",
        pid="bounded",
        group="bounded",
        backoff=ExponentialBackoff(initial=0.25, factor=2.0, max_delay=1.0),
        sleeper=record,
    )
    await src.start()
    listener = src._sse_handle
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and len(delays) < 6:
        await asyncio.sleep(0.01)
    same = src._sse_handle is listener
    await src.stop()
    if delays[:6] != [0.25, 0.5, 1.0, 1.0, 1.0, 1.0]:
        raise RuntimeError(f"backoff was not capped: {delays[:6]}")
    if not same:
        raise RuntimeError("bounded reconnect created another listener task")
    return {"delays": delays[:6], "same_listener": same}


if __name__ == "__main__":
    asyncio.run(main())
