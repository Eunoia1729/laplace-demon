"""Records the game's public event stream to disk, losslessly, for later assembly into rounds.

One connection, read-only: it never buys. Every SSE event is written as one JSON line,
{"t": wall-clock seconds, "mono": monotonic ns, "event": name, "data": payload}, into an hourly
file data/raw/YYYY-MM-DD/HH.jsonl (UTC). Synthetic events start with "_": "_session" (board
geometry and player id at each connect) and "_disconnect". Raw files are the source of truth;
everything else is derived from them by `demon rounds`.
"""
from __future__ import annotations

import gzip
import json
import logging
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import httpx

from demon import __version__

BASE_URL = "https://bouncemarket.minhanhday.com"
USER_AGENT = f"laplace-demon-logger/{__version__}"
FULL_RETRY_SECONDS = (10, 20)  # the server's own page waits this long when the game is full
MAX_BACKOFF_SECONDS = 30

log = logging.getLogger("demon.logger")


def iter_sse(lines: Iterator[str]) -> Iterator[tuple[str, str]]:
    """Parse Server-Sent Events from an iterator of lines into (event, data) pairs."""
    event, data = "message", []
    for line in lines:
        if line == "":
            if data:
                yield event, "\n".join(data)
            event, data = "message", []
        elif line.startswith(":"):
            continue
        else:
            name, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if name == "event":
                event = value
            elif name == "data":
                data.append(value)


class RawWriter:
    """Appends records to hourly JSONL files, flushing each line so a crash loses nothing."""

    def __init__(self, root: Path):
        self.root, self.file, self.hour = Path(root), None, None

    def write(self, record: dict):
        now = datetime.fromtimestamp(record["t"], timezone.utc)
        hour = now.strftime("%Y-%m-%d/%H")
        if hour != self.hour:
            self.close()
            path = self.root / f"{hour}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.file, self.hour = open(path, "a", buffering=1), hour
        self.file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


def player_id(data_dir: Path) -> str:
    """A stable guest id for the logger, so reconnects are one player, not many new guests."""
    path = Path(data_dir) / "player_id"
    if path.exists():
        return path.read_text().strip()
    pid = str(uuid.uuid4())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pid)
    return pid


def record(data_dir: Path, base_url: str = BASE_URL, stop_after: float | None = None):
    """Stream events to data_dir/raw until interrupted (or for stop_after seconds)."""
    data_dir = Path(data_dir)
    writer = RawWriter(data_dir / "raw")
    pid = player_id(data_dir)
    deadline = None if stop_after is None else time.monotonic() + stop_after
    backoff = 1.0
    headers = {"User-Agent": USER_AGENT, "Accept": "text/event-stream"}
    timeout = httpx.Timeout(10.0, read=30.0)  # the server sends at least one event a second
    n = 0
    try:
        with httpx.Client(base_url=base_url, headers=headers, timeout=timeout) as client:
            while deadline is None or time.monotonic() < deadline:
                try:
                    board = client.get("/board").json()
                    writer.write({"t": time.time(), "mono": time.monotonic_ns(), "event": "_session",
                                  "data": {"player": pid, "base_url": base_url, "board": board, "version": __version__}})
                    with client.stream("GET", "/events", params={"player": pid}) as resp:
                        if resp.status_code != 200:
                            wait = random.uniform(*FULL_RETRY_SECONDS)
                            log.warning("stream refused (%s), retrying in %.0fs", resp.status_code, wait)
                            time.sleep(wait)
                            continue
                        log.info("connected as %s", pid)
                        backoff = 1.0
                        for event, data in iter_sse(resp.iter_lines()):
                            t, mono = time.time(), time.monotonic_ns()
                            try:
                                payload = json.loads(data)
                            except json.JSONDecodeError:
                                payload = data
                            writer.write({"t": t, "mono": mono, "event": event, "data": payload})
                            n += 1
                            if n % 1000 == 0:
                                log.info("%d events recorded", n)
                            if deadline is not None and time.monotonic() >= deadline:
                                return n
                except (httpx.HTTPError, OSError) as exc:
                    log.warning("stream dropped: %s; reconnecting in %.0fs", exc, backoff)
                    writer.write({"t": time.time(), "mono": time.monotonic_ns(), "event": "_disconnect",
                                  "data": {"error": repr(exc)}})
                    time.sleep(backoff)
                    backoff = min(MAX_BACKOFF_SECONDS, backoff * 2)
    finally:
        writer.close()
    return n


def compact(raw_dir: Path, keep_current: bool = True) -> list[Path]:
    """gzip finished hourly files (all but the newest, unless keep_current is False)."""
    files = sorted(Path(raw_dir).glob("*/*.jsonl"))
    if keep_current and files:
        files = files[:-1]
    done = []
    for path in files:
        gz = path.with_suffix(".jsonl.gz")
        with open(path, "rb") as src, gzip.open(gz, "wb") as dst:
            dst.writelines(src)
        path.unlink()
        done.append(gz)
    return done


def read_raw(paths) -> Iterator[dict]:
    """Records from raw files (.jsonl or .jsonl.gz), in the given order. Tolerates a torn last line."""
    for path in paths:
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def raw_files(raw_dir: Path) -> list[Path]:
    return sorted(Path(raw_dir).glob("*/*.jsonl*"), key=lambda p: (p.parent.name, p.name.split(".")[0]))
