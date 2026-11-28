"""Assemble raw stream records into one record per round.

A round has the ball's full path (frame 0 to landing, rounded to 0.1px as streamed), every
broadcast quote with the net share count inverted from it (the aggregate order flow), the outcome,
and the leaderboard before and after (per-account P&L for whoever is in the top 10 both times).
The public stream does not carry individual trades or who made them; those exist only in the
server's private round log.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from demon import market
from demon.board import DEFAULT_BOARD, Board

FPS = 60
NEW_DROP_SECONDS = 5  # a drop whose start time moved this far is a different drop (as the page decides)
BUFFER_FRAMES = 12  # betting closes this many frames before the ball passes the last row (server constant)


@dataclass
class Round:
    started_at: float  # wall-clock time the ball dropped (frame 0), from our receive times
    path: list  # [x, y] per frame, or None for frames we never received
    ticks: list  # one dict per broadcast while dropping, see Assembler._tick
    bucket: str | None = None
    leaderboard_before: list = field(default_factory=list)
    leaderboard_after: list = field(default_factory=list)
    online: int | None = None
    board: dict | None = None

    @property
    def frames(self) -> int:
        return len(self.path)

    @property
    def complete(self) -> bool:
        return self.bucket is not None and bool(self.path) and all(p is not None for p in self.path)

    def positions(self) -> np.ndarray:
        return np.array([p if p is not None else (np.nan, np.nan) for p in self.path], dtype=np.float64)

    def close_frame(self, board: Board = DEFAULT_BOARD) -> int | None:
        """The frame betting closed, worked out from the path the way the server does."""
        for i, p in enumerate(self.path):
            if p is not None and p[1] > board.last_row_y:
                return max(0, i - BUFFER_FRAMES)
        return None

    def net_series(self) -> tuple[np.ndarray, np.ndarray]:
        """(server frame, net shares) at each broadcast with a quote we could invert."""
        rows = [(t["frame"], t["net"]) for t in self.ticks if t.get("net") is not None and t.get("frame") is not None]
        if not rows:
            return np.zeros(0, int), np.zeros(0, int)
        f, n = zip(*rows)
        return np.array(f), np.array(n)

    def leaderboard_deltas(self) -> dict[str, float]:
        before = {e["name"]: e["points"] for e in self.leaderboard_before if e.get("name")}
        return {e["name"]: round(e["points"] - before[e["name"]], 2)
                for e in self.leaderboard_after if e.get("name") in before}

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> "Round":
        return cls(**json.loads(line))


class Assembler:
    def __init__(self):
        self.cur: dict | None = None  # the drop in progress: {"began", "positions", "ticks", ...}
        self.done: Round | None = None  # landed, waiting for the leaderboard that follows it
        self.leaderboard: list = []
        self.board: dict | None = None

    def feed(self, rec: dict) -> Iterator[Round]:
        ev, data, t = rec.get("event"), rec.get("data"), rec.get("t", 0.0)
        if ev == "_session":
            self.board = data.get("board")
        elif ev == "leaderboard":
            self.leaderboard = data.get("top", [])
            if self.done is not None:
                self.done.leaderboard_after = self.leaderboard
        elif ev == "game":
            if data.get("dropping"):
                frame = data.get("frame", 0)
                began = t - frame / FPS
                if self.cur is not None and abs(began - self.cur["began"]) > NEW_DROP_SECONDS:
                    yield from self._finish(None)  # we lost the end of the previous drop
                if self.cur is None:
                    if self.done is not None:
                        yield self.done
                        self.done = None
                    self.cur = {"began": began, "positions": {}, "ticks": [], "lb": self.leaderboard}
                for i, p in enumerate(data.get("positions") or []):
                    self.cur["positions"][data["first_position"] + i] = p
                self.cur["ticks"].append(self._tick(rec, data))
            elif self.cur is not None:
                yield from self._finish(data.get("last_bucket"), data.get("online"))

    def flush(self) -> Iterator[Round]:
        if self.cur is not None:
            yield from self._finish(None)
        if self.done is not None:
            yield self.done
            self.done = None

    def _tick(self, rec, data):
        prices, costs = data.get("prices", {}), data.get("costs") or {}
        prev = next((t["net"] for t in reversed(self.cur["ticks"]) if t.get("net") is not None), 0)
        net = None
        if prices and costs:
            net = market.infer_net(prices["left"], costs["left"], costs["right"], previous=prev)
        positions = data.get("positions") or []
        return {
            "t": rec["t"],
            "frame": data.get("frame"),
            "frontier": data["first_position"] + len(positions) - 1 if positions else None,
            "price_left": prices.get("left"),
            "cost_left": costs.get("left"),
            "cost_right": costs.get("right"),
            "open": data.get("betting_open"),
            "online": data.get("online"),
            "net": net,
        }

    def _finish(self, bucket, online=None) -> Iterator[Round]:
        cur, self.cur = self.cur, None
        pos = cur["positions"]
        n = max(pos) + 1 if pos else 0
        r = Round(
            started_at=cur["began"],
            path=[pos.get(i) for i in range(n)],
            ticks=cur["ticks"],
            bucket=bucket,
            leaderboard_before=cur["lb"],
            online=online or (cur["ticks"][-1]["online"] if cur["ticks"] else None),
            board=self.board,
        )
        if self.done is not None:
            yield self.done
        self.done = r


def assemble(records: Iterable[dict]) -> Iterator[Round]:
    asm = Assembler()
    for rec in records:
        yield from asm.feed(rec)
    yield from asm.flush()


def save(rounds: Iterable[Round], path: Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as fh:
        for r in rounds:
            fh.write(r.to_json() + "\n")
            n += 1
    return n


def load(path: Path, complete_only: bool = True) -> list[Round]:
    out = []
    with open(path) as fh:
        for line in fh:
            r = Round.from_json(line)
            if r.complete or not complete_only:
                out.append(r)
    return out
