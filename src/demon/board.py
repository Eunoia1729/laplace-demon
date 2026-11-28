"""Board geometry, as served by the game's GET /board.

The defaults below are what the live server sent on 2026-11-28. `Board.from_json` builds one
from a fresh /board response, so a geometry change on the server is picked up by the logger and
stored next to the rounds it applies to.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Board:
    width: float = 400.0
    height: float = 560.0
    ball_r: float = 5.0
    pin_r: float = 3.0
    last_row_y: float = 516.0
    wall_slant: float = 60.0
    countdown_seconds: float = 5.0
    first_row_y: float = 120.0
    row_gap: float = 36.0
    rows: int = 12
    pins: tuple[tuple[float, float], ...] = field(default=())

    def __post_init__(self):
        if not self.pins:
            object.__setattr__(self, "pins", tuple(self._default_pins()))

    def _default_pins(self):
        # Row r has r + 2 pins, evenly spaced between the slanted walls with a full gap at each end.
        for row in range(self.rows):
            y = self.first_row_y + row * self.row_gap
            left = self.wall_inset(y)
            spacing = (self.width - 2 * left) / (row + 3)
            for i in range(row + 2):
                yield (left + spacing * (i + 1), y)

    @property
    def wall_length(self) -> float:
        return math.sqrt(self.wall_slant**2 + self.height**2)

    def wall_inset(self, y):
        return self.wall_slant * y / self.height

    def pin_table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pins grouped by row for vectorised collision checks.

        Returns (row_y[rows], pin_x[rows, max_count], valid[rows, max_count]); padded slots are
        invalid. Rows are 36px apart and pins in a row at least ~20px apart, so a ball (r=5)
        can touch at most one pin at a time, and only pins in the row nearest its height.
        """
        ys = sorted({y for _, y in self.pins})
        by_row = [[x for x, y in self.pins if y == ry] for ry in ys]
        width = max(len(r) for r in by_row)
        pin_x = np.full((len(ys), width), np.nan)
        for i, xs in enumerate(by_row):
            pin_x[i, : len(xs)] = xs
        return np.array(ys), pin_x, ~np.isnan(pin_x)

    @classmethod
    def from_json(cls, data: dict) -> "Board":
        pins = tuple((float(x), float(y)) for x, y in data["pins"])
        ys = sorted({y for _, y in pins})
        return cls(
            width=float(data["width"]),
            height=float(data["height"]),
            ball_r=float(data["ball_r"]),
            pin_r=float(data["pin_r"]),
            last_row_y=float(data["last_row_y"]),
            wall_slant=float(data["wall_slant"]),
            countdown_seconds=float(data.get("countdown_seconds", 5)),
            first_row_y=ys[0],
            row_gap=ys[1] - ys[0] if len(ys) > 1 else 36.0,
            rows=len(ys),
            pins=pins,
        )

    @classmethod
    def load(cls, path: str | Path) -> "Board":
        return cls.from_json(json.loads(Path(path).read_text()))


DEFAULT_BOARD = Board()
