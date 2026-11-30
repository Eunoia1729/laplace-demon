"""The game's market maker: a logarithmic market scoring rule (LMSR) on the net share count.

Only net = (left shares - right shares) matters. The shown price is the logistic of net / b,
rounded to the cent and clamped to [0.01, 0.99]; a buy is charged the exact LMSR cost of one
share, b * ln(1 - p + p * e^(1/b)), rounded to the cent and clamped to [0.01, 1.00]. b = 7 on the
live server, per the game's public source and consistent with every quote we've logged
(tests/test_market.py checks a captured stream against it).

The stream sends prices and costs but never individual trades, so `infer_net` inverts them to
recover the net share count at every broadcast. Its changes are the aggregate order flow.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

B = 7.0
NET_RANGE = 80  # |net| searched when inverting quotes; costs saturate at 1.00 past ~37


def left_chance(net: int, b: float = B) -> float:
    return 1 / (1 + math.exp(-net / b))


def prices(net: int, b: float = B) -> dict[str, float]:
    left = min(0.99, max(0.01, round(left_chance(net, b), 2)))
    return {"left": left, "right": round(1 - left, 2)}


def costs(net: int, b: float = B) -> dict[str, float]:
    p = left_chance(net, b)
    step = math.exp(1 / b)

    def cost(chance):
        return min(1.0, max(0.01, round(b * math.log(1 - chance + chance * step), 2)))

    return {"left": cost(p), "right": cost(1 - p)}


def quote(net: int, b: float = B) -> tuple[float, float, float, float]:
    p, c = prices(net, b), costs(net, b)
    return p["left"], p["right"], c["left"], c["right"]


_QUOTES: dict[float, dict[tuple, list[int]]] = {}


def nets_for(price_left: float, cost_left: float, cost_right: float, b: float = B) -> list[int]:
    """Every net share count consistent with a broadcast quote. Usually exactly one."""
    table = _QUOTES.get(b)
    if table is None:
        table = _QUOTES[b] = {}
        for net in range(-NET_RANGE, NET_RANGE + 1):
            pl, _, cl, cr = quote(net, b)
            table.setdefault((pl, cl, cr), []).append(net)
    return table.get((round(price_left, 2), round(cost_left, 2), round(cost_right, 2)), [])


def infer_net(price_left, cost_left, cost_right, previous: int | None = None, b: float = B) -> int | None:
    """The net share count behind a quote; ties (only in the saturated tails) go to the candidate
    nearest `previous`. None if no net explains the quote (pricing rules changed?)."""
    cands = nets_for(price_left, cost_left, cost_right, b)
    if not cands:
        return None
    if previous is None:
        return min(cands, key=abs)
    return min(cands, key=lambda n: abs(n - previous))


BATCH_FRAMES = 6  # since 30 Nov 03:32 UTC buys clear in batches of 6 frames (0.1 s)


def batch_costs(net: int, left: int, right: int, b: float = B) -> dict[str, float]:
    """What each share in one batch is charged, given the net before the batch and how many
    shares the batch buys on each side (the game's batch-clearing rule, from 30 Nov 2026).

    Opposite buys cancel out at the standing price. The side with fewer buys (or both, if equal)
    pays the standing price; the side with more pays the standing price for the matched shares
    plus, for the excess, what those shares would cost bought one after another, averaged over
    all its shares and rounded up to the cent.
    """
    standing_left = round(left_chance(net, b), 2)
    standing = {"left": min(1.0, max(0.01, standing_left)), "right": min(1.0, max(0.01, round(1 - standing_left, 2)))}
    if left == right:
        return standing
    more, fewer = ("left", "right") if left > right else ("right", "left")
    shares, matched = max(left, right), min(left, right)
    step = 1 if more == "left" else -1
    cents = matched * round(standing[more] * 100)
    n = net
    for _ in range(shares - matched):
        cents += round(costs(n, b)[more] * 100)
        n += step
    return {more: min(1.0, max(0.01, -(-cents // shares) / 100)), fewer: standing[fewer]}


@dataclass
class Market:
    """A live order book for one round, in simulation."""

    b: float = B
    net: int = 0
    trades: list = field(default_factory=list)  # (frame, trader, side, cost)

    def prices(self):
        return prices(self.net, self.b)

    def costs(self):
        return costs(self.net, self.b)

    def buy(self, side: str, frame: int = 0, trader: str = "?") -> float:
        cost = self.costs()[side]
        self.net += 1 if side == "left" else -1
        self.trades.append((frame, trader, side, cost))
        return cost
