"""Simulated traders, and fitting a population of them to logged order flow.

Every trader, including a strategy under test, implements the same tiny interface: `reset(rng)` at
the start of a round, then `act(view)` every frame while betting is open, returning the sides it
wants to buy this frame. Orders reach the market `latency` frames later, at whatever price holds
then, and the market enforces the server's 10-buys-per-second limit.

Archetypes:
  HouseTrader     the server's own counterparty: naive guess from the ball's position, clicks at
                  human speed, steps aside one by one as real players start buying.
  InformedTrader  a stream-reading bot: knows the Monte Carlo chance of each side from the newest
                  frame it has been sent, buys whatever is cheap against it.
  NoiseTrader     a human clicking on gut feel: mostly follows the side the ball is on.
  MomentumTrader  buys whichever side's price has been rising.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from demon.board import DEFAULT_BOARD


@dataclass
class View:
    """What a trader can see at one frame."""

    frame: int
    frontier: int  # newest frame of the path the stream has delivered
    x: float  # ball position at the frontier
    y: float
    true_x: float  # ball position at the current frame (only the house sees this)
    true_y: float
    belief: float  # Monte Carlo P(left) from the exact state at the frontier
    price_left: float
    cost_left: float
    cost_right: float
    net: int
    buyers: int  # distinct non-house traders who have bought this round
    price_history: list  # price_left at each earlier frame


class Agent:
    name = "agent"
    house = False
    latency = 0  # frames between deciding and the buy reaching the market

    def reset(self, rng: np.random.Generator):
        self.rng = rng

    def act(self, view: View) -> list[str]:
        return []


def house_guess(x, y, board=DEFAULT_BOARD, full_lean=0.5):
    """The counterparty's naive P(left): surer the further from the middle and the lower down."""
    half = board.width / 2
    lean = min(1.0, abs(half - x) / (half - board.wall_inset(y)) / full_lean)
    depth = min(1.0, max(0.0, y / board.last_row_y))
    sure = lean * depth**2 / 2
    return 0.5 + sure if x < half else 0.5 - sure


class HouseTrader(Agent):
    """One of the server's five pretend traders. Trader `number` steps aside once
    5 - number distinct players have bought, so the last one goes first."""

    house = True
    EDGE, FIRST_LOOK, CLICK, PAUSE, COUNT = 0.03, (8, 30), (7, 12), (10, 30), 5

    def __init__(self, number: int):
        self.number, self.name = number, f"house{number}"

    def reset(self, rng):
        super().reset(rng)
        self.due = self._between(self.FIRST_LOOK)
        self.stopped = False

    def _between(self, frames):
        lo, hi = frames
        return lo + int(self.rng.random() * (hi - lo + 1))

    def act(self, v: View):
        if self.stopped or v.frame < self.due:
            return []
        if v.buyers >= self.COUNT - self.number:
            self.stopped = True
            return []
        gap = house_guess(v.true_x, v.true_y) - v.price_left
        if abs(gap) < self.EDGE:
            self.due = v.frame + self._between(self.PAUSE)
            return []
        self.due = v.frame + self._between(self.CLICK)
        return ["left" if gap > 0 else "right"]


@dataclass
class InformedTrader(Agent):
    """Buys the side whose estimated chance beats its cost by `edge`, once confident enough.

    belief_noise is extra noise on the belief in logit space (a worse model than the twin's);
    period is how often it looks, in frames; burst is how many shares it buys per look.
    """

    name: str = "informed"
    edge: float = 0.05
    min_confidence: float = 0.5
    belief_noise: float = 0.3
    latency: int = 3
    period: int = 6
    burst: int = 3
    max_cost: float = 0.99
    min_cost: float = 0.0  # skip longshots quoted below this (their fills run far above the quote)

    def reset(self, rng):
        super().reset(rng)
        self.next = int(rng.integers(0, self.period))

    def act(self, v: View):
        if v.frame < self.next:
            return []
        self.next = v.frame + self.period
        b = min(max(v.belief, 1e-4), 1 - 1e-4)
        b = 1 / (1 + math.exp(-(math.log(b / (1 - b)) + self.rng.normal(0, self.belief_noise))))
        side, p, c = ("left", b, v.cost_left) if b >= 0.5 else ("right", 1 - b, v.cost_right)
        if p < self.min_confidence or p - c < self.edge or c > self.max_cost or c < self.min_cost:
            return []
        return [side] * self.burst


@dataclass
class NoiseTrader(Agent):
    """A person clicking: buys at `rate` clicks/second while the urge lasts, mostly on the side
    the ball is currently on (`follow`), otherwise at random."""

    name: str = "noise"
    rate: float = 3.0
    follow: float = 0.7
    activity: float = 0.5  # chance of being active at any given second
    latency: int = 9

    def reset(self, rng):
        super().reset(rng)
        self.active = rng.random() < self.activity

    def act(self, v: View):
        if v.frame % 60 == 0:
            self.active = self.rng.random() < self.activity
        if not self.active or self.rng.random() >= self.rate / 60:
            return []
        if self.rng.random() < self.follow:
            return ["left" if v.x < DEFAULT_BOARD.width / 2 else "right"]
        return ["left" if self.rng.random() < 0.5 else "right"]


@dataclass
class MomentumTrader(Agent):
    name: str = "momentum"
    lookback: int = 30
    threshold: float = 0.05
    period: int = 6
    latency: int = 4

    def act(self, v: View):
        if v.frame % self.period or len(v.price_history) <= self.lookback:
            return []
        move = v.price_left - v.price_history[-self.lookback]
        if abs(move) < self.threshold:
            return []
        return ["left" if move > 0 else "right"]


@dataclass
class Population:
    """How many of each outside trader take part in a round (Poisson around these means),
    plus the house traders, who are always there until players displace them. Snipers are
    informed traders who only act once nearly sure, and then buy in bursts."""

    informed: float = 3.0
    informed_proto: InformedTrader = field(default_factory=InformedTrader)
    sniper: float = 2.0
    sniper_proto: InformedTrader = field(default_factory=lambda: InformedTrader(
        name="sniper", edge=0.0, min_confidence=0.9, belief_noise=0.3, latency=2, burst=5))
    noise: float = 4.0
    noise_proto: NoiseTrader = field(default_factory=NoiseTrader)
    momentum: float = 1.0
    momentum_proto: MomentumTrader = field(default_factory=MomentumTrader)
    house: bool = True

    def sample(self, rng: np.random.Generator) -> list[Agent]:
        agents: list[Agent] = [HouseTrader(i) for i in range(HouseTrader.COUNT)] if self.house else []
        for mean, proto in ((self.informed, self.informed_proto), (self.sniper, self.sniper_proto),
                            (self.noise, self.noise_proto), (self.momentum, self.momentum_proto)):
            for i in range(rng.poisson(mean)):
                agents.append(replace(proto, name=f"{proto.name}{i}"))
        return agents

    # The fitted parameters, as a flat vector, for search.
    SPACE = {  # name: (low, high)
        "informed": (0.0, 15.0),
        "informed_edge": (0.0, 0.3),
        "informed_noise": (0.0, 2.0),
        "informed_latency": (0, 20),
        "sniper": (0.0, 10.0),
        "sniper_confidence": (0.7, 0.995),
        "sniper_burst": (1, 10),
        "noise": (0.0, 20.0),
        "noise_follow": (0.3, 1.0),
        "momentum": (0.0, 8.0),
    }

    def vector(self) -> np.ndarray:
        i, s = self.informed_proto, self.sniper_proto
        return np.array([self.informed, i.edge, i.belief_noise, i.latency, self.sniper, s.min_confidence,
                         s.burst, self.noise, self.noise_proto.follow, self.momentum], dtype=float)

    @classmethod
    def from_vector(cls, v) -> "Population":
        v = [min(max(x, lo), hi) for x, (lo, hi) in zip(v, cls.SPACE.values())]
        return cls(
            informed=v[0],
            informed_proto=InformedTrader(edge=v[1], belief_noise=v[2], latency=int(round(v[3]))),
            sniper=v[4],
            sniper_proto=InformedTrader(name="sniper", edge=0.0, min_confidence=v[5], belief_noise=0.3,
                                        latency=2, burst=int(round(v[6]))),
            noise=v[7],
            noise_proto=NoiseTrader(follow=v[8]),
            momentum=v[9],
        )

    @classmethod
    def from_dict(cls, d: dict) -> "Population":
        base = dict(zip(cls.SPACE, cls().vector()))
        base.update(d)
        return cls.from_vector([base[k] for k in cls.SPACE])

    def describe(self) -> dict:
        return dict(zip(self.SPACE, np.round(self.vector(), 3).tolist()))
