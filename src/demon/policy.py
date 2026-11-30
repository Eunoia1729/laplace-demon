"""A learned trading policy, trained in the digital twin with evolution strategies (ES).

The policy is a small MLP that looks at the market every `period` frames and picks one of
hold / buy 1 or 3 Left / buy 1 or 3 Right. ES (antithetic Gaussian perturbations of the weights,
rank-normalised returns, as in Salimans et al. 2017) needs only episode returns, so it trains on
the frame-accurate simulator directly and parallelises over CPU cores, which is where the cost is.
Each generation scores every perturbation on the same rounds and opponents (common random
numbers), so differences come from the policy, not the luck of the draw.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from demon.board import DEFAULT_BOARD
from demon.opponents import Agent, Population, View
from demon.sim import BankRound, RoundBank, run_round

ACTIONS = [(None, 0), ("left", 1), ("left", 3), ("right", 1), ("right", 3)]
N_FEATURES = 10


def side_features(v: View, held: list[int], budget: float, side: str) -> np.ndarray:
    """Features of buying `side`, seen from that side. Mirroring the board swaps the two sides'
    features exactly, so a policy built on them cannot learn a preference for Left or Right."""
    belief, price, cost = (v.belief, v.price_left, v.cost_left) if side == "left" else \
        (1 - v.belief, 1 - v.price_left, v.cost_right)
    mine, theirs = (held[0], held[1]) if side == "left" else (held[1], held[0])
    depth = min(1.0, v.y / 516)
    return np.array([
        belief - cost,  # edge
        belief - 0.5,
        price - 0.5,
        depth,
        depth * (belief - price),  # how much to trust our view over the market, by depth
        abs(v.x - 200) / 200,
        (mine - theirs) / 10,
        min(budget, 20) / 10,
        v.frame / 600,
        1.0,
    ])


@dataclass
class MLP:
    """Scores buying 1 or 3 shares of one side from that side's features; holding scores 0."""

    hidden: int = 16
    params: np.ndarray = field(default=None)

    def __post_init__(self):
        if self.params is None:
            self.params = np.zeros(self.size)

    @property
    def size(self) -> int:
        return N_FEATURES * self.hidden + self.hidden + self.hidden * 2 + 2

    def side_scores(self, x: np.ndarray, params=None) -> np.ndarray:
        p = self.params if params is None else params
        h, i = self.hidden, 0
        W1 = p[i : i + N_FEATURES * h].reshape(N_FEATURES, h); i += N_FEATURES * h
        b1 = p[i : i + h]; i += h
        W2 = p[i : i + h * 2].reshape(h, 2); i += h * 2
        b2 = p[i : i + 2]
        return base_scores(x) + np.tanh(x @ W1 + b1) @ W2 + b2

    def logits(self, left: np.ndarray, right: np.ndarray, params=None) -> np.ndarray:
        return np.concatenate([[0.0], self.side_scores(left, params), self.side_scores(right, params)])


BASE_EDGE, BASE_SCALE = 0.15, 20.0


def base_scores(x: np.ndarray) -> np.ndarray:
    """The edge rule as scores for (buy 1, buy 3): buy 3 when the edge beats BASE_EDGE, else hold.
    The MLP is a residual on this, so an untrained policy (all-zero weights) is that rule, and ES
    learns when to deviate from it instead of having to discover trading from nothing."""
    score = BASE_SCALE * (x[0] - BASE_EDGE)
    return np.array([score - 1, score])


class PolicyTrader(Agent):
    """Plays a fixed MLP greedily. Keeps track of its own holdings and budget for its features."""

    def __init__(self, net: MLP, params=None, latency=12, period=6, budget=10.0, name="hero", min_cost=0.0,
                 min_depth=0.0):
        self.net, self.params, self.latency, self.period, self.budget0, self.name = net, params, latency, period, budget, name
        self.min_cost = min_cost  # never buy a side quoted below this
        # Never buy before the ball is this deep, as a fraction of the last pin row's height (the
        # live depth gate: early buys land in crowded batches).
        self.min_y = min_depth * DEFAULT_BOARD.last_row_y

    def reset(self, rng):
        super().reset(rng)
        self.held, self.budget = [0, 0], self.budget0
        self.next = 0

    def act(self, v: View):
        if v.frame < self.next or v.y < self.min_y:
            return []
        self.next = v.frame + self.period
        left = side_features(v, self.held, self.budget, "left")
        right = side_features(v, self.held, self.budget, "right")
        side, k = ACTIONS[int(np.argmax(self.net.logits(left, right, self.params)))]
        if side is None:
            return []
        cost = v.cost_left if side == "left" else v.cost_right
        if cost < self.min_cost:
            return []
        # Track holdings at the quoted cost (the fill may differ a little after latency).
        k = min(k, int(self.budget // max(cost, 0.01)))
        self.held[0 if side == "left" else 1] += k
        self.budget -= k * cost
        return [side] * k


# ---------------------------------------------------------------- ES training

_W: dict = {}


def _init(bank, pop, net, latency, budget, min_cost, min_depth=0.0):
    _W.update(bank=bank, pop=pop, net=net, latency=latency, budget=budget, min_cost=min_cost, min_depth=min_depth)


def _score(args):
    params, round_ids, seed = args
    rng = np.random.default_rng(seed)
    bank, pop, net = _W["bank"], _W["pop"], _W["net"]
    total = 0.0
    for i, rid in enumerate(round_ids):
        r = np.random.default_rng([seed, i])
        hero = PolicyTrader(net, params, latency=_W["latency"], budget=_W["budget"], min_cost=_W["min_cost"],
                            min_depth=_W["min_depth"])
        res = run_round(bank.rounds[rid], pop.sample(r) + [hero], r, budgets={"hero": _W["budget"]})
        total += res.pnl.get("hero", 0.0)
    return total / len(round_ids)


def mirrored(br: BankRound) -> BankRound:
    """The same drop reflected about the centre line: identical physics, sides swapped."""
    path = br.path.copy()
    path[:, 0] = 400 - path[:, 0]
    return BankRound(path, not br.left, br.close_frame, 1 - br.belief, br.every)


def train_es(bank: RoundBank, pop: Population, generations=100, pairs=16, rounds_per_gen=96, sigma=0.1,
             lr=0.05, hidden=16, latency=12, budget=10.0, min_cost=0.0, seed=0, workers=None, progress=None, min_depth=0.0) -> MLP:
    net = MLP(hidden)
    rng = np.random.default_rng(seed)
    bank = RoundBank(bank.rounds + [mirrored(r) for r in bank.rounds])
    theta = np.zeros(net.size)  # = the base edge rule
    m, v = np.zeros_like(theta), np.zeros_like(theta)  # Adam
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(bank, pop, net, latency, budget, min_cost,
                                                                            min_depth)) as pool:
        for g in range(generations):
            ids = rng.choice(len(bank), size=rounds_per_gen)
            crn = int(rng.integers(1 << 31))
            eps = rng.normal(0, 1, (pairs, net.size))
            cands = [theta + sigma * e for e in eps] + [theta - sigma * e for e in eps]
            returns = np.array(list(pool.map(_score, [(c, ids, crn) for c in cands])))
            ranks = np.empty(len(returns)); ranks[np.argsort(returns)] = np.arange(len(returns))
            util = ranks / (len(returns) - 1) - 0.5
            grad = (util[:pairs] - util[pairs:]) @ eps / (2 * pairs * sigma)
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            theta += lr * (m / (1 - 0.9 ** (g + 1))) / (np.sqrt(v / (1 - 0.999 ** (g + 1))) + 1e-8)
            if progress:
                progress(g + 1, generations, float(returns.mean()))
    net.params = theta
    return net
