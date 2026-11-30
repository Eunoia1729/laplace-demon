"""The digital twin: simulated rounds = physics drop + LMSR market + a population of traders.

Physics is the expensive part and doesn't depend on who trades, so drops are generated once into a
RoundBank (path, outcome, close frame, and the Monte Carlo P(left) along the way) and reused across
any number of market simulations. A market simulation steps frame by frame, as the server does:
orders land after each trader's latency, the house traders step aside as players buy, the stream
shows each trader the path up to the server's look-ahead, and betting closes 12 frames before the
ball reaches the last row.
"""
from __future__ import annotations

import math
import os
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from demon import market as mk
from demon.board import DEFAULT_BOARD
from demon.opponents import Agent, Population, View
from demon.physics import Engine, belief_tracked

BUFFER_FRAMES = 12  # stream look-ahead in the final stretch, and how early betting closes
EARLY_AHEAD_FRAMES = 48  # stream look-ahead before the final stretch
FINAL_STRETCH_FRAMES = 90  # the last frames before close, when the stream sends every 6 frames
EARLY_BROADCAST, LATE_BROADCAST = 36, 6  # frames between broadcasts, as observed on the stream
MAX_BUYS_PER_SECOND = 10
BATCH_FRAMES = mk.BATCH_FRAMES  # the market rule simulations use by default; 0 = continuous (before 30 Nov)
CHUNKED = True  # traders see the path only as the stream delivers it, in chunks
BELIEF_EVERY = 6  # frames between Monte Carlo beliefs stored in the bank (the late broadcast cadence)


@dataclass
class BankRound:
    path: np.ndarray  # float[F, 2], rounded to 0.1 as streamed
    left: bool
    close_frame: int
    belief: np.ndarray  # P(left) at frames 0, every, 2 * every, ...
    every: int = BELIEF_EVERY

    def belief_at(self, frame: int) -> float:
        return float(self.belief[min(len(self.belief) - 1, frame // self.every)])


class RoundBank:
    def __init__(self, rounds: list[BankRound]):
        self.rounds = rounds

    def __len__(self):
        return len(self.rounds)

    @classmethod
    def generate(cls, n: int, particles=48, seed=0, workers: int | None = None, progress=None) -> "RoundBank":
        """Simulate n fresh drops from uniformly random start points, with hidden nudges.

        Each drop gets its own seed from `seed`, so the bank is the same however many worker
        processes build it (default: one per CPU)."""
        seeds = np.random.SeedSequence(seed).spawn(n)
        workers = workers or os.cpu_count() or 1
        out = []
        if workers == 1:
            for s in seeds:
                out.append(_bank_round(s, particles))
                if progress:
                    progress(len(out), n)
        else:
            with ProcessPoolExecutor(workers) as pool:
                for r in pool.map(_bank_round, seeds, [particles] * n, chunksize=4):
                    out.append(r)
                    if progress:
                        progress(len(out), n)
        return cls(out)

    @classmethod
    def from_logged(cls, rounds, particles=64, every=2, seed=0, workers: int | None = None, progress=None) -> "RoundBank":
        """Real logged drops, with beliefs from tracking the rounded positions (no exact state is
        known for these; see physics.track), for evaluating against the paths the server played."""
        seeds = np.random.SeedSequence(seed).spawn(len(rounds))
        jobs = [(r.positions(), r.bucket == "left") for r in rounds]
        out = []
        with ProcessPoolExecutor(workers or os.cpu_count() or 1) as pool:
            for r in pool.map(_logged_round, jobs, seeds, [particles] * len(jobs), [every] * len(jobs), chunksize=2):
                out.append(r)
                if progress:
                    progress(len(out), len(jobs))
        return cls(out)

    def save(self, path: Path):
        lens = np.array([len(r.path) for r in self.rounds])
        blens = np.array([len(r.belief) for r in self.rounds])
        np.savez_compressed(
            path, lens=lens, blens=blens, left=np.array([r.left for r in self.rounds]),
            close=np.array([r.close_frame for r in self.rounds]),
            path=np.concatenate([r.path for r in self.rounds]),
            belief=np.concatenate([r.belief for r in self.rounds]),
            every=np.array([r.every for r in self.rounds]),
        )

    @classmethod
    def load(cls, path: Path) -> "RoundBank":
        z = np.load(path)
        paths = np.split(z["path"], np.cumsum(z["lens"])[:-1])
        beliefs = np.split(z["belief"], np.cumsum(z["blens"])[:-1])
        every = z["every"] if "every" in z else np.full(len(paths), BELIEF_EVERY)
        return cls([BankRound(p, bool(l), int(c), b, int(e))
                    for p, l, c, b, e in zip(paths, z["left"], z["close"], beliefs, every)])


def _logged_round(job, seed: np.random.SeedSequence, particles: int, every: int) -> BankRound:
    path, left = job
    belief = belief_tracked(path, np.arange(0, len(path), every), n=particles, rng=np.random.default_rng(seed))
    return BankRound(path, left, close_frame_of(path), belief, every)


def _bank_round(seed: np.random.SeedSequence, particles: int) -> BankRound:
    engine = Engine()
    b, rng = engine.board, np.random.default_rng(seed)
    start_x = float(f"{rng.uniform(b.width / 6, b.width * 5 / 6):.15g}")
    states, bucket = engine.drop(start_x, rng=rng)
    belief = engine.belief_curve(states, np.arange(0, len(states), BELIEF_EVERY), n=particles, rng=rng)
    path = np.round(states[:, :2], 1)
    return BankRound(path, bucket == "left", close_frame_of(path), belief)


def close_frame_of(path, board=DEFAULT_BOARD) -> int:
    below = np.flatnonzero(np.asarray(path)[:, 1] > board.last_row_y)
    return max(0, int(below[0]) - BUFFER_FRAMES) if len(below) else len(path)


def lookahead(frame: int, close_frame: int) -> int:
    return BUFFER_FRAMES if frame >= close_frame - FINAL_STRETCH_FRAMES else EARLY_AHEAD_FRAMES


def broadcast_frames(close_frame: int, frames: int) -> np.ndarray:
    """Frames at which the server sends a quote: sparse early, every 6 frames near the end."""
    stretch = max(0, close_frame - FINAL_STRETCH_FRAMES)
    early = np.arange(1, stretch, EARLY_BROADCAST)
    late = np.arange(stretch if stretch > 0 else 1, frames, LATE_BROADCAST)
    return np.unique(np.concatenate([early, late]))


@dataclass
class RoundResult:
    net: np.ndarray  # net shares at the end of each frame
    trades: list  # (frame, trader, side, cost)
    left: bool
    close_frame: int
    pnl: dict = field(default_factory=dict)  # trader name -> points won minus spent (outside traders)


def play(br: BankRound, agents: list[Agent], rng: np.random.Generator, budgets: dict | None = None,
         decide_at=frozenset(), watch: str | None = None, batch_frames: int | None = None,
         chunked: bool | None = None):
    """Play one round of the market over a banked drop, frame by frame.

    Buys reach the market `latency` frames after a trader decides. Under batch clearing (the
    game's rule since 30 Nov 2026; batch_frames=0 gives the old continuous market) they wait for
    their batch and clear together at one price per side, and nobody sees the new price until the
    batch has cleared.

    A generator: at each frame in `decide_at` it yields (view, shares held, budget left) for the
    trader named `watch`, before anyone acts that frame, so an outside controller (the RL env) can
    queue that trader's orders. Returns the RoundResult (as StopIteration.value)."""
    batch_frames = BATCH_FRAMES if batch_frames is None else batch_frames
    chunked = CHUNKED if chunked is None else chunked
    for a in agents:
        a.reset(rng)
    m = mk.Market()
    frames = len(br.path)
    net = np.zeros(frames, dtype=int)
    pending: list[tuple[int, int, Agent, str]] = []  # (arrival frame, order seq, agent, side)
    waiting: list[tuple[int, int, Agent, str]] = []  # arrived, waiting for their batch to clear
    seq = 0
    recent: dict[str, deque] = defaultdict(deque)
    buyers: set[str] = set()
    spent: dict[str, float] = defaultdict(float)
    held: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    budgets = dict(budgets or {})
    history: list[float] = []
    # The stream delivers the path in chunks: a message every 36 frames early in the drop (each
    # carrying the next stretch of path), every 6 near the end. Everyone gets each chunk at the
    # same moment, so everyone's view of the ball jumps together, and their reactions land in the
    # same batch. That synchronised reaction is what crowds a batch.
    sent = broadcast_frames(br.close_frame, frames)
    sent_i, seen_upto = 0, 0  # next broadcast due, and the newest frame of the path delivered so far

    def fill(agent, side, cost, f):
        m.net += 1 if side == "left" else -1
        m.trades.append((f, agent.name, side, cost))
        if not agent.house:
            buyers.add(agent.name)
            spent[agent.name] += cost
            held[agent.name][0 if side == "left" else 1] += 1
            if agent.name in budgets:
                budgets[agent.name] -= cost

    def clear(orders, f):
        """Clear one batch at one price per side. Buyers who can't afford it are turned down,
        and the price is worked out again without them."""
        def price(os):
            left = sum(1 for o in os if o[3] == "left")
            return mk.batch_costs(m.net, left, len(os) - left)
        c = price(orders)
        left_over, room = [], dict(budgets)
        for o in orders:
            name, cost = o[2].name, c[o[3]]
            if name in room:
                if cost > room[name]:
                    continue
                room[name] -= cost
            left_over.append(o)
        if len(left_over) != len(orders):
            c = price(left_over)
        for _, _, agent, side in left_over:
            fill(agent, side, c[side], f)

    for f in range(frames):
        if f < br.close_frame:
            due = sorted((o for o in pending if o[0] <= f), key=lambda o: o[:2])
            pending = [o for o in pending if o[0] > f]
            for o in due:
                agent, side = o[2], o[3]
                q = recent[agent.name]
                while q and q[0] <= f - 60:
                    q.popleft()
                if len(q) >= MAX_BUYS_PER_SECOND:
                    continue
                q.append(f)
                if batch_frames:
                    waiting.append(o)
                else:
                    cost = m.costs()[side]
                    if agent.name in budgets and cost > budgets[agent.name]:
                        continue
                    fill(agent, side, cost, f)
            if chunked and (f == 0 or (sent_i < len(sent) and f >= sent[sent_i])):
                while sent_i < len(sent) and sent[sent_i] <= f:
                    sent_i += 1
                seen_upto = max(seen_upto, min(frames - 1, f + lookahead(f, br.close_frame)))
            frontier = seen_upto if chunked else min(frames - 1, f + lookahead(f, br.close_frame))
            p, c = m.prices(), m.costs()
            view = View(
                frame=f, frontier=frontier, x=float(br.path[frontier, 0]), y=float(br.path[frontier, 1]),
                true_x=float(br.path[f, 0]), true_y=float(br.path[f, 1]), belief=br.belief_at(frontier),
                price_left=p["left"], cost_left=c["left"], cost_right=c["right"], net=m.net,
                buyers=len(buyers), price_history=history,
            )
            if f in decide_at:
                yield view, held[watch], budgets.get(watch, math.inf)
            for agent in agents:
                for side in agent.act(view):
                    if agent.latency == 0 and batch_frames:
                        waiting.append((f, seq, agent, side))  # the house acts inside the server
                    else:
                        pending.append((f + agent.latency, seq, agent, side))
                    seq += 1
            history.append(p["left"])
            if batch_frames and waiting and (f % batch_frames == batch_frames - 1 or f == br.close_frame - 1):
                clear(sorted(waiting, key=lambda o: o[:2]), f)
                waiting = []
        net[f] = m.net
    pnl = {name: held[name][0 if br.left else 1] - spent[name] for name in spent}
    return RoundResult(net=net, trades=m.trades, left=br.left, close_frame=br.close_frame, pnl=pnl)


def run_round(br: BankRound, agents: list[Agent], rng: np.random.Generator, budgets: dict | None = None) -> RoundResult:
    gen = play(br, agents, rng, budgets)
    while True:
        try:
            next(gen)
        except StopIteration as done:
            return done.value

# ---------------------------------------------------------------- summary statistics and fitting

DEPTH_BINS = (0.0, 0.25, 0.5, 0.75, 1.0)  # fractions of the way to the close frame


def flow_stats(frames: np.ndarray, nets: np.ndarray, left: bool, close_frame: int) -> np.ndarray:
    """Order-flow summary of one round, from net shares sampled at broadcast frames.

    For each quarter of the betting window: the net flow toward the eventual winner, and the
    absolute flow. Same function for logged and simulated rounds, sampled on the same schedule.
    """
    if len(frames) == 0 or close_frame <= 0:
        return np.full(2 * (len(DEPTH_BINS) - 1), np.nan)
    sign = 1 if left else -1
    edges = (np.array(DEPTH_BINS) * close_frame).astype(int)
    idx = np.searchsorted(frames, edges, side="right") - 1
    at = np.where(idx >= 0, nets[np.clip(idx, 0, None)], 0)
    d = np.diff(at)
    return np.concatenate([sign * d, np.abs(d)]).astype(float)


def logged_stats(rounds) -> np.ndarray:
    rows = []
    for r in rounds:
        f, n = r.net_series()
        cf = r.close_frame()
        if cf:
            rows.append(flow_stats(f, n, r.bucket == "left", cf))
    return np.array(rows)


GAP_BINS = (-1.0, -0.3, -0.15, -0.05, 0.05, 0.15, 0.3, 1.0)


def reaction_points(frames, nets, prices_left, beliefs) -> np.ndarray:
    """How the market reacts to a mispricing: for each pair of consecutive broadcasts, the gap
    between the forecast and the price at the first, the net shares bought by the second, and
    whether it was an early (chunk) interval or a late (single batch) one. Rows: (gap, dnet, early)."""
    rows = []
    for i in range(len(frames) - 1):
        rows.append((beliefs[i] - prices_left[i], nets[i + 1] - nets[i], float(frames[i + 1] - frames[i] > 12)))
    return np.array(rows).reshape(-1, 3)


def reaction_curve(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean net shares bought after a gap, per gap bin, for early and late intervals (14 values),
    and their standard errors."""
    means, ses = [], []
    for early in (1.0, 0.0):
        for lo, hi in zip(GAP_BINS, GAP_BINS[1:]):
            d = points[(points[:, 2] == early) & (points[:, 0] >= lo) & (points[:, 0] < hi), 1]
            means.append(d.mean() if len(d) else np.nan)
            ses.append(d.std() / math.sqrt(len(d)) if len(d) > 1 else np.nan)
    return np.array(means), np.array(ses)


def logged_reaction(rounds, belief_bank: "RoundBank") -> np.ndarray:
    """reaction_points over logged rounds, with beliefs from a bank built from the same rounds."""
    pts = []
    for r, br in zip(rounds, belief_bank.rounds):
        t = [x for x in r.ticks if x["open"] and x["net"] is not None and x["frame"] is not None and x["frontier"] is not None]
        if len(t) > 1:
            pts.append(reaction_points([x["frame"] for x in t], [x["net"] for x in t], [x["price_left"] for x in t],
                                       [br.belief_at(x["frontier"]) for x in t]))
    return np.concatenate(pts)


def simulated_stats(bank: RoundBank, pop: Population, n: int, rng, reaction=False):
    """Flow statistics (and, with reaction=True, reaction points) for n simulated rounds."""
    rows, pts = [], []
    for i in rng.choice(len(bank), size=n):
        br = bank.rounds[i]
        res = run_round(br, pop.sample(rng), rng)
        bf = broadcast_frames(br.close_frame, len(br.path))
        rows.append(flow_stats(bf, res.net[bf], br.left, br.close_frame))
        if reaction:
            bf = bf[bf < br.close_frame]
            nets = res.net[bf]
            pts.append(reaction_points(bf, nets, [mk.prices(int(x))["left"] for x in nets],
                                       [br.belief_at(min(len(br.path) - 1, f + lookahead(f, br.close_frame))) for f in bf]))
    if reaction:
        return np.array(rows), np.concatenate(pts)
    return np.array(rows)


def stats_distance(sim: np.ndarray, real: np.ndarray) -> float:
    """Squared distance between mean statistics, scaled by the real data's standard error."""
    mu_r, mu_s = np.nanmean(real, 0), np.nanmean(sim, 0)
    se = np.nanstd(real, 0) / math.sqrt(max(1, len(real))) + 0.25
    return float(np.sum(((mu_s - mu_r) / se) ** 2))


def reaction_distance(sim_points: np.ndarray, real_curve: tuple[np.ndarray, np.ndarray]) -> float:
    mu_r, se_r = real_curve
    mu_s, _ = reaction_curve(sim_points)
    ok = ~(np.isnan(mu_r) | np.isnan(mu_s))
    return float(np.sum(((mu_s[ok] - mu_r[ok]) / (se_r[ok] + 0.1)) ** 2))


def fit_population(real: np.ndarray, bank: RoundBank, iters=8, samples=24, rounds_per_eval=80, elite=6,
                   seed=0, progress=None, real_reaction: np.ndarray | None = None) -> tuple[Population, float]:
    """Fit population parameters to logged order-flow statistics with the cross-entropy method.

    `real` is logged_stats(rounds). With `real_reaction` (logged_reaction(...)), the fit also
    matches how hard the market buys right after a mispricing, early and late in the drop, which
    is what decides the price a buy actually gets. Simulation-based and noisy by design; it
    recovers the gross shape of who trades when, not any individual bot.
    """
    rng = np.random.default_rng(seed)
    curve = reaction_curve(real_reaction) if real_reaction is not None else None
    lo, hi = (np.array(v, dtype=float) for v in zip(*Population.SPACE.values()))
    mean, std = Population().vector(), (hi - lo) / 4
    best, best_d = Population.from_vector(mean), math.inf
    for it in range(iters):
        cand = np.clip(rng.normal(mean, std, (samples, len(mean))), lo, hi)
        scores = []
        for v in cand:
            pop = Population.from_vector(v)
            if curve is None:
                d = stats_distance(simulated_stats(bank, pop, rounds_per_eval, rng), real)
            else:
                rows, pts = simulated_stats(bank, pop, rounds_per_eval, rng, reaction=True)
                d = stats_distance(rows, real) + reaction_distance(pts, curve)
            scores.append(d)
            if d < best_d:
                best, best_d = pop, d
        top = cand[np.argsort(scores)[:elite]]
        mean, std = top.mean(0), top.std(0) + (hi - lo) * 0.01
        if progress:
            progress(it + 1, iters, best_d, best)
    return best, best_d


# ---------------------------------------------------------------- strategies and RL

def evaluate(make_hero, bank: RoundBank, pop: Population, n: int = 1000, seed=0, budget=None) -> dict:
    """Play `make_hero()` (a fresh Agent per round) against the population over n banked drops."""
    rng = np.random.default_rng(seed)
    pnls, volumes = [], []
    for i in rng.choice(len(bank), size=n):
        hero = make_hero()
        hero.name = "hero"
        agents = pop.sample(rng) + [hero]
        res = run_round(bank.rounds[i], agents, rng, budgets={"hero": budget} if budget else None)
        pnls.append(res.pnl.get("hero", 0.0))
        volumes.append(sum(1 for t in res.trades if t[1] == "hero"))
    pnls = np.array(pnls)
    return {
        "rounds": n,
        "mean_pnl": float(pnls.mean()),
        "stderr": float(pnls.std() / math.sqrt(n)),
        "total_pnl": float(pnls.sum()),
        "traded_rounds": float(np.mean(np.array(volumes) > 0)),
        "shares_per_round": float(np.mean(volumes)),
        "win_rate": float(np.mean(pnls[np.array(volumes) > 0] > 0)) if any(volumes) else float("nan"),
    }


class _Seat(Agent):
    """The RL agent's seat at the table: the env queues orders here before the traders act."""

    name = "hero"

    def __init__(self, latency):
        self.latency, self.orders = latency, []

    def act(self, view):
        out, self.orders = self.orders, []
        return out


class BounceEnv:
    """A gymnasium-style environment: one episode is one round.

    Every `decision_every` frames the agent picks an action: 0 = hold, 1..K = buy that many Left
    shares, K+1..2K = buy (a - K) Right shares. Observation (float32[10]): frontier x and y,
    belief, price, both costs, frames into the round / 600, shares held each side / 10, and
    budget left / 10. Reward is the round's profit, paid when the episode ends.
    """

    obs_size = 10

    def __init__(self, bank: RoundBank, population: Population | None = None, max_burst=5,
                 decision_every=6, budget=10.0, latency=3, seed=None):
        self.bank, self.pop = bank, population or Population()
        self.K, self.every, self.budget, self.latency = max_burst, decision_every, budget, latency
        self.n_actions = 2 * max_burst + 1
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        br = self.bank.rounds[self.rng.integers(len(self.bank))]
        self.seat = _Seat(self.latency)
        agents = self.pop.sample(self.rng) + [self.seat]
        self._game = play(br, agents, self.rng, budgets={"hero": self.budget},
                          decide_at=frozenset(range(0, br.close_frame, self.every)), watch="hero")
        return self._advance()[0], {}

    def step(self, action: int):
        a = int(action)
        self.seat.orders = ["left"] * a if a <= self.K else ["right"] * (a - self.K)
        return self._advance()

    def _advance(self):
        try:
            view, shares, budget = next(self._game)
        except StopIteration as done:
            return np.zeros(self.obs_size, np.float32), float(done.value.pnl.get("hero", 0.0)), True, False, {"result": done.value}
        obs = np.array([view.x / 400, view.y / 560, view.belief, view.price_left, view.cost_left, view.cost_right,
                        view.frame / 600, shares[0] / 10, shares[1] / 10, budget / 10], dtype=np.float32)
        return obs, 0.0, False, False, {}
