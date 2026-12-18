"""Live trading on bouncemarket: track the ball, compute P(left), and buy when it beats the price.

The trader reuses the simulator's strategy objects (opponents.Agent subclasses) unchanged: each
stream message is turned into the same View the backtests use, and the agent's act() decides. So
what runs live is exactly what was evaluated in the twin.

One account, one stream. The stream is also recorded to data/raw like the logger does, every
decision to data/live/decisions.jsonl and every buy (with the server's answer and round-trip
time) to data/live/buys.jsonl. Guardrails: buys are paced under the server's 10/s limit, each
round's spending is capped, and the trader stops buying (and never resets) once points drop
below a floor.
"""
from __future__ import annotations

import collections
import json
import logging
import math
import queue
import random
import sys
import threading
import time
import uuid
from pathlib import Path

import httpx
import numpy as np

B_LMSR = 7.0  # the game's LMSR liquidity

# P(left) = sigmoid(a + b*logit(belief) + c*logit(price_left)) by depth (y / last row), fitted by
# logistic regression on 265,864 chunks of 10,665 rounds (2026-12-01/02). Our forecast alone is
# underconfident in some places and the market price carries information it lacks.
# Share counts learned offline (GRPO on 9,007 recorded drops, fills fitted to the E21 exploration
# run), by depth band (rows: 0.25, 0.5, 0.75, 0.9) and recalibrated gap (columns: 0.05, 0.1, 0.15, 0.2, 0.3),
# capped at --explore-max (E22 used 4, E23 the full table).
SIZE_DEPTHS, SIZE_GAPS = (0.25, 0.5, 0.75, 0.9), (0.05, 0.1, 0.15, 0.2, 0.3)
SIZE_TABLE = ((0, 1, 1, 5, 5), (1, 1, 3, 5, 5), (1, 3, 3, 5, 5), (1, 3, 3, 5, 5))


def table_size(depth: float, gap: float, depths=SIZE_DEPTHS, gaps=SIZE_GAPS, table=SIZE_TABLE) -> int:
    i = max(0, sum(depth >= d for d in depths) - 1)  # above the first depth edge, the first row
    j = sum(gap >= g for g in gaps) - 1
    return table[i][j] if j >= 0 else 0


# Flow decisions' own gap columns (same as scripts/learn_policy.py FLOW_GAPS), and the starting flow table:
# roughly the shrunk LMSR rule at a 0.5 quote.
FLOW_GAPS = (0.02, 0.04, 0.06, 0.1, 0.15, 0.2, 0.3)
FLOW_TABLE = ((1, 1, 1, 1, 2, 3, 4),) * 4

ENSEMBLE = [(0.25, -0.071, 0.612, 0.590), (0.5, -0.087, 0.576, 0.750), (0.75, -0.063, 0.565, 0.700),
            (0.9, -0.038, 0.679, 0.591), (9.9, -0.079, 0.799, 0.532)]


def _logit(x):
    x = min(max(x, 1e-3), 1 - 1e-3)
    return float(np.log(x / (1 - x)))


# Stacked forecast, fitted on 1,720 replayed drops (Dec 3-4, the live tracker at k=128): per depth bin,
# P(left) = sigmoid(w0 + w1 logit(belief) + w2 logit(price) + w3 (logit(price) - its previous value)
#                   + w4 (logit(belief) - its previous value)), previous = the last game event this drop.
# The price-move weight is negative mid-drop (the crowd's moves partly revert) and the belief-move weight
# positive. Out of sample it found ~50% more gaps of 0.15+ than ENSEMBLE, with the same profit per share.
STACK = [(0.25, 0.026, 1.162, 0.045, 0.063, -0.361), (0.5, -0.086, 0.662, 0.889, -0.339, 0.027),
         (0.75, -0.065, 0.558, 0.69, -0.109, 0.252), (0.9, 0.033, 0.454, 0.716, -0.178, 0.364),
         (9.0, -0.005, 0.781, 0.506, 0.065, 0.191)]


def stack_forecast(belief, price_left, depth, prev_belief, prev_price) -> float:
    lb, lp = _logit(belief), _logit(price_left)
    dlb = lb - _logit(prev_belief) if prev_belief is not None else 0.0
    dlp = lp - _logit(prev_price) if prev_price is not None else 0.0
    for top, w0, w1, w2, w3, w4 in STACK:
        if depth < top:
            return float(1 / (1 + np.exp(-(w0 + w1 * lb + w2 * lp + w3 * dlp + w4 * dlb))))
    return belief


def ensemble_forecast(belief: float, price_left: float, depth: float) -> float:
    for top, a, b, c in ENSEMBLE:
        if depth < top:
            return float(1 / (1 + np.exp(-(a + b * _logit(belief) + c * _logit(price_left)))))
    return belief

from demon import fast
from demon import market as mk
from demon import rl
from demon.logger import BASE_URL, FULL_RETRY_SECONDS, USER_AGENT, RawWriter, iter_sse
from demon.opponents import Agent, View
from demon.physics import Engine, filtered_states

log = logging.getLogger("demon.live")
FPS = 60


class Tracker:
    """physics.track, a chunk of frames at a time, on the compiled kernel."""

    def __init__(self, particles=500, rng=None, edge_std=0.01, jitter=(1e-4, 1e-3)):
        # 500 particles forecast as well as 2000 on logged drops (Brier 0.189 vs 0.189 mid-drop)
        # at a quarter of the cost, which is time the fast bots use to get in first.
        self.n, self.rng, self.edge_std, self.jitter = particles, rng or np.random.default_rng(), edge_std, jitter
        self.engine = Engine()
        self.path: list = []
        self.all_particles = False  # belief over every weighted particle (see fast.p_left_weighted)
        self.seed_base = 0

    def start(self, first):
        self.s = np.zeros((self.n, 4))
        self.s[:, 0] = first[0] + self.rng.uniform(-0.05, 0.05, self.n)
        self.logw = np.zeros(self.n)
        self.path = [first]
        self.seed_base = int(self.rng.integers(1 << 30))

    def observe(self, pos):
        """The next frame's rounded position."""
        self.observe_many([pos])

    def observe_many(self, positions):
        """The next frames' rounded positions, in one compiled pass. A chunk can be 48 frames, and
        stepping the filter frame by frame from Python cost ~1.3 ms a frame on the VM."""
        positions = list(positions)
        while positions:
            done, lost = fast.track(self.s, self.logw, positions, self.edge_std, self.jitter)
            self.path.extend(positions[:done])
            positions = positions[done:]
            if lost:  # re-seed locally from the path so far
                self.s = filtered_states(np.array(self.path), self.engine, self.n, self.rng)
                self.logw[:] = 0

    def belief(self, k=128) -> float:
        w = np.exp(self.logw - self.logw.max())
        # Rollouts from high up are long: on the VM all 500 particles take 54 ms at depth 0.5-0.75
        # (15 ms for 128) but 21 ms past 0.75 (5 ms), so the full estimate starts at depth 0.75,
        # where most decisions are, to keep within the 0.1 s batch.
        if self.all_particles and self.path and self.path[-1][1] >= 0.75 * self.engine.board.last_row_y:
            return fast.p_left_weighted(self.s, w, np.arange(self.seed_base, self.seed_base + self.n))
        pick = self.rng.choice(self.n, size=k, p=w / w.sum())
        return fast.p_left(self.s[pick])


SOFTNESS = 7  # the server's PRICE_SOFTNESS


def _lmsr_cost(net):
    """What the next share of a side costs when that side is net shares ahead (the server's costs_for_net)."""
    p = 1 / (1 + math.exp(-max(-700.0, min(700.0, net / SOFTNESS))))
    return SOFTNESS * math.log(1 - p + p * math.exp(1 / SOFTNESS))


def next_cost(paid):
    """The cost of one more share of a side, just after one of its shares cost `paid`.

    Since 16 Dec the server sends no price between broadcasts, and fills cost whatever the fastest bots left
    the price at. A share's own cost is the one exact reading of the market we get, so invert it to the net
    position it was bought at and step one share on."""
    if paid >= 1.0:
        return 1.0
    e = math.exp(1 / SOFTNESS)
    p = (math.exp(max(paid, 0.005) / SOFTNESS) - 1) / (e - 1)
    p = min(max(p, 1e-6), 1 - 1e-6)
    return min(1.0, max(0.01, _lmsr_cost(SOFTNESS * math.log(p / (1 - p)) + 1)))


def other_cost(paid):
    """The cost of a share of the other side, just after one share of this side cost `paid`."""
    if paid >= 1.0:
        return 0.01
    e = math.exp(1 / SOFTNESS)
    p = (math.exp(max(paid, 0.005) / SOFTNESS) - 1) / (e - 1)
    p = min(max(p, 1e-6), 1 - 1e-6)
    return min(1.0, max(0.01, _lmsr_cost(-(SOFTNESS * math.log(p / (1 - p)) + 1))))


def trader_id(data_dir: Path) -> str:
    path = Path(data_dir) / "trader_id"
    if path.exists():
        return path.read_text().strip()
    pid = str(uuid.uuid4())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pid)
    return pid


class LiveTrader:
    def __init__(self, agent: Agent, data_dir: Path, name: str | None = None, base_url=BASE_URL, dry_run=False,
                 max_rounds=None, min_points=3.0, max_spend_per_round=5.0, max_buys_per_second=8,
                 spend_fraction=None, min_depth=0.0, size=1, fade_size=0, fade_min=10, fade_max_spend=2.0,
                 fade_only=False, fade_min_price=0.0, fade_spend_fraction=None,
                 auto_reset=False, big_gap=None, big_size=None, mid_gap=None, mid_size=None, big_override=False, big_min_depth=None, big_max_depth=None,
                 early_frames=None, early_min=0.6, early_shrink=0.85, early_margin=0.03, early_max=10, gap_rule=None, ensemble=False, max_cost=1.0,
                 ens_gap=None, ens_size=2, ens_min_depth=0.25, ens_max_depth=0.75, ens_max_spend=2.0,
                 explore=False, explore_prob=0.3, explore_max=5, explore_min_gap=0.05, explore_min_depth=0.25,
                 explore_spend=4.0, seed=None, size_table=False, policy_file=None, explore_eps=0.0, explore_kmax=None,
                 explore_wide=False, forecast="ensemble", react_price=False, explore_boost_gap=None, explore_boost_kmin=5, explore_cheap_eps=None,
                 flow_gap=None, flow_prob=1.0, flow_split=0.5, flow_spend_fraction=0.08, flow_max=(1,), flow_shrink=0.5,
                 flow_table=False, flow_eps=0.0, flow_kmax=10, flow_rate=None, belief_all_prob=0.0,
                 rl_policy=None, rl_eps=0.1, rl_temp=1.0, rl_span=2, rl_alt_hours=False,
                 probe_margin=None, probe_max=10, switch_interval=None, probe_fade=None):
        self.agent, self.data, self.name, self.url = agent, Path(data_dir), name, base_url
        self.dry, self.max_rounds, self.min_points = dry_run, max_rounds, min_points
        self.max_spend, self.max_rate, self.spend_fraction = max_spend_per_round, max_buys_per_second, spend_fraction
        # Live, buys made before the ball is this deep (as a fraction of the last pin row's height)
        # mostly landed in crowded batches and lost; late ones made most of the profit.
        self.min_depth, self.size = min_depth, size
        # Fading: a batch where the crowd buys `fade_min`+ shares of one side overshoots (bought
        # sides won 54-73% against post-batch prices of 0.64-0.88 on 1 Dec), so right after one,
        # buy `fade_size` shares of the other side, spending at most `fade_max_spend` a round.
        self.fade_size, self.fade_min, self.fade_max_spend = fade_size, fade_min, fade_max_spend
        self.fade_only = fade_only  # run only the fade (for a test account)
        # Only fade when the crowd pushed its side to at least this price: below ~0.6 there was no
        # overshoot to take (1 Dec: +0.14/share with the filter, +0.09 without, out of sample).
        self.fade_min_price = fade_min_price
        self.fade_spend_fraction = fade_spend_fraction  # per-round fade cap as a share of points
        # For a test account only: when it's broke (below the floor, holding nothing), start over
        # at 10 points instead of sitting idle.
        self.auto_reset, self.last_reset_try = auto_reset, 0.0
        # Buy big_size shares instead of size when the forecast beats the quote by big_gap or more:
        # a big mispricing draws a big crowd into the batch, and the more of them there are, the
        # less our extra shares move the average price.
        self.big_gap, self.big_size = big_gap, big_size
        self.mid_gap, self.mid_size = mid_gap, mid_size  # a middle tier below big_gap
        # Buy on any gap >= big_gap even when the policy or min_cost says no, from depth big_min_depth.
        self.big_override, self.big_min_depth = big_override, big_min_depth
        self.big_max_depth = big_max_depth  # and only above this depth (to stay out of another bot's trades)
        # Opening bet: in the first early_frames frames of a drop the market still sits at 0.5 while our
        # forecast (from the 49 positions sent with the drop) is already calibrated. Bet once, sized
        # Kelly-style for LMSR: buy until the standing price reaches the shrunk forecast minus a margin.
        self.early_frames, self.early_min, self.early_shrink = early_frames, early_min, early_shrink
        self.early_margin, self.early_max = early_margin, early_max
        self.gap_rule = gap_rule  # if set, replace the policy: buy the best side when its gap >= this
        self.ensemble = ensemble  # gap_rule uses the recalibrated forecast blended with the market price
        self.max_cost = max_cost  # gap_rule never buys a side quoted above this
        # Add-on mid-drop rule (lab E17): between depths ens_min_depth and ens_max_depth, where the
        # main strategy doesn't trade, buy ens_size shares when the recalibrated forecast beats the
        # quote by ens_gap. It has its own per-round budget, kept apart from the main one.
        self.ens_gap, self.ens_size = ens_gap, ens_size
        self.ens_min_depth, self.ens_max_depth, self.ens_max_spend = ens_min_depth, ens_max_depth, ens_max_spend
        # Exploration (data for learning size offline): at each batch where the recalibrated forecast beats
        # the quote by explore_min_gap, buy k shares with k = 0 (prob 1 - explore_prob) or uniform on
        # 1..explore_max, and log the chosen k with its probability (for off-policy evaluation).
        self.explore, self.explore_prob, self.explore_max = explore, explore_prob, explore_max
        self.explore_min_gap, self.explore_min_depth, self.explore_spend = explore_min_gap, explore_min_depth, explore_spend
        self.rng = random.Random(seed)
        self.size_table = size_table  # explore mode with SIZE_TABLE instead of random sizes
        # Learning mode: the table can come from a file (re-learned offline without code changes), and with
        # probability explore_eps a decision takes a random 0..explore_kmax instead of the table's count. With
        # explore_wide, that also happens outside the table's support (gap under explore_min_gap, quotes outside
        # min/max cost, frames 0-6), so every limit keeps being re-tested. Each decision logs its probability.
        self.ptable = (SIZE_DEPTHS, SIZE_GAPS, SIZE_TABLE)
        self.ptable_price = self.ptable  # used for decisions on price events (see --react-price)
        self.policy_file, self.policy_mtime = policy_file, None
        self.pflow = FLOW_TABLE
        self._load_policy()
        self.explore_eps, self.explore_wide = explore_eps, explore_wide
        self.forecast_kind = forecast
        # React to every batch's price, not just to new ball positions: positions arrive only every 0.6 s
        # early in the drop, while the crowd swings the price batch to batch in between.
        self.react_price, self.last_state, self._src = react_price, None, "game"
        self.prev_belief = self.prev_price = None
        self.mom = (None, None)
        # Targeted exploration: at gaps of explore_boost_gap or more every decision takes a random count in
        # explore_boost_kmin..explore_kmax (the counts above the table's cap are where the value still rose),
        # and quotes under min_cost are explored with probability explore_cheap_eps instead of explore_eps.
        self.explore_boost_gap, self.explore_boost_kmin, self.explore_cheap_eps = (
            explore_boost_gap, explore_boost_kmin, explore_cheap_eps)
        self.explore_kmax = explore_kmax if explore_kmax is not None else explore_max
        # Flow taking: on every batch's price event, buy one share of the side the forecast beats by flow_gap
        # (the stacked forecast above flow_split depth, where it was the sharper one in replays; the tracker's
        # own belief below it). Small edges, many batches: a replay with one-batch-late fills gave about +0.6 a
        # round at gap 0.04. flow_prob: the chance a round trades flow at all, so the lab can compare whole
        # rounds with and without it. Its spend comes from its own budget, flow_spend_fraction of the points.
        # flow_gap may be a list: each flow round then draws one of its gaps, to map edge against volume.
        if flow_gap is not None and not isinstance(flow_gap, (list, tuple)):
            flow_gap = [flow_gap]
        self.flow_gap, self.flow_prob, self.flow_split = flow_gap, flow_prob, flow_split
        self.flow_spend_fraction = flow_spend_fraction
        # Shares per flow decision: LMSR sizing shrunk by flow_shrink, i.e. buy until the price would reach the
        # forecast pulled flow_shrink of the way, at least 1 and at most flow_max (a list: one cap per round).
        # Replay, gap 0.04: cap 1 +0.43 a round, shrink 0.5 cap 5 +0.95, cap 10 +1.09.
        self.flow_max = list(flow_max) if isinstance(flow_max, (list, tuple)) else [flow_max]
        self.flow_shrink = flow_shrink
        # Learning mode for flow (--flow-table): the share count comes from the policy file's "flow" table (gap
        # columns FLOW_GAPS), and with probability flow_eps from uniform 0..flow_kmax. Every flow decision from
        # the first gap column up is logged as an "explore" decision with src "flow" (k = 0 included), so the
        # doubly robust loop re-learns the flow table like the others.
        self.flow_table, self.flow_eps, self.flow_kmax = flow_table, flow_eps, flow_kmax
        # Flow sends at most flow_rate shares a second (counting everything sent or queued), leaving the rest of
        # the per-player limit to the table's buys: live, 22k shares a day were dropped at the limit, a quarter of
        # them table buys worth +0.07 each, crowded out by flow shares worth nothing (gap < 0.06).
        self.flow_rate = flow_rate
        self.pid = trader_id(self.data)
        self.raw = RawWriter(self.data / "raw")
        live = self.data / "live"
        live.mkdir(parents=True, exist_ok=True)
        self.decisions = open(live / "decisions.jsonl", "a", buffering=1)
        self.buys_log = open(live / "buys.jsonl", "a", buffering=1)
        self.orders: queue.Queue = queue.Queue()
        self.sent: collections.deque = collections.deque()  # send times, for the rate limit
        self.rate_lock = threading.Lock()
        self.me: dict = {}
        self.rounds_done = 0
        self.stop = threading.Event()
        # Compile the physics kernels now: the first call takes seconds, and must not happen
        # mid-round on the first decision.
        warm = np.array([[200.0, 0.0, 0.0, 0.0]])
        fast.advance(warm.copy(), 1)
        fast.p_left(warm)
        fast.track(np.array([[200.0, 0.0, 0.0, 0.0]] * 4), np.zeros(4), [[200.0, 0.1]])
        fast.p_left_weighted(warm, np.ones(1), np.zeros(1, dtype=np.int64))
        self.belief_all_prob = belief_all_prob
        # Learned side-and-size policy (demon.rl): at each batch it picks hold or buy 1-8 shares of either side.
        # With probability rl_eps the action is uniform instead (exploration); each decision logs its features,
        # action and probability, which scripts/rl_train.py learns from. The file is reloaded when it changes.
        self.rl_file, self.rl_mtime, self.rl_pol = rl_policy, None, None
        self.rl_eps, self.rl_temp, self.rl_span = rl_eps, rl_temp, rl_span
        # A/B by the hour: the policy trades in odd UTC hours, the other strategies (table, flow) in even ones.
        self.rl_alt = rl_alt_hours
        # Probe chains (table/explore buys): send one share, read what it really cost from the reply, and send
        # the next only while the forecast still beats the next share's cost by probe_margin, up to probe_max
        # shares a decision. Fills now cost what the fastest bots left the price at, not the broadcast's quote.
        self.probe_margin, self.probe_max = probe_margin, probe_max
        # Fade: when the probe shows the fast bots pushed its side past our forecast, so that the other side
        # now beats the forecast by probe_fade, switch the chain to the other side (18 Dec fills: +0.03/share
        # at 0.10, +0.05 at 0.15).
        self.probe_fade = probe_fade
        self.chain_gen, self.round_no = 0, 0
        self.spent_at: dict = {}  # shares held this round -> the round's "spent" after that share, from buy replies
        self.switch_interval = switch_interval
        self._load_rl()
        self.tracker = Tracker()
        self._reset_round()

    def _load_policy(self):
        """(Re)load the size table when its file changed, so a retrain takes effect at the next round."""
        if not self.policy_file:
            return
        try:
            mtime = Path(self.policy_file).stat().st_mtime
            if mtime == self.policy_mtime:
                return
            pf = json.loads(Path(self.policy_file).read_text())
            tab = pf["table"]  # one table, or {"game": table, "price": table} sized separately by decision source
            game, price = (tab["game"], tab.get("price", tab["game"])) if isinstance(tab, dict) else (tab, tab)
            self.ptable = (tuple(pf["depths"]), tuple(pf["gaps"]), tuple(tuple(r) for r in game))
            self.ptable_price = (tuple(pf["depths"]), tuple(pf["gaps"]), tuple(tuple(r) for r in price))
            if isinstance(tab, dict) and "flow" in tab:
                self.pflow = tuple(tuple(r) for r in tab["flow"])
            self.policy_mtime = mtime
            log.info("policy table loaded from %s: %s", self.policy_file, pf["table"])
        except (OSError, ValueError, KeyError) as e:
            if self.policy_mtime is None and not hasattr(self, "me"):
                raise
            log.warning("policy table not reloaded: %s", e)

    def _load_rl(self):
        if not self.rl_file:
            return
        try:
            mtime = Path(self.rl_file).stat().st_mtime
            if mtime == self.rl_mtime:
                return
            self.rl_pol = rl.load_policy(self.rl_file)
            self.rl_mtime = mtime
            log.info("rl policy loaded from %s", self.rl_file)
        except (OSError, ValueError, KeyError) as e:
            if self.rl_pol is None:
                raise
            log.warning("rl policy not reloaded: %s", e)

    def _reset_round(self):
        self.round_no = getattr(self, "round_no", 0) + 1
        self.chain_gen = getattr(self, "chain_gen", 0) + 1
        self.spent_at = {0: 0.0}
        self._load_policy()
        self._load_rl()
        self.rl_prices: list = []  # (frame, price_left) this drop, from game and price events
        self.rl_prev_b, self.rl_next = None, 0
        self.last_state = None
        self.prev_belief = self.prev_price = None
        self.mom = (None, None)
        self.began = None
        self.positions: dict[int, tuple] = {}
        self.tracked_to = -1
        self.history: list[float] = []
        self.spent = 0.0  # at quoted costs
        self.round_start_points = self.me.get("points") if hasattr(self, "me") else None
        self.round_buys = 0
        self.last_batch = None  # (frame, net) of the latest batch clear seen this round
        self.fade_spent = 0.0
        self.early_done = False
        self.ens_spent = 0.0
        self.explore_spent, self.explore_next, self.explore_held = 0.0, 0, {"left": 0, "right": 0}
        self.betting_open = False
        self.flow_on = self.flow_gap is not None and self.rng.random() < self.flow_prob
        self.flow_spent, self.flow_n = 0.0, 0
        self.flow_g = self.rng.choice(self.flow_gap) if self.flow_on else None
        self.flow_k = self.rng.choice(self.flow_max) if self.flow_on else None
        self.belief_all = self.rng.random() < self.belief_all_prob
        self.rl_active = self.rl_pol is not None and (not self.rl_alt or time.gmtime().tm_hour % 2 == 1)
        if self.rl_alt and self.rl_active:
            self.flow_on = False
        self.tracker.all_particles = self.belief_all
        self.recent: list = []  # (time, side, shares) the main strategy just sent, not crowd
        self.agent.reset(np.random.default_rng())
        self.agent.name = "hero"

    # ------------------------------------------------------------------ account

    def claim_name(self, client: httpx.Client):
        if not self.name or self.me.get("name") == self.name:
            return
        if self.me.get("name"):
            log.info("already named %s; not renaming", self.me["name"])
            return
        r = client.post("/name", json={"player": self.pid, "name": self.name})
        body = r.json()
        if r.status_code != 200:
            raise SystemExit(f"could not claim name {self.name!r}: {body.get('error', body)}")
        self.me = body
        log.info("claimed username %s", self.name)

    # ------------------------------------------------------------------ order sender

    def _sender(self):
        """One of several order senders, each with its own warm connection.

        The server answers a buy only when its 0.1 s batch clears, so a single connection sending
        k shares one after another puts share 2 in the next batch, alone, paying its own price
        move. With a sender per share they all go out at once and join the same batch.
        """
        with httpx.Client(base_url=self.url, headers={"User-Agent": USER_AGENT}, timeout=5.0) as client:
            # A cold connection (DNS + TLS) cost ~0.7 s on the first live buy: open it now, and
            # touch it when idle so it's still open when the next buy is urgent.
            last_used = 0.0
            while not self.stop.is_set():
                if time.monotonic() - last_used > 15:
                    try:
                        client.get("/board")
                    except httpx.HTTPError:
                        pass
                    last_used = time.monotonic()
                try:
                    side, frame, quoted, kind, *rest = self.orders.get(timeout=0.5)
                except queue.Empty:
                    continue
                chain = rest[0] if rest else None
                last_used = time.monotonic()
                with self.rate_lock:  # all senders together stay under the per-player limit
                    now = time.monotonic()
                    while self.sent and now - self.sent[0] >= 1.0:
                        self.sent.popleft()
                    # Over the limit, skip the share rather than wait: a late share clears in a
                    # later batch on its own and pays its whole price move.
                    skip = len(self.sent) >= self.max_rate
                    if not skip:
                        self.sent.append(now)
                if skip:
                    self.buys_log.write(json.dumps({"t": time.time(), "kind": kind, "side": side, "frame": frame, "quoted": quoted,
                                                    "ok": False, "error": "skipped: rate limit"}) + "\n")
                    continue
                t0 = time.monotonic()
                try:
                    r = client.post("/buy", json={"player": self.pid, "side": side, "frame": frame})
                    body = r.json()
                except (httpx.HTTPError, ValueError) as exc:
                    r, body = None, {"error": repr(exc)}
                rtt = (time.monotonic() - t0) * 1000
                ok = r is not None and r.status_code == 200
                paid = None
                if ok:
                    self.me = body
                    paid = self._paid(body)
                self.buys_log.write(json.dumps({"t": time.time(), "kind": kind, "side": side, "frame": frame, "quoted": quoted,
                                                "ok": ok, "rtt_ms": round(rtt, 1),
                                                "price": body.get("price") if ok else None, "paid": paid,
                                                "error": None if ok else body.get("error"),
                                                "points": self.me.get("points"),
                                                **({"chain": chain["n"]} if chain else {})}) + "\n")
                if ok and chain is not None:
                    self._chain_next(chain, paid, quoted)

    def _paid(self, body):
        """What this buy cost: the reply's round total spent, less the total after the share before it (the
        replies of buys sent together can come back in any order, so key them by the shares held)."""
        try:
            n = int(sum((body.get("shares") or {}).values()))
            spent = float(body["spent"])
        except (KeyError, TypeError, ValueError):
            return None
        self.spent_at[n] = spent
        before = self.spent_at.get(n - 1)
        return round(spent - before, 2) if before is not None else None

    def _chain_next(self, ch, paid, quoted):
        if ch["round"] != self.round_no:
            return
        if paid is not None:
            self.explore_spent += paid - quoted  # the decision counted the quote
        if paid is None or ch["gen"] != self.chain_gen or ch["n"] >= self.probe_max or not self.betting_open:
            return
        cost = next_cost(paid)
        kind = "chain"
        if ch["pb"] - cost < self.probe_margin:
            if self.probe_fade is None or ch.get("faded") or (1 - ch["pb"]) - other_cost(paid) < self.probe_fade:
                return
            other = "right" if ch["side"] == "left" else "left"
            cost, kind = other_cost(paid), "fade"
            ch = dict(ch, side=other, pb=1 - ch["pb"], faded=True)
        if self.me.get("points", 0.0) - cost < self.min_points or self.explore_spent + cost > ch["budget"]:
            return
        self.explore_spent += cost
        self.explore_held[ch["side"]] += 1
        self.round_buys += 1
        self.spent += cost
        self.orders.put((ch["side"], ch["frame"], round(cost, 2), kind, dict(ch, n=ch["n"] + 1)))

    # ------------------------------------------------------------------ stream handling

    def on_game(self, g: dict, t: float):
        if not g.get("dropping"):
            if self.began is not None:
                self._finish(g.get("last_bucket"))
            return
        began = t - g["frame"] / FPS
        if self.began is not None and abs(began - self.began) > 5:
            self._finish(None)
        if self.began is None:
            self.began = began
        for i, p in enumerate(g.get("positions") or []):
            self.positions[g["first_position"] + i] = tuple(p)
        # Track every contiguous new frame we now have.
        if self.tracked_to < 0 and 0 in self.positions:
            self.tracker.start(self.positions[0])
            self.tracked_to = 0
        if self.tracked_to < 0:
            return  # joined mid-drop: sit this round out
        new = []
        while self.tracked_to + 1 in self.positions:
            self.tracked_to += 1
            new.append(self.positions[self.tracked_to])
        self.tracker.observe_many(new)
        self.betting_open = bool(g.get("betting_open"))
        if not self.betting_open:
            return
        t0 = time.perf_counter()
        belief = self.tracker.belief()
        self.mom = (self.prev_belief, self.prev_price)  # the previous event's, for the stacked forecast
        self.prev_belief, self.prev_price = belief, g["prices"]["left"]
        f = self.tracked_to
        x, y = self.positions[f]
        tx, ty = self.positions.get(g["frame"], (x, y))
        p, c = g["prices"], g["costs"]
        view = View(frame=g["frame"], frontier=f, x=x, y=y, true_x=tx, true_y=ty, belief=belief,
                    price_left=p["left"], cost_left=c["left"], cost_right=c["right"], net=0, buyers=0,
                    price_history=self.history)
        if self.early_frames is not None and not self.early_done and g["frame"] <= self.early_frames:
            self.early_done = True
            self._early_bet(belief, p, c, g["frame"], t)
        sides = self.agent.act(view)
        if self.rl_active:
            self._rl(belief, p, c, y, g["frame"], g.get("online", 50), t)
            sides = []
        elif self.explore:
            self.last_state = (belief, x, y, f)
            self._explore(belief, p, c, x, y, f, g["frame"], t)
            sides = []
        if self.gap_rule is not None:
            pb = ensemble_forecast(belief, p["left"], y / self.tracker.engine.board.last_row_y) if self.ensemble else belief
            gl0, gr0 = pb - c["left"], 1 - pb - c["right"]
            s0, g0 = ("left", gl0) if gl0 > gr0 else ("right", gr0)
            sides = [s0] if g0 >= self.gap_rule and self.agent.min_cost <= c[s0] <= self.max_cost else []
        last_row = self.tracker.engine.board.last_row_y
        gl, gr = belief - c["left"], 1 - belief - c["right"]
        best_side, best_gap = ("left", gl) if gl > gr else ("right", gr)
        big_depth = self.min_depth if self.big_min_depth is None else self.big_min_depth
        if self.fade_only:
            sides = []
        elif (self.big_override and self.big_gap is not None and best_gap >= self.big_gap
              and y >= big_depth * last_row and c[best_side] > 0.01
              and (self.big_max_depth is None or y < self.big_max_depth * last_row)):
            sides = [best_side]
        elif y < self.min_depth * last_row or (self.big_max_depth is not None and y >= self.big_max_depth * last_row):
            sides = []
        n = self.size
        if sides and (self.big_size or self.mid_size):
            gap = (belief - c["left"]) if sides[0] == "left" else (1 - belief - c["right"])
            if self.big_size and self.big_gap is not None and gap >= self.big_gap:
                n = self.big_size
            elif self.mid_size and self.mid_gap is not None and gap >= self.mid_gap:
                n = self.mid_size
        wanted_any = bool(sides)  # the main strategy wanted to buy (even if --size 0 places nothing)
        sides = [s for s in sides for _ in range(n)]
        self.history.append(p["left"])
        points = self.me.get("points", 0.0)
        # Fills can cost more than the quote, so count spending by what the account actually lost
        # this round (the buy responses keep self.me current), or the quotes if that's higher.
        start = self.round_start_points if self.round_start_points is not None else points
        spent = max(self.spent, start - points - self.ens_spent)
        # Bet sizing: the policy mostly buys underdogs at ~0.35 with a modest edge, where Kelly
        # stakes ~17% of the bankroll a round. A fixed 3 points on a 10-20 point balance was about
        # twice that, which shrinks the bankroll even with a real edge.
        cap = self.max_spend if not self.spend_fraction else min(self.max_spend, self.spend_fraction * start)
        placed = []
        for side in sides:
            cost = c[side]
            if points - cost < self.min_points or spent + cost > cap:
                break
            spent += cost
            points -= cost
            self.spent += cost
            placed.append(side)
            if not self.dry:
                self.orders.put((side, g["frame"], cost, "main"))
        if not wanted_any and not placed and self.ens_gap is not None:
            self._ens_buy(belief, p, c, y / last_row, g["frame"], points, t)
        self.round_buys += len(placed)
        if placed and not self.dry:
            self.recent.append((time.time(), placed[0], len(placed)))
        self.decisions.write(json.dumps({
            "t": t, "frame": g["frame"], "frontier": f, "belief": round(belief, 4), "price_left": p["left"],
            "cost_left": c["left"], "cost_right": c["right"], "wanted": sides, "placed": placed,
            "think_ms": round((time.perf_counter() - t0) * 1000, 1), "dry": self.dry}) + "\n")

    def _forecast(self, belief, price_left, depth):
        if self.forecast_kind == "stack":
            return stack_forecast(belief, price_left, depth, *self.mom)
        return ensemble_forecast(belief, price_left, depth)

    def explore_budget(self, points):
        """Per-round spend limit for table/explore buys: --explore-spend points, or with --explore-spend 0,
        --spend-fraction of the points held at the start of the round."""
        if self.explore_spend and self.explore_spend > 0:
            return self.explore_spend
        start = self.round_start_points if self.round_start_points is not None else points
        return (self.spend_fraction or 0.08) * start

    def _explore(self, belief, p, c, x, y, frontier, frame, t):
        if frame < self.explore_next:
            return
        self.explore_next = frame + 6  # one decision per batch
        depth = y / self.tracker.engine.board.last_row_y
        pb = self._forecast(belief, p["left"], depth)
        gl, gr = pb - c["left"], 1 - pb - c["right"]
        side, gap = ("left", gl) if gl > gr else ("right", gr)
        cost = c[side]
        # frames 0-6: the opening crowd (the opening bet stopped paying)
        support = (frame > 6 and depth >= self.explore_min_depth and gap >= self.explore_min_gap
                   and self.agent.min_cost <= cost <= self.max_cost)
        if not support and not (self.size_table and self.explore_wide and self.explore_eps > 0
                                and gap >= 0 and 0.03 <= cost <= 0.97):
            return
        k_pol = None
        if self.size_table:
            tab = self.ptable_price if self._src == "price" else self.ptable
            k_pol = min(table_size(depth, gap, *tab), self.explore_max) if support else 0
            k = k_pol
            if support and self.explore_boost_gap is not None and gap >= self.explore_boost_gap:
                lo = min(self.explore_boost_kmin, self.explore_kmax)
                k = self.rng.randint(lo, self.explore_kmax)
                prob = 1 / (self.explore_kmax - lo + 1)
            else:
                eps = self.explore_eps
                if not support and self.explore_cheap_eps is not None and cost < self.agent.min_cost:
                    eps = self.explore_cheap_eps
                if eps > 0 and self.rng.random() < eps:
                    k = self.rng.randint(0, self.explore_kmax)
                prob = (1 - eps) * (k == k_pol) + eps / (self.explore_kmax + 1)
        else:
            k = self.rng.randint(1, self.explore_max) if self.rng.random() < self.explore_prob else 0
            prob = self.explore_prob / self.explore_max if k else 1 - self.explore_prob
        points, n = self.me.get("points", 0.0), 0
        budget = self.explore_budget(points)
        chain = None
        if self.probe_margin is not None:
            self.chain_gen += 1  # a fresher decision supersedes any chain still running
            if k > 0:
                chain = {"gen": self.chain_gen, "round": self.round_no, "side": side, "frame": frame, "n": 1,
                         "pb": pb if side == "left" else 1 - pb, "budget": budget}
        for _ in range(1 if chain else k):
            if points - cost < self.min_points or self.explore_spent + cost > budget:
                break
            points -= cost
            self.explore_spent += cost
            n += 1
            if not self.dry:
                self.orders.put((side, frame, cost, "explore", chain) if chain else (side, frame, cost, "explore"))
        self.decisions.write(json.dumps({"t": t, "kind": "explore", "frame": frame, "frontier": frontier,
                                         "x": round(x, 2), "y": round(y, 2), "depth": round(depth, 4),
                                         "belief": round(belief, 4), "forecast": round(pb, 4), "price_left": p["left"],
                                         "cost_left": c["left"], "cost_right": c["right"], "side": side,
                                         "gap": round(gap, 4), "k": k, "prob": prob, "placed": n, "policy_k": k_pol, "support": support,
                                         "held": dict(self.explore_held), "spent": round(self.explore_spent, 3),
                                         "budget": round(budget, 2), "src": self._src}) + "\n")
        self.explore_held[side] += n
        self.round_buys += n
        self.spent += n * cost

    def _rl(self, belief, p, c, y, frame, online, t):
        prev_b, self.rl_prev_b = self.rl_prev_b, belief
        self.rl_prices.append((frame, p["left"]))
        if frame < self.rl_next:
            return
        self.rl_next = frame + 6  # one decision per batch
        cl, cr = c["left"], c["right"]
        if frame <= 6 or not (0.02 <= cl <= 0.98 and 0.02 <= cr <= 0.98):
            return
        depth = y / self.tracker.engine.board.last_row_y

        def price_before(f):
            for fr, pl in reversed(self.rl_prices):
                if fr <= f:
                    return pl
            return p["left"]

        x = rl.features(belief, p["left"], cl, cr, depth, frame, online, price_before(frame - 6),
                        price_before(frame - 30), prev_b)
        pi = self.rl_pol.probs(x, max(self.rl_temp, 1e-6), spent=self.explore_spent)[0]
        g = int(pi.argmax())
        base = pi if self.rl_temp > 0 else np.eye(rl.N_ACT)[g]
        # Exploration only varies the size: the outcome of either side is known after the round whatever we
        # did, so the side needs none; fills of other sizes are what the learner can't see otherwise. With
        # probability rl_eps: the greedy side (the physics-favoured one when the policy holds) and a count
        # within rl_span of the greedy one (uniform 0..KMAX cost 0.06 a share live, on a 10-point account).
        es, kg = rl.ACTIONS[g][0] or ("left" if x[2] >= x[3] else "right"), rl.ACTIONS[g][1]
        ks = range(max(0, kg - self.rl_span), min(rl.KMAX, kg + self.rl_span) + 1)
        local = np.zeros(rl.N_ACT)
        local[[rl.action(es, k) for k in ks]] = 1 / len(ks)
        mix = (1 - self.rl_eps) * base + self.rl_eps * local
        u, a = self.rng.random(), 0
        while a < rl.N_ACT - 1 and u >= mix[a]:
            u -= mix[a]
            a += 1
        side, k = rl.ACTIONS[a]
        n, points = 0, self.me.get("points", 0.0)
        if side is not None:
            cost, budget = c[side], self.explore_budget(points)
            for _ in range(k):
                if points - cost < self.min_points or self.explore_spent + cost > budget:
                    break
                points -= cost
                self.explore_spent += cost
                n += 1
                if not self.dry:
                    self.orders.put((side, frame, cost, "rl"))
        self.decisions.write(json.dumps({"t": t, "kind": "rl", "frame": frame, "depth": round(depth, 4),
                                         "belief": round(belief, 4), "price_left": p["left"], "cost_left": cl,
                                         "cost_right": cr, "online": online, "x": [round(float(v), 5) for v in x],
                                         "a": a, "prob": round(float(mix[a]), 5), "greedy": g,
                                         "side": side, "k": k, "placed": n, "spent": round(self.explore_spent, 3)}) + "\n")

    def _ens_buy(self, belief, p, c, depth, frame, points, t):
        if not (self.ens_min_depth <= depth < self.ens_max_depth):
            return
        pb = self._forecast(belief, p["left"], depth)
        gl, gr = pb - c["left"], 1 - pb - c["right"]
        side, gap = ("left", gl) if gl > gr else ("right", gr)
        cost = c[side]
        if gap < self.ens_gap or not (self.agent.min_cost <= cost <= self.max_cost):
            return
        n = 0
        for _ in range(self.ens_size):
            if points - cost < self.min_points or self.ens_spent + cost > self.ens_max_spend:
                break
            points -= cost
            self.ens_spent += cost
            n += 1
            if not self.dry:
                self.orders.put((side, frame, cost, "ens"))
        if n:
            self.decisions.write(json.dumps({"t": t, "kind": "ens", "frame": frame, "belief": round(belief, 4),
                                             "forecast": round(pb, 4), "price_left": p["left"], "side": side,
                                             "gap": round(gap, 4), "bought": n}) + "\n")

    def _early_bet(self, belief, p, c, frame, t):
        side, q = ("left", belief) if belief >= 0.5 else ("right", 1 - belief)
        n = 0
        if q >= self.early_min:
            target = 0.5 + self.early_shrink * (q - 0.5) - self.early_margin
            price = min(0.99, max(0.01, p["left"] if side == "left" else 1 - p["left"]))
            if target > price:
                n = int(min(self.early_max, B_LMSR * (np.log(target / (1 - target)) - np.log(price / (1 - price)))))
        points = self.me.get("points", 0.0)
        placed = []
        for _ in range(n):
            if points - c[side] < self.min_points:
                break
            points -= c[side]
            self.spent += c[side]
            placed.append(side)
            if not self.dry:
                self.orders.put((side, frame, c[side], "early"))
        self.round_buys += len(placed)
        self.decisions.write(json.dumps({"t": t, "kind": "early", "frame": frame, "belief": round(belief, 4),
                                         "price_left": p["left"], "cost_left": c["left"], "cost_right": c["right"],
                                         "wanted": [side] * n, "placed": placed, "dry": self.dry}) + "\n")

    def _flow_room(self):
        """Shares flow may still send this second under --flow-rate."""
        if self.flow_rate is None:
            return 10 ** 6
        now = time.monotonic()
        with self.rate_lock:
            recent = sum(1 for s in self.sent if now - s < 1.0)
        return max(0, self.flow_rate - recent - self.orders.qsize())

    def _flow(self, pl, cl, cr, frame, t):
        if frame <= 6:
            return
        b, x, y, f = self.last_state
        depth = y / self.tracker.engine.board.last_row_y
        pb = stack_forecast(b, pl, depth, *self.mom) if depth < self.flow_split else b
        gl, gr = pb - cl, 1 - pb - cr
        side, gap, cost = ("left", gl, cl) if gl > gr else ("right", gr, cr)
        if self.flow_table:
            return self._flow_learn(b, pb, pl, cl, cr, side, gap, cost, depth, frame, t)
        if gap < self.flow_g or not 0.03 < cost < 0.97:
            return
        q = pb if side == "left" else 1 - pb
        want = 1
        if self.flow_k > 1:
            want = int(B_LMSR * self.flow_shrink * (_logit(min(q, 0.995)) - _logit(min(max(cost, 0.01), 0.99))))
            want = max(1, min(self.flow_k, want))
        points = self.me.get("points", 0.0)
        start = self.round_start_points if self.round_start_points is not None else points
        n = 0
        for _ in range(min(want, self._flow_room())):
            if points - cost < self.min_points or self.flow_spent + cost > self.flow_spend_fraction * start:
                break
            points -= cost
            self.flow_spent += cost
            n += 1
            if not self.dry:
                self.orders.put((side, frame, cost, "flow"))
        if not n:
            return
        self.flow_n += n
        self.decisions.write(json.dumps({"t": t, "kind": "flow", "frame": frame, "depth": round(depth, 4),
                                         "belief": round(b, 4), "forecast": round(pb, 4), "price_left": pl,
                                         "cost_left": cl, "cost_right": cr, "side": side, "gap": round(gap, 4), "n": n}) + "\n")

    def _flow_learn(self, b, pb, pl, cl, cr, side, gap, cost, depth, frame, t):
        if gap < FLOW_GAPS[0] or not 0.03 < cost < 0.97:
            return
        k_pol = table_size(depth, gap, self.ptable[0], FLOW_GAPS, self.pflow)
        k = k_pol
        if self.flow_eps > 0 and self.rng.random() < self.flow_eps:
            k = self.rng.randint(0, self.flow_kmax)
        prob = (1 - self.flow_eps) * (k == k_pol) + self.flow_eps / (self.flow_kmax + 1)
        points = self.me.get("points", 0.0)
        start = self.round_start_points if self.round_start_points is not None else points
        budget = self.flow_spend_fraction * start
        n = 0
        for _ in range(min(k, self._flow_room())):
            if points - cost < self.min_points or self.flow_spent + cost > budget:
                break
            points -= cost
            self.flow_spent += cost
            n += 1
            if not self.dry:
                self.orders.put((side, frame, cost, "flow"))
        self.flow_n += n
        self.decisions.write(json.dumps({"t": t, "kind": "explore", "src": "flow", "frame": frame, "depth": round(depth, 4),
                                         "belief": round(b, 4), "forecast": round(pb, 4), "price_left": pl,
                                         "cost_left": cl, "cost_right": cr, "side": side, "gap": round(gap, 4),
                                         "k": k, "prob": prob, "placed": n, "policy_k": k_pol, "support": True,
                                         "spent": round(self.flow_spent, 3), "budget": round(budget, 2)}) + "\n")

    def on_price(self, data: list, t: float):
        """A batch just cleared: [frame, price_left, cost_left, cost_right]. Fade it if the crowd overshot."""
        frame, pl, cl, cr = data
        if self.rl_active and self.betting_open:
            self.rl_prices.append((frame, pl))
        if self.react_price and self.explore and self.betting_open and self.last_state is not None:
            b, x, y, f = self.last_state
            self._src = "price"
            try:
                self._explore(b, {"left": pl, "right": round(1 - pl, 4)}, {"left": cl, "right": cr}, x, y, f, frame, t)
            finally:
                self._src = "game"
        if self.flow_on and self.betting_open and self.last_state is not None:
            self._flow(pl, cl, cr, frame, t)
        prev = self.last_batch
        net = mk.infer_net(pl, cl, cr, previous=prev[1] if prev else None)
        self.last_batch = (frame, net) if net is not None else None
        if not self.fade_size or prev is None or net is None or prev[1] is None or not self.betting_open:
            return
        if not 0 < frame - prev[0] <= 12:  # need the batch just before, to know what this one bought
            return
        move = net - prev[1]
        up = "left" if move > 0 else "right"
        self.recent = [r for r in self.recent if t - r[0] < 0.3]
        crowd = abs(move) - sum(n for _, s, n in self.recent if s == up)  # our own shares aren't crowd
        if crowd < self.fade_min:
            return
        if (pl if up == "left" else 1 - pl) < self.fade_min_price:
            return
        side = "right" if up == "left" else "left"
        cost = cr if side == "right" else cl
        points = self.me.get("points", 0.0)
        cap = self.fade_max_spend if self.fade_spend_fraction is None else self.fade_spend_fraction * points
        placed = []
        for _ in range(self.fade_size):
            if points - cost < self.min_points or self.fade_spent + cost > cap:
                break
            self.fade_spent += cost
            points -= cost
            placed.append(side)
            if not self.dry:
                self.orders.put((side, frame, cost, "fade"))
        self.round_buys += len(placed)
        self.decisions.write(json.dumps({"t": t, "kind": "fade", "frame": frame, "crowd": crowd, "price_left": pl,
                                         "cost_left": cl, "cost_right": cr, "placed": placed, "dry": self.dry}) + "\n")

    def _maybe_reset(self, client: httpx.Client):
        shares = self.me.get("shares") or {}
        if (not self.auto_reset or self.dry or self.me.get("points", 99) >= self.min_points + 1  # can't trade below this
                or any(shares.values()) or time.monotonic() - self.last_reset_try < 60):
            return
        self.last_reset_try = time.monotonic()
        r = client.post("/reset", json={"player": self.pid})
        body = r.json()
        log.info("broke at %.2f points: reset %s", self.me.get("points", 0), "ok" if r.status_code == 200 else body)
        if r.status_code == 200:
            self.me = body
            self.round_start_points = body.get("points")

    def _finish(self, bucket):
        if self.began is not None:
            self.rounds_done += 1
            log.info("round %d landed %s: bought %d (%.2f spent); points %.2f%s",
                     self.rounds_done, bucket, self.round_buys, self.spent, self.me.get("points", float("nan")),
                     (f"; flow {int(self.flow_on)} {self.flow_n} {self.flow_g} {self.flow_k}" if self.flow_gap is not None else "")
                     + (f"; belief {'all' if self.belief_all else 'k128'}" if self.belief_all_prob else "")
                     + (f"; mode {'rl' if self.rl_active else 'base'}" if self.rl_alt else ""))
        self._reset_round()
        if self.max_rounds and self.rounds_done >= self.max_rounds:
            self.stop.set()

    def run(self):
        if self.switch_interval:
            # Let a sender thread take the GIL within this long of an order being queued (Python's default
            # is 5 ms, while the main thread runs the tracker).
            sys.setswitchinterval(self.switch_interval)
        # One sender per share a decision can place, so they all go out at once (see _sender).
        senders = [threading.Thread(target=self._sender, daemon=True)
                   for _ in range(max(1, self.size, self.fade_size, self.big_size or 0, self.mid_size or 0,
                                       self.early_max if self.early_frames is not None else 0,
                                       self.ens_size if self.ens_gap is not None else 0,
                                       max(self.explore_max, self.explore_kmax) if self.explore else 0))]
        for sender in senders:
            sender.start()
        headers = {"User-Agent": USER_AGENT, "Accept": "text/event-stream"}
        try:
            with httpx.Client(base_url=self.url, headers=headers, timeout=httpx.Timeout(10.0, read=30.0)) as client:
                while not self.stop.is_set():
                    try:
                        board = client.get("/board").json()
                        self.raw.write({"t": time.time(), "mono": time.monotonic_ns(), "event": "_session",
                                        "data": {"player": "trader", "base_url": self.url, "board": board}})
                        with client.stream("GET", "/events", params={"player": self.pid}) as resp:
                            if resp.status_code != 200:
                                time.sleep(random.uniform(*FULL_RETRY_SECONDS))
                                continue
                            for event, data in iter_sse(resp.iter_lines()):
                                t = time.time()
                                mono = time.monotonic_ns()
                                payload = json.loads(data)
                                if event == "game":  # decide (and send) before touching the disk
                                    self.on_game(payload, t)
                                elif event == "price" and self.began is not None:
                                    self.on_price(payload, t)
                                self.raw.write({"t": t, "mono": mono, "event": event, "data": payload})
                                if event == "me":
                                    self.me = payload
                                    self._maybe_reset(client)
                                    if self.round_buys == 0:  # e.g. last round's payout landing late
                                        self.round_start_points = payload.get("points")
                                    if self.name and self.me.get("name") != self.name and not self.me.get("name"):
                                        self.claim_name(client)
                                if self.stop.is_set():
                                    break
                    except (httpx.HTTPError, OSError) as exc:
                        log.warning("stream dropped: %s; reconnecting", exc)
                        self._reset_round()
                        time.sleep(2)
        finally:
            self.stop.set()
            for sender in senders:
                sender.join(timeout=5)
            self.raw.close()
