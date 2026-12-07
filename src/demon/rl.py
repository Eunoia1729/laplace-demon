"""A learned trading policy that picks the side and the size of every buy (--rl-policy).

At each batch of a drop the policy sees a feature vector (the physics belief, the market price and both
quotes, depth, recent price and belief moves, players online) and picks one of ACTIONS: hold, or buy
1 to 10 shares of left or right. It is a small MLP with a softmax over the actions, numpy only, so it
runs on the 1 GB VM in microseconds.

Training (scripts/rl_train.py) maximises the expected profit of the action distribution directly, a
policy gradient with every action's return filled in: once a round lands, whether left or right won is
known whatever we did, so the return of buying n shares of side s at a logged moment is
    fill * n * (won_s - cost_s - premium(n, ...))
where premium() is the fill price over the quote, regressed on our logged fills. Only that premium is a
model; the side decision is learned from the outcomes themselves.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

KMAX = 10
ACTIONS = [(None, 0)] + [(s, k) for s in ("left", "right") for k in range(1, KMAX + 1)]
N_ACT = len(ACTIONS)


def action(side, k):
    """Index of buying k shares of side (k = 0: hold)."""
    return 0 if not k else (k if side == "left" else KMAX + k)
COST_FEATURES = ["gap_side", "gap_other", "cost", "depth", "frame", "dprice_1", "dprice_5", "dbelief", "online",
                 "spread", "n", "spent", "lab"]


def cost_features(x, side, n, spent, lab):
    """Inputs of the GBDT cost models for buying n shares of side, oriented to that side. x: features()
    (one row or many); spent: points spent on rl buys earlier in this drop; lab: 1 on EunoiaLab."""
    one = np.ndim(x) == 1
    x = np.atleast_2d(np.asarray(x, float))
    sg = 1.0 if side == "left" else -1.0
    gs, go = (x[:, 2], x[:, 3]) if side == "left" else (x[:, 3], x[:, 2])
    b = 1 / (1 + np.exp(-x[:, 0]))
    cost = b - x[:, 2] if side == "left" else 1 - b - x[:, 3]
    m = len(x)
    out = np.column_stack([gs, go, cost, x[:, 4], x[:, 5], sg * x[:, 6], sg * x[:, 7], sg * x[:, 8], x[:, 9],
                           x[:, 10], np.full(m, float(n)), np.broadcast_to(np.asarray(spent, float), (m,)),
                           np.full(m, float(lab))])
    return out[0] if one else out


FEATURES = ["logit_belief", "logit_price", "gap_left", "gap_right", "depth", "frame", "dprice_1", "dprice_5",
            "dbelief", "online", "spread"]


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def features(belief, price_left, cost_left, cost_right, depth, frame, online, price_1=None, price_5=None,
             prev_belief=None):
    """The policy's inputs; arrays work too (the trainer builds them for many decisions at once).
    price_1 / price_5: the left price about 1 and 5 batches earlier in this drop; prev_belief: the belief at
    the previous decision (each defaults to the current value)."""
    b, pl = np.asarray(belief, float), np.asarray(price_left, float)
    p1 = pl if price_1 is None else np.asarray(price_1, float)
    p5 = pl if price_5 is None else np.asarray(price_5, float)
    pb = b if prev_belief is None else np.asarray(prev_belief, float)
    lb, lp = logit(b), logit(pl)
    cl, cr = np.asarray(cost_left, float), np.asarray(cost_right, float)
    return np.stack(np.broadcast_arrays(
        lb, lp, b - cl, 1 - b - cr, np.asarray(depth, float), np.asarray(frame, float) / 500,
        lp - logit(p1), lp - logit(p5), lb - logit(pb), np.asarray(online, float) / 50, cl + cr - 1), axis=-1)


def mirror(X):
    """The same moments seen with left and right swapped."""
    M = X.copy()
    for i in (0, 1, 6, 7, 8):
        M[..., i] = -X[..., i]
    M[..., 2], M[..., 3] = X[..., 3], X[..., 2]
    return M


class Policy:
    """MLP: standardised features -> tanh(64) -> tanh(64) -> action logits."""

    def __init__(self, params: dict):
        self.p = {k: np.asarray(v, float) for k, v in params.items()}

    @classmethod
    def new(cls, mean, std, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        d = len(FEATURES)
        return cls({"mean": mean, "std": std,
                    "W1": rng.normal(0, 1 / math.sqrt(d), (d, hidden)), "b1": np.zeros(hidden),
                    "W2": rng.normal(0, 1 / math.sqrt(hidden), (hidden, hidden)), "b2": np.zeros(hidden),
                    "W3": np.zeros((hidden, N_ACT)), "b3": np.zeros(N_ACT)})

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text())["params"])

    def save(self, path, **meta):
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps({"params": {k: v.tolist() for k, v in self.p.items()}, **meta}))
        tmp.replace(path)

    def forward(self, X):
        p = self.p
        Z = (X - p["mean"]) / p["std"]
        H1 = np.tanh(Z @ p["W1"] + p["b1"])
        H2 = np.tanh(H1 @ p["W2"] + p["b2"])
        return Z, H1, H2, H2 @ p["W3"] + p["b3"]

    def probs(self, X, temp=1.0, spent=0.0):
        logits = self.forward(np.atleast_2d(X))[3] / temp
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)


class Premium:
    """Fill price over the quote for n shares: linear in (n - 1, depth, quote) and piecewise linear in the side's
    physics gap (clipped at 0, kinks at 0.1 and 0.2: the crowd piles in at big gaps); and the share of placed
    buys that fill."""

    def __init__(self, beta=(-0.005, 0.007, -0.012, 0.024, 0.524, 0.0, 0.0), fill=1.0):
        beta = list(beta)
        self.beta, self.fill = np.asarray(beta + [0.0] * (7 - len(beta)), float), float(fill)

    @staticmethod
    def design(n, depth, cost, gap):
        n, depth, cost, gap = np.broadcast_arrays(*(np.asarray(v, float) for v in (n, depth, cost, gap)))
        g = np.clip(gap, 0, None)
        return np.stack([np.ones_like(n), n - 1, depth, cost, g, np.clip(g - 0.1, 0, None),
                         np.clip(g - 0.2, 0, None)], axis=-1)

    @classmethod
    def fit(cls, n, depth, cost, gap, paid_over, filled, placed, w=None):
        """n/depth/cost/gap per decision with fills; paid_over: mean fill price minus quote."""
        X = cls.design(n, depth, cost, gap)
        if len(X) < 50:
            return cls()
        sw = np.sqrt(np.ones(len(X)) if w is None else np.asarray(w, float))[:, None]
        beta = np.linalg.lstsq(X * sw, np.asarray(paid_over) * sw[:, 0], rcond=None)[0]
        return cls(beta, np.sum(filled) / max(1, np.sum(placed)))

    def to_dict(self):
        return {"beta": self.beta.tolist(), "fill": self.fill}


def returns(X, won_left, prem: Premium):
    """Return of every action at each logged moment: R[i, a]. X: features (unstandardised)."""
    depth = X[:, 4]
    b = 1 / (1 + np.exp(-X[:, 0]))
    cl, cr = b - X[:, 2], 1 - b - X[:, 3]  # the quotes, recovered from the gap features
    R = np.zeros((len(X), N_ACT))
    for a, (side, n) in enumerate(ACTIONS):
        if side is None:
            continue
        cost, won, gap = (cl, won_left, X[:, 2]) if side == "left" else (cr, 1 - won_left, X[:, 3])
        pr = Premium.design(n, depth, cost, gap) @ prem.beta
        R[:, a] = prem.fill * n * (won - cost - pr)
    return R


class GBDTPolicy:
    """The same choice made from a calibrated win probability instead of a policy network: gradient-boosted
    trees (trained by scripts/gbdt_train.py, stored as plain arrays) give P(left wins), an isotonic map
    calibrates it, and the action is the one with the highest expected profit less `margin` per share. Costs
    come from the linear premium model, or, when the file has cost trees, from two GBDT regressors fitted on
    real fills: the share of placed shares that fill and the price over the quote, both depending on the
    size, the spend so far this drop and the account (cost_features). Greedy: probs() is one-hot."""

    def __init__(self, d: dict):
        self.trees = [tuple(tr) for tr in d["trees"]]  # (feature, threshold, left, right, leaf values)
        self.iso_x, self.iso_y = np.asarray(d["iso_x"], float), np.asarray(d["iso_y"], float)
        self.prem, self.margin = Premium(**d["premium"]), float(d.get("margin", 0.0))
        self.fill_trees = [tuple(tr) for tr in d.get("fill_trees", [])]
        self.prem_trees = [tuple(tr) for tr in d.get("prem_trees", [])]
        self.lab, self.max_spend = float(d.get("lab", 1.0)), d.get("max_spend")
        self.sizes = np.array([k for _, k in ACTIONS], float)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    @staticmethod
    def _sum(trees, x):
        s = 0.0
        for feat, thr, left, right, leaf in trees:
            i = 0
            while i >= 0:
                i = left[i] if x[feat[i]] <= thr[i] else right[i]
            s += leaf[~i]
        return s

    def _raw(self, x):
        return 1 / (1 + math.exp(-self._sum(self.trees, x)))

    def p_left(self, X):
        """Calibrated P(left wins) for each row, symmetrised over the left/right mirror."""
        X = np.atleast_2d(X)
        M = mirror(X)
        raw = np.array([0.5 * (self._raw(a) + 1 - self._raw(m)) for a, m in zip(X, M)])
        return np.interp(raw, self.iso_x, self.iso_y)

    def expected(self, x, p, spent=0.0):
        """Expected profit of every action for one row with the cost trees."""
        E = np.zeros(N_ACT)
        for side in ("left", "right"):
            w = p if side == "left" else 1 - p
            for k in range(1, KMAX + 1):
                f = cost_features(x, side, k, spent, self.lab)
                if k == 1 and w - f[2] < -0.05:
                    E[action(side, 1):action(side, KMAX) + 1] = -1.0
                    break
                if self.max_spend is not None and spent + k * f[2] > self.max_spend:
                    E[action(side, k):action(side, KMAX) + 1] = -1.0
                    break
                fill = min(1.0, max(0.0, self._sum(self.fill_trees, f)))
                E[action(side, k)] = k * fill * (w - f[2] - self._sum(self.prem_trees, f))
        return E

    def probs(self, X, temp=1.0, spent=0.0):
        X = np.atleast_2d(X)
        p = self.p_left(X)
        if self.fill_trees:
            E = np.stack([self.expected(x, pi, spent) for x, pi in zip(X, p)])
        else:
            E = returns(X, p, self.prem)
        return np.eye(N_ACT)[(E - self.margin * self.sizes).argmax(axis=1)]


def load_policy(path):
    """A Policy or a GBDTPolicy, by what the file holds."""
    d = json.loads(Path(path).read_text())
    return GBDTPolicy(d) if "trees" in d else Policy(d["params"])
