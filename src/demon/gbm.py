"""Gradient-boosted trees for binary outcomes in plain numpy, so the 1 GB VM can retrain the GBDT policy
(demon.rl.GBDTPolicy) without lightgbm. Histogram splits (quantile bins), level-wise trees, Newton leaf
values with L2 shrinkage, row subsampling. Trees come out in GBDTPolicy's format: per tree the lists
(feature, threshold, left child, right child, leaf values), x <= threshold goes left, a child < 0 is the leaf
~child, and the starting log-odds is folded into the first tree's leaves.
"""
from __future__ import annotations

import numpy as np


def bin_edges(X, bins=64):
    return [np.unique(np.quantile(X[:, j], np.linspace(0, 1, bins + 1)[1:-1])) for j in range(X.shape[1])]


def binned(X, edges):
    return np.stack([np.searchsorted(e, X[:, j], side="left") for j, e in enumerate(edges)], axis=1).astype(np.int32)


def predict_tree(tree, X):
    feat, thr, left, right, leaf = (np.asarray(v) for v in tree)
    i = np.zeros(len(X), int)
    while True:
        m = i >= 0
        if not m.any():
            break
        ii = i[m]
        go = X[m, feat[ii]] <= thr[ii]
        i[m] = np.where(go, left[ii], right[ii])
    return leaf[~i]


def predict_raw(trees, X):
    return sum(predict_tree(t, X) for t in trees)


def _tree(B, edges, g, h, use, depth, min_leaf, lam, lr):
    """One tree on the rows in `use`. Returns it in export format."""
    nb = [len(e) + 1 for e in edges]
    nodes = [None]  # each: ("split", feature, threshold, left id, right id) or ("leaf", value)
    frontier = [0]
    pos = np.where(use, 0, -1)  # row -> its node's place in the frontier
    for _ in range(depth):
        if not frontier:
            break
        nf = len(frontier)
        act = pos >= 0
        a, ga, ha = pos[act], g[act], h[act]
        G, H = np.bincount(a, ga, nf), np.bincount(a, ha, nf)
        C = np.bincount(a, minlength=nf)
        base = G ** 2 / (H + lam)
        best = np.zeros(nf)
        bf, bb = np.full(nf, -1), np.zeros(nf, int)
        Ba = B[act]
        for j in range(B.shape[1]):
            idx = a * nb[j] + Ba[:, j]
            Gh = np.bincount(idx, ga, nf * nb[j]).reshape(nf, nb[j]).cumsum(1)[:, :-1]
            Hh = np.bincount(idx, ha, nf * nb[j]).reshape(nf, nb[j]).cumsum(1)[:, :-1]
            Ch = np.bincount(idx, minlength=nf * nb[j]).reshape(nf, nb[j]).cumsum(1)[:, :-1]
            if Gh.shape[1] == 0:
                continue
            GR, HR, CR = G[:, None] - Gh, H[:, None] - Hh, C[:, None] - Ch
            gain = Gh ** 2 / (Hh + lam) + GR ** 2 / (HR + lam) - base[:, None]
            gain[(Ch < min_leaf) | (CR < min_leaf)] = -np.inf
            k = gain.argmax(1)
            gk = gain[np.arange(nf), k]
            up = gk > best
            best[up], bf[up], bb[up] = gk[up], j, k[up]
        new_frontier, place = [], np.full(nf, -1)
        lpos, rpos = np.full(nf, -1), np.full(nf, -1)
        for q, node in enumerate(frontier):
            if bf[q] < 0:
                nodes[node] = ("leaf", -lr * G[q] / (H[q] + lam))
                continue
            lid, rid = len(nodes), len(nodes) + 1
            nodes += [None, None]
            nodes[node] = ("split", int(bf[q]), float(edges[bf[q]][bb[q]]), lid, rid)
            lpos[q], rpos[q] = len(new_frontier), len(new_frontier) + 1
            new_frontier += [lid, rid]
            place[q] = 1
        rows = np.where(act)[0]
        q = pos[rows]
        split = place[q] > 0
        r, q = rows[split], q[split]
        goleft = B[r, bf[q]] <= bb[q]
        pos[rows[~split]] = -1
        pos[r] = np.where(goleft, lpos[q], rpos[q])
        frontier = new_frontier
    if frontier:
        act = pos >= 0
        nf = len(frontier)
        G = np.bincount(pos[act], g[act], nf)
        H = np.bincount(pos[act], h[act], nf)
        for q, node in enumerate(frontier):
            nodes[node] = ("leaf", -lr * G[q] / (H[q] + lam))
    # export: internal nodes numbered in order, leaves as ~k
    feat, thr, left, right, leaf = [], [], [], [], []

    def walk(nid):
        nd = nodes[nid]
        if nd[0] == "leaf":
            leaf.append(float(nd[1]))
            return ~(len(leaf) - 1)
        i = len(feat)
        feat.append(nd[1])
        thr.append(nd[2])
        left.append(0)
        right.append(0)
        left[i] = walk(nd[3])
        right[i] = walk(nd[4])
        return i

    root = walk(0)
    if root < 0:
        feat, thr, left, right = [0], [0.0], [root], [root]
    return [feat, thr, left, right, leaf]


def fit(X, y, w=None, trees=200, lr=0.06, depth=5, min_leaf=200, lam=5.0, bins=64, subsample=0.8, seed=0,
        log=None, loss="logloss"):
    """Boosting for binary log-loss (sigmoid(predict_raw(trees, X)) is P(y = 1)) or, with loss="l2", squared
    error (predict_raw is the prediction)."""
    rng = np.random.default_rng(seed)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    edges = bin_edges(X, bins)
    B = binned(X, edges)
    if loss == "l2":
        f0 = float(np.sum(w * y) / np.sum(w))
    else:
        p0 = np.clip(np.sum(w * y) / np.sum(w), 1e-3, 1 - 1e-3)
        f0 = float(np.log(p0 / (1 - p0)))
    F = np.full(len(y), f0)
    out = []
    for k in range(trees):
        if loss == "l2":
            g, h = w * (F - y), w
        else:
            p = 1 / (1 + np.exp(-F))
            g, h = w * (p - y), w * p * (1 - p)
        use = rng.random(len(y)) < subsample
        tr = _tree(B, edges, g, h, use, depth, min_leaf, lam, lr)
        F += predict_tree(tr, X)
        out.append(tr)
        if log and loss != "l2" and (k + 1) % 50 == 0:
            p = np.clip(1 / (1 + np.exp(-F)), 1e-6, 1 - 1e-6)
            log(f"  tree {k + 1}: train log-loss {-np.mean(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / w.mean():.4f}")
    out[0][4] = [v + f0 for v in out[0][4]]
    return out


def isotonic(x, y, w=None):
    """Pool-adjacent-violators fit of y on x: (knots x, fitted y) for np.interp."""
    o = np.argsort(x, kind="stable")
    x, y = np.asarray(x, float)[o], np.asarray(y, float)[o]
    w = np.ones(len(x)) if w is None else np.asarray(w, float)[o]
    vals, wts, xs_lo, xs_hi = [], [], [], []
    for xi, yi, wi in zip(x, y, w):
        vals.append(yi)
        wts.append(wi)
        xs_lo.append(xi)
        xs_hi.append(xi)
        while len(vals) > 1 and vals[-2] >= vals[-1]:
            v2, w2, hi = vals.pop(), wts.pop(), xs_hi.pop()
            xs_lo.pop()
            vals[-1] = (vals[-1] * wts[-1] + v2 * w2) / (wts[-1] + w2)
            wts[-1] += w2
            xs_hi[-1] = hi
    kx, ky = [], []
    for v, lo, hi in zip(vals, xs_lo, xs_hi):
        kx += [lo, hi]
        ky += [v, v]
    return np.clip(np.array(kx), 0, 1), np.clip(np.array(ky), 1e-3, 1 - 1e-3)
