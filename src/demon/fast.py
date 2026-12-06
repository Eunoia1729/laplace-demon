"""Compiled (numba) versions of the physics hot paths, for live trading.

The NumPy engine is vectorised over balls, but it pays Python overhead on every 240 Hz step, so a
single Monte Carlo belief takes ~0.5 s however few balls it runs: 30 frames of delay, which is the
whole edge. These kernels loop over balls and steps in machine code, with the same arithmetic in
the same order as physics.Engine (tests check nudge-free runs agree exactly), so a 128-ball belief
takes a few milliseconds.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from demon.board import DEFAULT_BOARD
from demon.physics import DEFAULT_PARAMS, DT, FRAME_STEPS

_ROW_Y, _PIN_X, _VALID = DEFAULT_BOARD.pin_table()
_PIN_X = np.nan_to_num(_PIN_X, nan=-1e9)
_COUNTS = _VALID.sum(axis=1).astype(np.int64)
_B = DEFAULT_BOARD
_CONST = np.array([
    _B.width, _B.height, _B.ball_r, _B.pin_r, _B.last_row_y, _B.wall_slant, _B.wall_length,
    DEFAULT_PARAMS.gravity, DEFAULT_PARAMS.bounce, DEFAULT_PARAMS.nudge, DT,
])


@njit(cache=True)
def seed(s):
    np.random.seed(s)


@njit(cache=True)
def _step(s, c, row_y, pin_x, counts, nudging):
    """One 240 Hz step of one ball, in place on s = [x, y, vx, vy]."""
    W, H, R, PR, LAST, S, L, g, bounce, nudge, dt = c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10]
    k = 1 + bounce
    x, y, vx, vy = s[0], s[1], s[2], s[3]
    vy = vy + g * dt
    x = x + vx * dt
    y = y + vy * dt
    wnx, wny = H / L, -S / L
    d_left = (x * H - y * S) / L
    d_right = ((W - x) * H - y * S) / L
    for side in range(2):
        nx = wnx if side == 0 else -wnx
        d = d_left if side == 0 else d_right
        if d < R:
            push = R - d
            x, y = x + nx * push, y + wny * push
            into = -(vx * nx + vy * wny)
            if into > 0:
                vx += k * into * nx
                vy += k * into * wny
    if y > LAST and abs(x - W / 2) < R:
        sgn = 1.0 if x > W / 2 else -1.0
        x = W / 2 + sgn * R
        vx = sgn * abs(vx) * bounce
    contact = R + PR
    rows = row_y.shape[0]
    r = int(np.rint((y - row_y[0]) / (row_y[1] - row_y[0])))
    r = min(max(r, 0), rows - 1)
    dy = y - row_y[r]
    if abs(dy) < contact:
        for j in range(counts[r]):
            dx = x - pin_x[r, j]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < contact:
                nx, ny = dx / dist, dy / dist
                x, y = pin_x[r, j] + nx * contact, row_y[r] + ny * contact
                into = -(vx * nx + vy * ny)
                if into > 0:
                    vx += k * into * nx
                    vy += k * into * ny
                    if nudging:
                        t = (2 * np.random.random() - 1) * (nudge * math.sqrt(3) / 2)
                        cos, sin = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
                        vx, vy = vx * cos - vy * sin, vx * sin + vy * cos
                break
    s[0], s[1], s[2], s[3] = x, y, vx, vy


@njit(cache=True)
def _advance(states, frames, c, row_y, pin_x, counts, nudging):
    """Step every ball `frames` frames forward in place; returns which ones reached the floor."""
    floor = c[1] - c[2]
    landed = np.zeros(states.shape[0], dtype=np.bool_)
    for i in range(states.shape[0]):
        s = states[i]
        for _ in range(frames * 4):
            if s[1] >= floor:
                landed[i] = True
                break
            _step(s, c, row_y, pin_x, counts, nudging)
        if s[1] >= floor:
            landed[i] = True
    return landed


@njit(cache=True)
def _left_fraction(states, c, row_y, pin_x, counts, nudging, max_steps):
    floor, half = c[1] - c[2], c[0] / 2
    left = 0
    s = np.empty(4)
    for i in range(states.shape[0]):
        s[:] = states[i]
        for _ in range(max_steps):
            if s[1] >= floor:
                break
            _step(s, c, row_y, pin_x, counts, nudging)
        if s[0] < half:
            left += 1
    return left / states.shape[0]


def advance(states: np.ndarray, frames: int, nudging=True) -> np.ndarray:
    """Step balls (float64[N, 4], modified in place) forward; returns a bool mask of landed balls."""
    return _advance(states, frames, _CONST, _ROW_Y, _PIN_X, _COUNTS, nudging)


@njit(cache=True)
def _left_fraction_weighted(states, w, seeds, c, row_y, pin_x, counts, max_steps):
    floor, half = c[1] - c[2], c[0] / 2
    tot = 0.0
    left = 0.0
    s = np.empty(4)
    for i in range(states.shape[0]):
        if w[i] <= 0.0:
            continue
        np.random.seed(seeds[i])
        s[:] = states[i]
        for _ in range(max_steps):
            if s[1] >= floor:
                break
            _step(s, c, row_y, pin_x, counts, True)
        tot += w[i]
        if s[0] < half:
            left += w[i]
    return left / tot


def p_left_weighted(states: np.ndarray, w: np.ndarray, seeds: np.ndarray) -> float:
    """Weighted P(left) over every particle, each rolled out once with its own nudge stream.

    Rolling out all particles with their filter weights, instead of resampling 128 of them, cuts
    the estimate's noise from about 0.030 to 0.019 on recorded drops (replay, 3,872 updates)."""
    return _left_fraction_weighted(np.ascontiguousarray(states, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64),
                                   np.ascontiguousarray(seeds, dtype=np.int64), _CONST, _ROW_Y, _PIN_X, _COUNTS,
                                   2000 * FRAME_STEPS)


def p_left(states: np.ndarray, nudging=True) -> float:
    """Fraction of balls that land left, each with fresh nudges (Monte Carlo P(left))."""
    return _left_fraction(np.ascontiguousarray(states, dtype=np.float64), _CONST, _ROW_Y, _PIN_X, _COUNTS,
                          nudging, 2000 * FRAME_STEPS)


@njit(cache=True)
def _track(states, logw, obs, c, row_y, pin_x, counts, edge_std, jitter_pos, jitter_vel):
    """The particle filter's per-frame update (see live.Tracker.observe) over a run of frames.

    For each observed frame: advance every particle one frame, weight it by how far it falls
    outside the 0.1 px rounding box, and resample with jitter once the effective sample size
    drops below half. Returns how many frames it got through: fewer than len(obs) means the track
    was lost on the last of them, and the caller re-seeds before carrying on.
    """
    n = states.shape[0]
    floor = c[1] - c[2]
    inv = 0.5 / (edge_std * edge_std)
    w = np.empty(n)
    for f in range(obs.shape[0]):
        ox, oy = obs[f, 0], obs[f, 1]
        best = np.inf
        for i in range(n):
            s = states[i]
            landed = s[1] >= floor
            for _ in range(4):
                if landed:
                    break
                _step(s, c, row_y, pin_x, counts, True)
                landed = s[1] >= floor
            if landed:
                logw[i] = -np.inf
                continue
            ex = max(abs(s[0] - ox) - 0.05, 0.0)
            ey = max(abs(s[1] - oy) - 0.05, 0.0)
            logw[i] -= (ex * ex + ey * ey) * inv
            best = min(best, max(ex, ey))
        top = logw.max()
        if best > 0.02 or not np.isfinite(top):
            return f + 1, True
        total = 0.0
        for i in range(n):
            w[i] = math.exp(logw[i] - top)
            total += w[i]
        sq = 0.0
        for i in range(n):
            w[i] /= total
            sq += w[i] * w[i]
        if 1.0 / sq < n / 2:
            cdf = np.cumsum(w)
            pick = np.searchsorted(cdf, np.random.random(n) * cdf[-1])
            old = states.copy()
            for i in range(n):
                j = min(pick[i], n - 1)
                states[i, 0] = old[j, 0] + np.random.normal(0.0, jitter_pos)
                states[i, 1] = old[j, 1] + np.random.normal(0.0, jitter_pos)
                states[i, 2] = old[j, 2] + np.random.normal(0.0, jitter_vel)
                states[i, 3] = old[j, 3] + np.random.normal(0.0, jitter_vel)
                logw[i] = 0.0
    return obs.shape[0], False


def track(states: np.ndarray, logw: np.ndarray, obs, edge_std=0.01, jitter=(1e-4, 1e-3)) -> tuple[int, bool]:
    """Particle-filter over observed frames obs (float[k, 2]), in place: (frames processed, lost)."""
    obs = np.ascontiguousarray(obs, dtype=np.float64).reshape(-1, 2)
    return _track(states, logw, obs, _CONST, _ROW_Y, _PIN_X, _COUNTS, edge_std, jitter[0], jitter[1])
