"""The ball physics, as a vectorised engine that steps many balls at once.

The live game is deterministic apart from one hidden source of chance: at every pin bounce the
ball's velocity is turned by a small random angle (std ~0.003 rad), drawn from a seed that is
only revealed after the round. So nobody can solve a drop exactly, but the *distribution* of
outcomes from any state can be computed by Monte Carlo: start many copies of the ball at the
observed state, give each its own nudges, and count where they land. That is what `p_left` does,
and it is the core of the digital twin.

Integration matches the server: semi-implicit Euler at 240 Hz, 4 steps per 60 Hz frame, with
walls, then the divider, then pins resolved in that order each step. Arithmetic is ordered the
same way so that a nudge-free drop (or one with a known seed) replays bit-for-bit.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from demon.board import DEFAULT_BOARD, Board

FRAME_STEPS = 4
DT = 1 / 240
FPS = 60
POSITION_NOISE = 0.05 / math.sqrt(3)  # std of the stream's rounding to 0.1px (uniform ±0.05)


@dataclass(frozen=True)
class Params:
    gravity: float = 400.0  # px/s^2
    bounce: float = 0.85  # restitution
    nudge: float = 0.003  # std of the hidden turn at each pin bounce, radians


DEFAULT_PARAMS = Params()


@dataclass
class Drop:
    """Result of simulating one or more balls to the floor."""

    left: np.ndarray  # bool[N]: landed in the left bucket
    frames: np.ndarray  # int[N]: frames recorded before landing (the server's len(path))
    states: np.ndarray | None = None  # float[N, F, 4] (x, y, vx, vy) per frame, NaN after landing

    def p_left(self) -> float:
        return float(self.left.mean())


class Engine:
    def __init__(self, board: Board = DEFAULT_BOARD, params: Params = DEFAULT_PARAMS):
        self.board, self.params = board, params
        self.row_y, self.pin_x, _ = board.pin_table()
        b = board
        self._wall_nx, self._wall_ny = b.height / b.wall_length, -b.wall_slant / b.wall_length

    def run(self, x, y, vx, vy, rng=None, nudge_seed=None, record=False, max_frames=2000) -> Drop:
        """Step balls from the given state (arrays of equal length) until each reaches the floor.

        Nudges come from `rng` (a numpy Generator, one independent draw per bounce per ball), or
        for a single ball from Python's `random.Random(nudge_seed)` exactly as the server draws
        them. With neither, there are no nudges.
        """
        b, p = self.board, self.params
        x, y, vx, vy = (np.array(a, dtype=np.float64, ndmin=1).copy() for a in (x, y, vx, vy))
        n = len(x)
        seeded = random.Random(nudge_seed) if nudge_seed is not None and p.nudge else None
        if seeded is not None and n != 1:
            raise ValueError("nudge_seed replays one ball; use rng for many")
        nudging = p.nudge > 0 and (rng is not None or seeded is not None)
        reach = p.nudge * math.sqrt(3) / 2
        floor, R, contact = b.height - b.ball_r, b.ball_r, b.ball_r + b.pin_r
        wnx, wny, L, H, S, W = self._wall_nx, self._wall_ny, b.wall_length, b.height, b.wall_slant, b.width
        k = 1 + p.bounce
        frames = np.zeros(n, dtype=np.int64)
        states = np.full((n, max_frames, 4), np.nan) if record else None
        active = y < floor
        rows = len(self.row_y)
        step = 0
        while active.any():
            if step % FRAME_STEPS == 0:
                f = step // FRAME_STEPS
                if f >= max_frames:
                    break
                if record:
                    states[active, f] = np.stack([x, y, vx, vy], axis=1)[active]
                frames[active] = f + 1
            step += 1
            idx = np.flatnonzero(active)
            ax, ay, avx, avy = x[idx], y[idx], vx[idx], vy[idx]

            avy = avy + p.gravity * DT
            ax = ax + avx * DT
            ay = ay + avy * DT

            # Walls. Both distances use the position before either wall pushes the ball back.
            d_left = (ax * H - ay * S) / L
            d_right = ((W - ax) * H - ay * S) / L
            for nx, ny, d in ((wnx, wny, d_left), (-wnx, wny, d_right)):
                hit = d < R
                if hit.any():
                    push = R - d[hit]
                    ax[hit], ay[hit] = ax[hit] + nx * push, ay[hit] + ny * push
                    into = -(avx[hit] * nx + avy[hit] * ny)
                    m = into > 0
                    hv = np.flatnonzero(hit)[m]
                    avx[hv] += k * into[m] * nx
                    avy[hv] += k * into[m] * ny

            # Divider between the buckets.
            hit = (ay > b.last_row_y) & (np.abs(ax - W / 2) < R)
            if hit.any():
                side = np.where(ax[hit] > W / 2, 1.0, -1.0)
                ax[hit] = W / 2 + side * R
                avx[hit] = side * np.abs(avx[hit]) * p.bounce

            # Pins: only the row nearest the ball can be in reach, and only if the ball is
            # within a contact distance of that row's height (most of the time it isn't).
            row = np.clip(np.rint((ay - self.row_y[0]) / (self.row_y[1] - self.row_y[0])), 0, rows - 1).astype(int)
            dy_all = ay - self.row_y[row]
            near = np.flatnonzero(np.abs(dy_all) < contact)
            if len(near):
                row = row[near]
                dx = ax[near, None] - self.pin_x[row]
                dy = dy_all[near]
                with np.errstate(invalid="ignore"):
                    dist = np.sqrt(dx * dx + (dy * dy)[:, None])
                    touching = dist < contact
                local = np.flatnonzero(touching.any(axis=1))
            else:
                local = near
            if len(local):
                hit = near[local]
                j = touching[local].argmax(axis=1)
                pdist = dist[local, j]
                nx, ny = dx[local, j] / pdist, dy[local] / pdist
                px, py = self.pin_x[row[local], j], self.row_y[row[local]]
                ax[hit], ay[hit] = px + nx * contact, py + ny * contact
                into = -(avx[hit] * nx + avy[hit] * ny)
                m = into > 0
                hv, nx, ny, into = hit[m], nx[m], ny[m], into[m]
                avx[hv] += k * into * nx
                avy[hv] += k * into * ny
                if nudging and len(hv):
                    if seeded is not None:
                        t = np.array([(2 * seeded.random() - 1) * reach for _ in hv])
                    else:
                        t = (2 * rng.random(len(hv)) - 1) * reach
                    cos, sin = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
                    bvx, bvy = avx[hv], avy[hv]
                    avx[hv], avy[hv] = bvx * cos - bvy * sin, bvx * sin + bvy * cos

            x[idx], y[idx], vx[idx], vy[idx] = ax, ay, avx, avy
            active[idx] = ay < floor

        if record:
            states = states[:, : frames.max()]
        return Drop(left=x < W / 2, frames=frames, states=states)

    def drop(self, start_x: float, rng=None, nudge_seed=None) -> tuple[np.ndarray, str]:
        """One full drop from rest at the top, like a round on the server. Returns states[F, 4]."""
        d = self.run([start_x], [0.0], [0.0], [0.0], rng=rng, nudge_seed=nudge_seed, record=True)
        return d.states[0], ("left" if d.left[0] else "right")

    def p_left(self, x, y, vx, vy, n=256, rng=None, state_std=None) -> float:
        """Chance of landing left from a state, by Monte Carlo over the hidden nudges.

        state_std (4 stds, or a 4x4 covariance) adds uncertainty about the state itself, e.g.
        from estimating it off rounded stream positions.
        """
        rng = rng or np.random.default_rng()
        s = np.tile(np.array([x, y, vx, vy], dtype=np.float64), (n, 1))
        if state_std is not None:
            cov = np.asarray(state_std, dtype=np.float64)
            s += rng.multivariate_normal(np.zeros(4), cov, n) if cov.ndim == 2 else rng.normal(0, cov, (n, 4))
        return self.run(*s.T, rng=rng).p_left()

    def belief_curve(self, states: np.ndarray, at_frames, n=64, rng=None) -> np.ndarray:
        """p_left from the exact state at each of `at_frames` of one drop, in one batched run."""
        rng = rng or np.random.default_rng()
        at = np.asarray(at_frames)
        s = np.repeat(states[at], n, axis=0)
        d = self.run(*s.T, rng=rng)
        return d.left.reshape(len(at), n).mean(axis=1)


def positions(states: np.ndarray) -> list[tuple[float, float]]:
    """Frame states rounded to tenths of a pixel, as the stream sends them."""
    return [(round(float(x), 1), round(float(y), 1)) for x, y, *_ in states]


def estimate_state(path: np.ndarray, params: Params = DEFAULT_PARAMS, max_window=12, tol=0.07):
    """Estimate (x, y, vx, vy) at the last frame of an observed path of rounded positions.

    Fits free flight under gravity, exactly as the discrete integrator produces it, to the longest
    trailing window (up to max_window frames) the fit explains to within rounding (tol px). A
    bounce inside the window breaks the fit, so the window ends up starting after the last bounce.
    Returns (state[4], cov[4,4]); the covariance comes from the rounding noise.
    """
    path = np.asarray(path, dtype=np.float64)
    if len(path) < 2:
        x0 = path[-1, 0]
        return np.array([x0, path[-1, 1], 0.0, 0.0]), np.diag([POSITION_NOISE**2, POSITION_NOISE**2, 1e-6, 1e-6])
    best = None
    for w in range(min(max_window, len(path)), 1, -1):
        seg = path[-w:]
        steps = np.arange(w) * FRAME_STEPS  # substeps since the window's first frame
        A = np.stack([np.ones(w), steps * DT], axis=1)
        drop = params.gravity * DT * DT * steps * (steps + 1) / 2
        cx, *_ = np.linalg.lstsq(A, seg[:, 0], rcond=None)
        cy, *_ = np.linalg.lstsq(A, seg[:, 1] - drop, rcond=None)
        res = np.max(np.abs(np.concatenate([A @ cx - seg[:, 0], A @ cy + drop - seg[:, 1]])))
        if res <= tol or w == 2:
            best = (w, A, cx, cy)
            break
    w, A, cx, cy = best
    n_last = (w - 1) * FRAME_STEPS
    x = cx[0] + cx[1] * n_last * DT
    vx = cx[1]
    y = cy[0] + cy[1] * n_last * DT + params.gravity * DT * DT * n_last * (n_last + 1) / 2
    vy = cy[1] + params.gravity * DT * n_last
    # Covariance of (pos at last frame, velocity) for each axis, from the LS fit.
    J = np.array([[1, n_last * DT], [0, 1]])
    c = J @ np.linalg.inv(A.T @ A) @ J.T * POSITION_NOISE**2
    cov = np.zeros((4, 4))
    cov[np.ix_([0, 2], [0, 2])] = c
    cov[np.ix_([1, 3], [1, 3])] = c
    return np.array([x, y, vx, vy]), cov


def predict_from_path(path, engine: Engine | None = None, n=256, rng=None) -> float:
    """p_left given only the rounded positions seen so far (frame 0 onward, no gaps)."""
    engine = engine or Engine()
    rng = rng or np.random.default_rng()
    path = np.asarray(path, dtype=np.float64)
    # Still in free fall from rest: the start is known up to rounding, and the ball is at rest at
    # frame 0, so replay from the top rather than fitting.
    fall = engine.run([path[0, 0]], [0.0], [0.0], [0.0], record=True, max_frames=len(path))
    if fall.frames[0] >= len(path) and np.allclose(fall.states[0, : len(path), :2], path, atol=0.051):
        xs = path[0, 0] + rng.uniform(-0.05, 0.05, n)
        return engine.run(xs, np.zeros(n), np.zeros(n), np.zeros(n), rng=rng).p_left()
    state, cov = estimate_state(path, engine.params)
    return engine.p_left(*state, n=n, rng=rng, state_std=cov)
