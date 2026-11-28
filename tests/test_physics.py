import numpy as np

from demon.board import DEFAULT_BOARD, Board
from demon.physics import Engine, Params, estimate_state, predict_from_path


def test_default_board_matches_live(records):
    live = Board.from_json(next(r["data"]["board"] for r in records if r["event"] == "_session"))
    assert np.allclose(np.array(live.pins), np.array(DEFAULT_BOARD.pins))
    assert (live.width, live.height, live.last_row_y, live.wall_slant) == (400, 560, 516, 60)


def test_free_fall_matches_live_stream(live_rounds):
    # Until its first contact, a drop depends only on start_x, known to within the 0.1px rounding.
    eng = Engine(params=Params(nudge=0))
    for r in live_rounds:
        path = r.positions()
        states, _ = eng.drop(path[0, 0])
        sim = np.round(states[:50, :2], 1)
        assert np.abs(sim - path[:50]).max() <= 0.11


def test_one_frame_ahead_matches_live_stream(live_rounds):
    eng = Engine(params=Params(nudge=0))
    errs = []
    for r in live_rounds:
        path = r.positions()
        for t in range(12, len(path) - 1, 5):
            s, _ = estimate_state(path[: t + 1])
            d = eng.run(*[[v] for v in s], record=True, max_frames=2)
            if d.states.shape[1] > 1:
                errs.append(np.abs(d.states[0, 1, :2] - path[t + 1]).max())
    assert np.median(errs) < 0.06  # i.e. within the stream's rounding


def test_deterministic_replay():
    eng = Engine()
    a, ba = eng.drop(201.234567, nudge_seed=42)
    b, bb = eng.drop(201.234567, nudge_seed=42)
    c, _ = eng.drop(201.234567, nudge_seed=43)
    assert np.array_equal(a, b) and ba == bb
    assert a.shape != c.shape or not np.array_equal(a, c)


def test_vectorised_matches_single():
    eng = Engine(params=Params(nudge=0))
    xs = np.array([90.0, 150.5, 200.1, 310.7])
    batch = eng.run(xs, np.zeros(4), np.zeros(4), np.zeros(4), record=True)
    for i, x in enumerate(xs):
        one, _ = eng.drop(x)
        assert np.array_equal(batch.states[i, : len(one)], one)


def test_p_left_is_sure_inside_a_bucket():
    eng = Engine()
    rng = np.random.default_rng(0)
    assert eng.p_left(120, 530, 0, 50, n=32, rng=rng) == 1.0
    assert eng.p_left(280, 530, 0, 50, n=32, rng=rng) == 0.0


def test_predict_from_partial_live_path(live_rounds):
    rng = np.random.default_rng(0)
    for r in live_rounds:
        path = r.positions()
        late = predict_from_path(path[: r.close_frame()], n=64, rng=rng)
        assert (late > 0.5) == (r.bucket == "left")
