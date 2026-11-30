import numpy as np

from demon.opponents import View
from demon.physics import belief_tracked, track
from demon.policy import ACTIONS, MLP, PolicyTrader, mirrored
from demon.sim import BankRound


def view(x, belief, price_left, cost_left, cost_right):
    return View(frame=120, frontier=132, x=x, y=300, true_x=x, true_y=290, belief=belief,
                price_left=price_left, cost_left=cost_left, cost_right=cost_right, net=0, buyers=0,
                price_history=[])


def test_policy_is_side_symmetric():
    # Any weights: mirroring the board must mirror the decision, so no side preference can be learned.
    rng = np.random.default_rng(0)
    for _ in range(50):
        net = MLP(params=rng.normal(0, 1, MLP().size))
        b, p = rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95)
        cl, cr = round(p + 0.02, 2), round(1 - p + 0.02, 2)
        a, m = PolicyTrader(net, latency=0), PolicyTrader(net, latency=0)
        a.reset(rng), m.reset(rng)
        left = a.act(view(150.0, b, p, cl, cr))
        right = m.act(view(250.0, 1 - b, round(1 - p, 2), cr, cl))
        swap = {"left": "right", "right": "left"}
        assert [swap[s] for s in left] == right


def test_untrained_policy_is_the_edge_rule():
    t = PolicyTrader(MLP(), latency=0)
    t.reset(np.random.default_rng(0))
    assert t.act(view(150.0, 0.8, 0.5, 0.52, 0.52)) == ["left"] * 3  # edge 0.28 > 0.15
    t.reset(np.random.default_rng(0))
    assert t.act(view(150.0, 0.6, 0.5, 0.52, 0.52)) == []  # edge 0.08 < 0.15
    assert len(ACTIONS) == 5


def test_mirrored_round():
    br = BankRound(np.array([[150.0, 0.0], [140.0, 10.0]]), True, 1, np.array([0.7, 0.9]), 1)
    m = mirrored(br)
    assert m.path[1, 0] == 260.0 and not m.left and np.allclose(m.belief, [0.3, 0.1])


def test_tracker_follows_live_ball(live_rounds):
    rng = np.random.default_rng(0)
    for r in live_rounds:
        path = r.positions()
        frames = [60, len(path) // 2, r.close_frame()]
        out = track(path, frames, particles=1000, rng=rng)
        for f in frames:
            # the particles still round to (close to) what the stream showed
            assert np.abs(np.median(out[f][:, :2], axis=0) - path[f]).max() < 0.1
        late = belief_tracked(path, [r.close_frame()], n=64, particles=1000, rng=rng)[0]
        assert (late > 0.5) == (r.bucket == "left")
