import numpy as np
import pytest

from demon.opponents import HouseTrader, InformedTrader, Population
from demon.sim import BounceEnv, RoundBank, evaluate, flow_stats, logged_stats, play, run_round, simulated_stats


@pytest.fixture(scope="module")
def bank():
    return RoundBank.generate(6, particles=8, seed=1, workers=1)


def test_bank_is_reproducible_and_saves(bank, tmp_path):
    again = RoundBank.generate(2, particles=8, seed=1, workers=1)
    assert np.array_equal(again.rounds[0].path, bank.rounds[0].path)
    bank.save(tmp_path / "b.npz")
    back = RoundBank.load(tmp_path / "b.npz")
    assert len(back) == len(bank) and np.array_equal(back.rounds[3].belief, bank.rounds[3].belief)


def test_beliefs_end_sure_of_the_winner(bank):
    for r in bank.rounds:
        assert (r.belief_at(len(r.path) - 1) > 0.5) == r.left


def test_round_accounting(bank):
    rng = np.random.default_rng(0)
    br = bank.rounds[0]
    res = run_round(br, Population().sample(rng), rng)
    signed = sum(1 if t[2] == "left" else -1 for t in res.trades)
    assert signed == res.net[-1]
    assert all(t[0] < br.close_frame for t in res.trades)


def test_house_steps_aside_for_players(bank):
    rng = np.random.default_rng(0)
    crowd = [InformedTrader(name=f"p{i}", edge=-1, latency=0, period=1, burst=1) for i in range(5)]
    res = run_round(bank.rounds[0], [HouseTrader(i) for i in range(5)] + crowd, rng)
    first_player = min(t[0] for t in res.trades if t[1].startswith("p"))
    assert not [t for t in res.trades if t[1].startswith("house") and t[0] > first_player + 1]


def test_rate_limit(bank):
    rng = np.random.default_rng(0)
    spam = InformedTrader(name="spam", edge=-1, latency=1, period=1, burst=10)
    gen = play(bank.rounds[0], [spam], rng, batch_frames=0)  # continuous: trades stamped on arrival
    res = None
    while res is None:
        try:
            next(gen)
        except StopIteration as done:
            res = done.value
    frames = [t[0] for t in res.trades]
    assert all(sum(1 for g in frames if f - 60 < g <= f) <= 10 for f in frames)


def test_flow_stats_shapes(bank, live_rounds):
    assert logged_stats(live_rounds).shape[1] == 8
    rng = np.random.default_rng(0)
    assert simulated_stats(bank, Population(), 3, rng).shape == (3, 8)
    assert flow_stats(np.array([1, 50]), np.array([0, 3]), True, 100).shape == (8,)


def test_evaluate_and_env(bank):
    out = evaluate(lambda: InformedTrader(belief_noise=0), bank, Population(), n=5)
    assert out["rounds"] == 5
    env = BounceEnv(bank, seed=0)
    obs, _ = env.reset()
    assert obs.shape == (env.obs_size,)
    done, steps = False, 0
    while not done:
        obs, reward, done, _, info = env.step(1 if steps == 0 else 0)
        steps += 1
    assert "result" in info and steps > 1


def test_batch_shares_one_price(bank):
    rng = np.random.default_rng(0)
    crowd = [InformedTrader(name=f"p{i}", edge=-1, latency=1, period=1000, burst=2) for i in range(4)]
    res = run_round(bank.rounds[0], crowd, rng)
    by_frame = {}
    for f, who, side, cost in res.trades:
        by_frame.setdefault((f, side), set()).add(cost)
    assert all(len(costs) == 1 for costs in by_frame.values())
