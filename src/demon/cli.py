"""Command line: `demon log | rounds | stats | bank | fit | eval`."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np


def _progress(label):
    start = time.time()

    def show(i, n, *extra):
        msg = f"\r{label} {i}/{n} ({time.time() - start:.0f}s)"
        if extra:
            msg += f" best distance {extra[0]:.2f}"
        print(msg, end="", file=sys.stderr, flush=True)
        if i == n:
            print(file=sys.stderr)

    return show


def cmd_log(a):
    from demon import logger

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        n = logger.record(Path(a.data), a.url, stop_after=a.seconds)
        print(f"recorded {n} events")
    except KeyboardInterrupt:
        print("stopped")


def cmd_compact(a):
    from demon import logger

    for p in logger.compact(Path(a.data) / "raw"):
        print("compressed", p)


def cmd_rounds(a):
    from demon import logger, rounds

    files = [f for d in a.raw or [str(Path(a.data) / "raw")] for f in logger.raw_files(Path(d))]
    built = [r for r in rounds.assemble(logger.read_raw(files)) if a.since is None or r.started_at >= a.since]
    n = rounds.save(built, Path(a.out or Path(a.data) / "rounds.jsonl"))
    print(f"{n} rounds from {len(files)} raw files, {sum(r.complete for r in built)} complete")


def cmd_stats(a):
    from demon import market, rounds

    rs = rounds.load(Path(a.data) / "rounds.jsonl")
    if not rs:
        print("no complete rounds yet; run `demon log` then `demon rounds`")
        return
    left = np.mean([r.bucket == "left" for r in rs])
    frames = np.array([r.frames for r in rs])
    unexplained = sum(1 for r in rs for t in r.ticks if t["price_left"] is not None and t["net"] is None)
    print(f"rounds: {len(rs)}   left: {left:.1%}   frames: median {np.median(frames):.0f} "
          f"(range {frames.min()}-{frames.max()})   quotes LMSR can't explain: {unexplained}")
    # Market calibration: the market's price on the eventual winner, by how far through betting.
    print("\nprice on the eventual winner, by fraction of the betting window elapsed:")
    for lo, hi in [(0, .25), (.25, .5), (.5, .75), (.75, .9), (.9, 1.01)]:
        vals = []
        for r in rs:
            cf = r.close_frame()
            for t in r.ticks:
                if t["frame"] and t["price_left"] is not None and cf and lo <= t["frame"] / cf < hi:
                    vals.append(t["price_left"] if r.bucket == "left" else 1 - t["price_left"])
        if vals:
            print(f"  {lo:4.0%}-{min(hi, 1):4.0%}: mean {np.mean(vals):.2f}  (n={len(vals)})")
    deltas = {}
    for r in rs:
        for name, d in r.leaderboard_deltas().items():
            deltas.setdefault(name, []).append(d)
    if deltas:
        print("\ntop-10 accounts, points per round while observed:")
        for name, ds in sorted(deltas.items(), key=lambda kv: -sum(kv[1]))[:10]:
            print(f"  {name:18s} {np.mean(ds):+7.2f}/round over {len(ds)} rounds (total {sum(ds):+.1f})")


def cmd_bank(a):
    from demon.sim import RoundBank

    if a.from_logged:
        from demon import rounds

        rs = rounds.load(Path(a.data) / "rounds.jsonl")[: a.n]
        bank = RoundBank.from_logged(rs, seed=a.seed, progress=_progress("estimating beliefs"))
    else:
        bank = RoundBank.generate(a.n, seed=a.seed, progress=_progress("simulating drops"))
    bank.save(a.out)
    print(f"saved {len(bank)} rounds to {a.out}  (left rate {np.mean([r.left for r in bank.rounds]):.1%})")


def cmd_fit(a):
    from demon import rounds
    from demon.sim import RoundBank, fit_population, logged_stats

    real = logged_stats(rounds.load(Path(a.rounds or Path(a.data) / "rounds.jsonl")))
    if len(real) < 20:
        print(f"only {len(real)} usable rounds; log more before fitting")
        return
    bank = RoundBank.load(a.bank)
    reaction = None
    if a.belief_bank:
        from demon.sim import logged_reaction

        reaction = logged_reaction(rounds.load(Path(a.rounds or Path(a.data) / "rounds.jsonl")), RoundBank.load(a.belief_bank))
    pop, d = fit_population(real, bank, iters=a.iters, seed=a.seed, progress=_progress("fitting"), real_reaction=reaction)
    Path(a.out).write_text(json.dumps(pop.describe(), indent=2))
    print(f"distance {d:.2f}; population saved to {a.out}:\n{json.dumps(pop.describe(), indent=2)}")


def cmd_eval(a):
    from demon.opponents import InformedTrader, Population
    from demon.sim import RoundBank, evaluate

    bank = RoundBank.load(a.bank)
    pop = Population.from_dict(json.loads(Path(a.population).read_text())) if a.population else Population()
    hero = lambda: InformedTrader(edge=a.edge, belief_noise=0.0, latency=a.latency, burst=a.burst)  # noqa: E731
    print(json.dumps(evaluate(hero, bank, pop, n=a.n, seed=a.seed, budget=a.budget), indent=2))


def cmd_train(a):
    """Train the ES policy on the first --train drops, then compare it with the edge rules on the
    rest. The held-out drops are scored together with their mirror images, so a policy can't look
    good by leaning towards whichever side happened to win more often in the test set."""
    import numpy as np

    from demon.opponents import InformedTrader, Population
    from demon.policy import MLP, PolicyTrader, mirrored, train_es
    from demon.sim import RoundBank, evaluate

    bank = RoundBank.load(a.bank)
    pop = Population.from_dict(json.loads(Path(a.population).read_text()))
    train = RoundBank(bank.rounds[: a.train])
    held = bank.rounds[a.train :]
    test = RoundBank(held + [mirrored(r) for r in held])
    start = time.time()

    def show(g, n, ret):
        if g % 20 == 0 or g == n:
            print(f"  gen {g:3d}/{n}  mean train return {ret:+.3f}  ({time.time() - start:.0f}s)", flush=True)

    net = train_es(train, pop, generations=a.generations, latency=a.latency, min_cost=a.min_cost, seed=a.seed,
                   progress=show, min_depth=a.min_depth)
    np.save(a.out, net.params)
    print(f"saved {a.out}\nheld-out test: {len(held)} drops + mirror images, {a.n} rounds, latency {a.latency} frames")

    def row(name, make):
        r = evaluate(make, test, pop, n=a.n, seed=99, budget=10.0)
        print(f"  {name:16s} {r['mean_pnl']:+.3f} ± {r['stderr']:.3f}/round  shares {r['shares_per_round']:.1f}  "
              f"win {r['win_rate']:.0%}", flush=True)

    gate = dict(latency=a.latency, min_cost=a.min_cost, min_depth=a.min_depth)
    row("ES policy", lambda: PolicyTrader(net, **gate))
    for path in a.compare or []:
        old = MLP()
        row(Path(path).stem, lambda: PolicyTrader(old, params=np.load(path), **gate))
    row("untrained base", lambda: PolicyTrader(MLP(), latency=a.latency, min_cost=a.min_cost))
    for edge in (0.1, 0.15, 0.2, 0.3):
        row(f"edge rule {edge}", lambda: InformedTrader(edge=edge, belief_noise=0.0, latency=a.latency, burst=3,
                                                        min_cost=a.min_cost))


def cmd_trade(a):
    from demon.live import LiveTrader
    from demon.opponents import InformedTrader

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if a.policy:
        import numpy as np

        from demon.policy import MLP, PolicyTrader

        agent = PolicyTrader(MLP(params=np.load(a.policy)), latency=0, min_cost=a.min_cost)
    else:
        agent = InformedTrader(edge=a.edge, belief_noise=0.0, latency=0, burst=a.burst, min_cost=a.min_cost)
    trader = LiveTrader(agent, Path(a.data), name=a.name, dry_run=a.dry_run, max_rounds=a.rounds,
                        min_points=a.min_points, max_spend_per_round=a.max_spend,
                        spend_fraction=a.spend_fraction, min_depth=a.min_depth, size=a.size,
                        fade_size=a.fade_size, fade_min=a.fade_min, fade_max_spend=a.fade_max_spend,
                        fade_only=a.fade_only, fade_min_price=a.fade_min_price,
                        fade_spend_fraction=a.fade_spend_fraction, auto_reset=a.auto_reset,
                        big_gap=a.big_gap, big_size=a.big_size, mid_gap=a.mid_gap, mid_size=a.mid_size, big_override=a.big_override, big_min_depth=a.big_min_depth, big_max_depth=a.big_max_depth, early_frames=a.early_frames, early_min=a.early_min,
                        early_shrink=a.early_shrink, early_margin=a.early_margin, early_max=a.early_max, gap_rule=a.gap_rule, ensemble=a.ensemble, max_cost=a.max_cost, ens_gap=a.ens_gap, ens_size=a.ens_size, ens_min_depth=a.ens_min_depth, ens_max_depth=a.ens_max_depth, ens_max_spend=a.ens_max_spend, explore=a.explore, explore_prob=a.explore_prob, explore_max=a.explore_max, explore_min_gap=a.explore_min_gap, explore_min_depth=a.explore_min_depth, explore_spend=a.explore_spend, size_table=a.size_table, policy_file=a.policy_table, explore_eps=a.explore_eps, explore_kmax=a.explore_kmax, explore_wide=a.explore_wide, forecast=a.forecast, react_price=a.react_price, explore_boost_gap=a.explore_boost_gap, explore_boost_kmin=a.explore_boost_kmin, explore_cheap_eps=a.explore_cheap_eps, max_buys_per_second=a.max_rate, flow_gap=a.flow_gap, flow_prob=a.flow_prob, flow_split=a.flow_split, flow_spend_fraction=a.flow_spend_fraction, flow_max=a.flow_max, flow_shrink=a.flow_shrink, flow_table=a.flow_table, flow_eps=a.flow_eps, flow_kmax=a.flow_kmax, flow_rate=a.flow_rate, belief_all_prob=a.belief_all_prob,
                        rl_policy=a.rl_policy, rl_eps=a.rl_eps, rl_temp=a.rl_temp, rl_span=a.rl_span, rl_alt_hours=a.rl_alt_hours,
                        probe_margin=a.probe_margin, probe_max=a.probe_max, switch_interval=a.switch_interval, probe_fade=a.probe_fade)
    try:
        trader.run()
    except KeyboardInterrupt:
        print("stopped")


def cmd_ping(a):
    """Warm round-trip time to the game server: the latency a buy pays, before stream lag."""
    import statistics

    import httpx

    from demon.logger import BASE_URL, USER_AGENT

    with httpx.Client(base_url=BASE_URL, headers={"User-Agent": USER_AGENT}, timeout=5.0) as client:
        client.get("/board")  # open the connection first; a cold one adds DNS and TLS
        times = []
        for _ in range(a.n):
            t = time.perf_counter()
            client.get("/board")
            times.append((time.perf_counter() - t) * 1000)
            time.sleep(0.2)
    med = statistics.median(times)
    print(f"warm round trip: median {med:.0f} ms (min {min(times):.0f}, max {max(times):.0f}) = {med / 16.67:.1f} frames")


def main(argv=None):
    from demon.logger import BASE_URL

    ap = argparse.ArgumentParser(prog="demon", description=__doc__)
    ap.add_argument("--data", default="data", help="data directory (default: data)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("log", help="record the live event stream (read-only)")
    p.add_argument("--url", default=BASE_URL)
    p.add_argument("--seconds", type=float, help="stop after this long")
    p.set_defaults(fn=cmd_log)

    sub.add_parser("compact", help="gzip finished raw files").set_defaults(fn=cmd_compact)
    p = sub.add_parser("rounds", help="assemble raw events into data/rounds.jsonl")
    p.add_argument("--raw", action="append", help="raw directory (repeatable; default data/raw)")
    p.add_argument("--since", type=float, help="only rounds that started at or after this Unix time")
    p.add_argument("--out", help="output file (default data/rounds.jsonl)")
    p.set_defaults(fn=cmd_rounds)
    sub.add_parser("stats", help="summarise logged rounds").set_defaults(fn=cmd_stats)

    p = sub.add_parser("bank", help="build a bank of drops for simulation")
    p.add_argument("-n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--from-logged", action="store_true", help="use logged real paths instead of simulated ones")
    p.add_argument("--out", default="data/bank.npz")
    p.set_defaults(fn=cmd_bank)

    p = sub.add_parser("fit", help="fit the opponent population to logged order flow")
    p.add_argument("--bank", default="data/bank.npz")
    p.add_argument("--rounds", help="rounds file (default data/rounds.jsonl)")
    p.add_argument("--belief-bank", help="bank built from the same rounds (demon bank --from-logged); also fit the reaction to mispricings")
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/population.json")
    p.set_defaults(fn=cmd_fit)

    p = sub.add_parser("eval", help="backtest the baseline informed strategy in the twin")
    p.add_argument("--bank", default="data/bank.npz")
    p.add_argument("--population", help="population.json from `demon fit` (default: built-in guess)")
    p.add_argument("-n", type=int, default=1000)
    p.add_argument("--edge", type=float, default=0.05)
    p.add_argument("--latency", type=int, default=3)
    p.add_argument("--burst", type=int, default=3)
    p.add_argument("--budget", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("train", help="train the ES policy and test it on held-out drops")
    p.add_argument("--bank", default="data/bank_logged.npz")
    p.add_argument("--population", default="data/population_logged.json")
    p.add_argument("--train", type=int, default=600, help="drops to train on; the rest are held out")
    p.add_argument("--generations", type=int, default=120)
    p.add_argument("--latency", type=int, default=36, help="effective delay in frames (36 matches fills from home)")
    p.add_argument("--min-cost", type=float, default=0.15, help="never buy a side quoted below this")
    p.add_argument("--min-depth", type=float, default=0.0, help="never buy before the ball is this deep (as live)")
    p.add_argument("--compare", action="append", help="also test this saved policy (repeatable)")
    p.add_argument("-n", type=int, default=3000, help="test rounds per strategy")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/policy.npy")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("trade", help="trade live (one account, one stream; also logs the stream)")
    p.add_argument("--name", help="username to claim for the trading account")
    p.add_argument("--dry-run", action="store_true", help="decide but don't buy")
    p.add_argument("--rounds", type=int, help="stop after this many rounds")
    p.add_argument("--edge", type=float, default=0.2)
    p.add_argument("--burst", type=int, default=3)
    p.add_argument("--policy", help="a trained policy .npy from `demon train` instead of the edge rule")
    p.add_argument("--min-points", type=float, default=3.0, help="never buy below this many points")
    p.add_argument("--max-spend", type=float, default=5.0, help="most points to spend in one round")
    p.add_argument("--spend-fraction", type=float, help="also cap a round's spending at this fraction of the balance")
    p.add_argument("--min-cost", type=float, default=0.15, help="never buy a side quoted below this")
    p.add_argument("--min-depth", type=float, default=0.0,
                   help="only trade once the ball is this deep, as a fraction of the last pin row's height")
    p.add_argument("--size", type=int, default=1, help="shares per share the strategy asks for")
    p.add_argument("--fade-size", type=int, default=0, help="shares to buy against a crowded batch (0 = off)")
    p.add_argument("--fade-min", type=int, default=10, help="crowd shares in one batch that count as crowded")
    p.add_argument("--fade-max-spend", type=float, default=2.0, help="most points to spend fading in one round")
    p.add_argument("--fade-only", action="store_true", help="trade only the fade (for a test account)")
    p.add_argument("--rl-policy", help="learned side-and-size policy (demon.rl JSON, from scripts/rl_train.py); replaces the other strategies")
    p.add_argument("--rl-eps", type=float, default=0.1, help="--rl-policy: chance of exploring: the chosen side with a uniform 0-10 share count")
    p.add_argument("--rl-span", type=int, default=2, help="--rl-policy: explored counts lie within this of the greedy count")
    p.add_argument("--probe-margin", type=float, default=None,
                   help="table buys: one share at a time, each next one only while the forecast beats its cost (read from the last fill) by this")
    p.add_argument("--probe-fade", type=float, default=None,
                   help="--probe-margin: switch to the other side when it beats the forecast by this after the probe")
    p.add_argument("--probe-max", type=int, default=10, help="--probe-margin: most shares a decision")
    p.add_argument("--switch-interval", type=float, default=None, help="Python thread switch interval in seconds (default 0.005)")
    p.add_argument("--rl-alt-hours", action="store_true", help="--rl-policy only in odd UTC hours; the other strategies in even ones")
    p.add_argument("--rl-temp", type=float, default=1.0, help="--rl-policy: softmax temperature; 0 = always the best action (plus --rl-eps size exploration)")
    p.add_argument("--auto-reset", action="store_true", help="test accounts: reset to 10 points when broke")
    p.add_argument("--big-gap", type=float, help="forecast minus quote at which to buy --big-size shares")
    p.add_argument("--big-size", type=int, help="shares to buy on a big mispricing")
    p.add_argument("--big-override", action="store_true", help="buy on any gap >= --big-gap even if the policy or --min-cost says no")
    p.add_argument("--big-min-depth", type=float, help="depth gate for --big-override buys (default: --min-depth)")
    p.add_argument("--big-max-depth", type=float, help="trade only above this depth (leaves deeper trades to another bot)")
    p.add_argument("--early-frames", type=int, help="opening bet: bet once on the first chunk with frame <= this")
    p.add_argument("--early-min", type=float, default=0.6, help="opening bet only when the forecast is at least this sure")
    p.add_argument("--early-shrink", type=float, default=0.85, help="shrink the forecast toward 0.5 by this factor for sizing")
    p.add_argument("--early-margin", type=float, default=0.03, help="stop buying this far below the shrunk forecast")
    p.add_argument("--early-max", type=int, default=10, help="most shares in the opening bet")
    p.add_argument("--gap-rule", type=float, help="ignore the policy: buy the best side whenever forecast - quote >= this")
    p.add_argument("--ensemble", action="store_true", help="--gap-rule uses the recalibrated forecast blended with the price")
    p.add_argument("--max-cost", type=float, default=1.0, help="--gap-rule never buys a side quoted above this")
    p.add_argument("--ens-gap", type=float, default=None, help="add-on mid-drop rule: buy when the recalibrated forecast beats the quote by this")
    p.add_argument("--ens-size", type=int, default=2, help="shares per --ens-gap decision")
    p.add_argument("--ens-min-depth", type=float, default=0.25)
    p.add_argument("--ens-max-depth", type=float, default=0.75)
    p.add_argument("--ens-max-spend", type=float, default=2.0, help="per-round budget for the --ens-gap rule")
    p.add_argument("--explore", action="store_true", help="randomised sizing for offline learning (logs k and its probability)")
    p.add_argument("--explore-prob", type=float, default=0.3)
    p.add_argument("--explore-max", type=int, default=5)
    p.add_argument("--explore-min-gap", type=float, default=0.05)
    p.add_argument("--explore-min-depth", type=float, default=0.25)
    p.add_argument("--explore-spend", type=float, default=4.0, help="per-round budget for table/exploration buys; 0 = --spend-fraction of the points at round start")
    p.add_argument("--size-table", action="store_true", help="with --explore: size by the learned table instead of at random")
    p.add_argument("--policy-table", help="JSON size table {depths, gaps, table} replacing the built-in one")
    p.add_argument("--explore-eps", type=float, default=0.0, help="with --size-table: chance of a random share count instead")
    p.add_argument("--explore-kmax", type=int, help="largest random share count for --explore-eps (default --explore-max)")
    p.add_argument("--explore-wide", action="store_true", help="--explore-eps also outside the table's limits")
    p.add_argument("--forecast", choices=["ensemble", "stack"], default="ensemble",
                   help="forecast for table/explore buys: belief+price blend, or the stacked model with price and belief moves")
    p.add_argument("--flow-gap", type=lambda v: [float(x) for x in v.split(",")], default=None,
                   help="flow taking: on every price event buy 1 share when the forecast beats the quote by this (a comma list: one drawn per round)")
    p.add_argument("--flow-max", type=lambda v: [int(x) for x in v.split(",")], default=[1],
                   help="max shares per flow decision, sized by the shrunk LMSR rule (a comma list: one drawn per round)")
    p.add_argument("--flow-shrink", type=float, default=0.5, help="flow sizing: buy until the price is this far toward the forecast")
    p.add_argument("--flow-table", action="store_true",
                   help="flow share counts from the policy file's \"flow\" table, logged for the doubly robust learner")
    p.add_argument("--flow-eps", type=float, default=0.0, help="with --flow-table: chance of a random 0..--flow-kmax count")
    p.add_argument("--flow-kmax", type=int, default=10, help="with --flow-table: largest explored count")
    p.add_argument("--belief-all-prob", type=float, default=0.0,
                   help="fraction of rounds whose belief rolls out every weighted particle instead of 128 resampled")
    p.add_argument("--flow-rate", type=int, default=None,
                   help="flow sends at most this many shares a second, leaving the rest of --max-rate to table buys")
    p.add_argument("--flow-prob", type=float, default=1.0, help="chance a round trades flow (A/B within one account)")
    p.add_argument("--flow-split", type=float, default=0.5, help="flow uses the stacked forecast above this depth, the belief below")
    p.add_argument("--flow-spend-fraction", type=float, default=0.08, help="per-round flow spend, as a share of points")
    p.add_argument("--react-price", action="store_true",
                   help="also decide on every batch's price event, with the latest forecast")
    p.add_argument("--explore-boost-gap", type=float, default=None,
                   help="at this gap or more, every decision takes a random count in --explore-boost-kmin..--explore-kmax")
    p.add_argument("--explore-boost-kmin", type=int, default=5)
    p.add_argument("--explore-cheap-eps", type=float, default=None,
                   help="exploration probability for quotes under --min-cost (with --explore-wide)")
    p.add_argument("--mid-gap", type=float, help="forecast minus quote at which to buy --mid-size shares (below --big-gap)")
    p.add_argument("--mid-size", type=int, help="shares to buy on a middling mispricing")
    p.add_argument("--max-rate", type=int, default=8, help="buys per second, at most (the server allows 10)")
    p.add_argument("--fade-min-price", type=float, default=0.0, help="fade only if the crowd's side is now at least this price")
    p.add_argument("--fade-spend-fraction", type=float, help="fade cap per round as a fraction of points (overrides --fade-max-spend)")
    p.set_defaults(fn=cmd_trade)

    p = sub.add_parser("ping", help="measure the warm round trip to the game server")
    p.add_argument("-n", type=int, default=20)
    p.set_defaults(fn=cmd_ping)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
