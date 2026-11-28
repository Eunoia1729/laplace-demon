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

    files = logger.raw_files(Path(a.data) / "raw")
    built = list(rounds.assemble(logger.read_raw(files)))
    n = rounds.save(built, Path(a.data) / "rounds.jsonl")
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

    real = logged_stats(rounds.load(Path(a.data) / "rounds.jsonl"))
    if len(real) < 20:
        print(f"only {len(real)} usable rounds; log more before fitting")
        return
    bank = RoundBank.load(a.bank)
    pop, d = fit_population(real, bank, iters=a.iters, seed=a.seed, progress=_progress("fitting"))
    Path(a.out).write_text(json.dumps(pop.describe(), indent=2))
    print(f"distance {d:.2f}; population saved to {a.out}:\n{json.dumps(pop.describe(), indent=2)}")


def cmd_eval(a):
    from demon.opponents import InformedTrader, Population
    from demon.sim import RoundBank, evaluate

    bank = RoundBank.load(a.bank)
    pop = Population.from_vector(list(json.loads(Path(a.population).read_text()).values())) if a.population else Population()
    hero = lambda: InformedTrader(edge=a.edge, belief_noise=0.0, latency=a.latency, burst=a.burst)  # noqa: E731
    print(json.dumps(evaluate(hero, bank, pop, n=a.n, seed=a.seed, budget=a.budget), indent=2))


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
    sub.add_parser("rounds", help="assemble raw events into data/rounds.jsonl").set_defaults(fn=cmd_rounds)
    sub.add_parser("stats", help="summarise logged rounds").set_defaults(fn=cmd_stats)

    p = sub.add_parser("bank", help="build a bank of drops for simulation")
    p.add_argument("-n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--from-logged", action="store_true", help="use logged real paths instead of simulated ones")
    p.add_argument("--out", default="data/bank.npz")
    p.set_defaults(fn=cmd_bank)

    p = sub.add_parser("fit", help="fit the opponent population to logged order flow")
    p.add_argument("--bank", default="data/bank.npz")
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

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
