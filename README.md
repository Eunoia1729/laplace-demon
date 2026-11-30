# laplace-demon

> *An intellect which at a certain moment would know all forces that set nature in motion, and all positions of all items of which nature is composed… for such an intellect nothing would be uncertain.* (Laplace, 1814)

A trading bot for [bouncemarket](https://bouncemarket.minhanhday.com/), the browser game from
[Show HN](https://news.ycombinator.com/item?id=50667726) where a ball falls through a board of pins
and everyone trades Left/Right shares on where it'll land. It plays as **EunoiaBot**.

Laplace's demon could predict the ball exactly. This one can't: the server nudges the ball by a
tiny secret angle at every pin bounce, so the outcome is genuinely random until late in the drop.
What you *can* compute is the probability, and the game's market is often slow to price it in.
That gap is the whole strategy.

<p align="center">
  <img src="docs/img/game-2026-11-30-0816.png" width="760" alt="bouncemarket as EunoiaBot sees it: the ball mid-drop, the market at 99% right, EunoiaBot holding 2 Right shares, its best-round card, and the leaderboard with eunoiabot at rank 692">
</p>

<p align="center"><sub>The game as EunoiaBot sees it, 30 Nov 2026, 08:16. It holds 2 Right shares mid-drop;
its row is highlighted on the overall leaderboard (rank 692 of the players with points).</sub></p>

## How it works

1. **Log** the game's public event stream and turn it into rounds (path, every quote, outcome).
2. **Track** the ball with a particle filter from the first frame, and roll the particles forward
   with random nudges to get P(left) at every moment.
3. **Simulate** the market: the LMSR market maker, the server's house traders, and a population of
   bots and humans fitted to the logged order flow.
4. **Train** a policy in that simulator, test it on drops it hasn't seen, then **trade** live.

```
src/demon/
  logger.py     records the SSE stream to hourly JSONL files
  rounds.py     raw events -> rounds, with net order flow recovered from the quotes
  board.py      board geometry (matches GET /board)
  physics.py    vectorised physics engine, Monte Carlo beliefs, the particle-filter tracker
  fast.py       numba versions of the hot loops, for live use (~14 ms per belief)
  market.py     LMSR pricing (b = 7) and quote inversion
  opponents.py  house traders, informed bots, snipers, noise and momentum traders
  sim.py        round bank, frame-accurate market sim, backtests, population fitting, gym-style env
  policy.py     small MLP policy trained with evolution strategies
  live.py       the live trader
  cli.py        the `demon` command
```

## Usage

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'

demon log                         # record the stream (Ctrl-C to stop)
demon rounds && demon stats       # build rounds, see market calibration and top-10 P&L

demon bank --from-logged -n 800   # track real logged drops -> data/bank_logged.npz
demon fit --bank data/bank_logged.npz --out data/population_logged.json
demon train --latency 12          # ES policy, tested on held-out drops + their mirror images
demon eval --bank data/bank_logged.npz --population data/population_logged.json --edge 0.15

demon trade --dry-run --rounds 5  # decide without buying
demon trade --name EunoiaBot --policy data/policy.npy
pytest
```

Everything under `data/` stays local and out of git. To run the bot close to the game server
(it's in Oregon), see [docs/deploy.md](docs/deploy.md).

## Results so far

From 810 rounds logged over three hours, and two live sessions.

**The model matches the game.** The physics reproduces the streamed path to the 0.1 px rounding
(the tests check it against a captured stream), every quote ever logged fits LMSR with b = 7
exactly, and betting closes 12 frames before the ball reaches the last row on every round.

**The forecast beats the market's price for most of the drop.** On real drops, tracked
beliefs have a lower Brier score than the market's price over the first 75% of the betting
window (0.140 vs 0.164 at 50–75%), tie at 75–90%, and lose slightly in the last 10%. Buying
whenever our edge beat 0.15, at the quoted prices, would have made +0.13 to +0.22 per share.

**Speed matters as much as the forecast.** In the simulator, the best simple rule makes
about +1.7 points a round at a 3-frame delay but +0.6 at the ~12 frames I get from home. The
trained policy makes +1.71 a round at 12 frames on held-out drops, against +0.84 for the best rule.

**Live, it's been humbling.** Over its first ~200 live rounds EunoiaBot went 10.00 → 22.98 →
7.64. The forecast still beats the market's price live, but my buys land about 0.6 s after the
decision (it behaves like a 36-frame delay), and by then other bots have moved the price. Cheap
longshots were the worst: quoted 0.03, paid about twice that, won 4% of the time. After
calibrating the simulator to the live fills, skipping anything quoted under 0.15, retraining for
the real delay and sizing bets at 8% of the balance, it climbed back from 7.64 to 13.70 over 70
rounds. That's encouraging, but it's not enough rounds to prove an edge. The obvious next step
is running it next to the game server in Oregon ([docs/deploy.md](docs/deploy.md)).

<img src="docs/img/leaderboard-2026-11-30-0816.png" width="300" align="right" alt="The overall leaderboard with eunoiabot at rank 692 with 12.59 points">

To get your own picture like the one on the right, `python scripts/leaderboard_shot.py` opens the
game as the bot's account and saves the leaderboard (it only looks; it never buys).

The full story, including the ideas that didn't work, is in [docs/research-log.md](docs/research-log.md).
<br clear="right">

## What the public stream does and doesn't tell you

You get the ball path (rounded to 0.1 px, sent 48 frames ahead early and 12 late), the price and
cost at each broadcast, your own account, and the top-10 leaderboard. You don't get individual
trades or who made them. Those live only in the server's private database, so the opponent
models are fitted to aggregate order flow, which the quotes reveal exactly.

## Playing nice

It's one person's hobby server, and the points aren't money. The bot uses one account and one
stream, stays under the 10 buys/s limit, caps what it spends per round, and never resets its
points. Please keep it that way if you run it.

The game's server code is public but unlicensed, so nothing here is copied from it. Everything
is written from scratch and checked against the live game.
