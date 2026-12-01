# laplace-demon

> *An intellect which at a certain moment would know all forces that set nature in motion, and all positions of all items of which nature is composed… for such an intellect nothing would be uncertain.* (Laplace, 1814)

A trading bot for [bouncemarket](https://bouncemarket.minhanhday.com/), the browser game from
[Show HN](https://news.ycombinator.com/item?id=50667726) where a ball falls through a board of pins
and everyone trades Left/Right shares on where it'll land. It plays as **EunoiaBot**.

Laplace's demon could predict the ball exactly. This one can't: the server nudges the ball by a
tiny secret angle at every pin bounce, so the outcome is genuinely random until late in the drop.
What you *can* compute is the probability, and the market is often slow to price it in. The hard
part turned out to be everything after that: getting a fair price when a crowd of other bots sees
the same thing at the same moment.

<p align="center">
  <img src="docs/img/game-2026-12-01-0319.png" width="760" alt="bouncemarket as EunoiaBot sees it: the ball halfway down the board, the market at 30% left, EunoiaBot's balance of 132.61, its best-round card, and the overall leaderboard with eunoiabot at rank 57">
</p>

<p align="center"><sub>The game as EunoiaBot sees it on 30 Nov 2026 (21:49 UTC): balance 132.61 and rank 57
on the overall leaderboard, its best so far, up from 5.68 points and rank ~700 that morning.</sub></p>

## How it works

1. **Log** the game's public event stream and turn it into rounds: the ball's path, every
   price, the order flow hidden in them, and the outcome.
2. **Track** the ball with a particle filter from the first frame, then roll the particles
   forward with fresh random nudges to get P(left) at every moment.
3. **Simulate** the market: the market maker and its batch clearing, the server's house traders,
   and a crowd of bots and humans fitted to how the real market reacts to mispricings.
4. **Train** a small policy in that simulator with evolution strategies, test it on drops it
   hasn't seen (and their mirror images), and **trade** live from a free VM next to the game.

```
src/demon/
  logger.py     records the SSE stream to hourly JSONL files
  rounds.py     raw events -> rounds, with net order flow recovered from the quotes
  board.py      board geometry (matches GET /board)
  physics.py    vectorised physics engine, Monte Carlo beliefs, the particle-filter tracker
  fast.py       numba versions of the hot loops, for live use (~8 ms per decision)
  market.py     LMSR pricing (b = 7), batch clearing, quote inversion
  opponents.py  house traders, informed bots, snipers, noise and momentum traders
  sim.py        round bank, frame-accurate market sim, backtests, population fitting
  policy.py     small MLP policy trained with evolution strategies
  live.py       the live trader
  cli.py        the `demon` command
scripts/        leaderboard screenshot
docs/           research log, deployment notes, images
```

## Usage

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'

demon log                                   # record the stream (Ctrl-C to stop)
demon rounds --since <unix time>            # build rounds (e.g. only since a rule change)
demon stats                                 # market calibration and top-10 P&L

demon bank --from-logged -n 400             # track the logged drops -> data/bank.npz
demon fit --rounds data/rounds.jsonl --bank data/bank.npz --belief-bank data/bank.npz \
          --out data/population.json        # fit the crowd, incl. its reaction to mispricings
demon train --bank data/bank.npz --population data/population.json \
            --latency 36 --min-cost 0.15    # ES policy vs edge rules on held-out drops

demon ping                                  # round trip to the game server
demon trade --dry-run --policy data/policy.npy --rounds 5
demon trade --name EunoiaBot --policy data/policy.npy --min-cost 0.15 --spend-fraction 0.08
pytest
```

Everything under `data/` stays local and out of git. [docs/deploy.md](docs/deploy.md) covers
running the bot on Google Cloud's free tier, in the same region as the game.

## Results

**The model matches the game.** The physics reproduces the streamed path to the 0.1 px rounding,
every quote ever logged fits the market maker exactly, and betting closes 12 frames before the
ball reaches the last row on every round. The tests check all of this against a captured stream.

**The forecast beats the market's price.** Under the current rules (353 drops), the tracker's
Brier score beats the market's price in every phase of the drop: 0.149 vs 0.174 halfway through,
0.013 vs 0.031 at the very end.

**Getting paid for it is the hard part.** Live, EunoiaBot pays about 0.30 more per share than the
price it saw. Early in a drop the stream sends the path in chunks every 0.6 s, everyone's bots
react to the same chunk, and since 30 Nov buys clear together every 0.1 s, so the fastest bots
move the price before a slower order lands. The first policies lost money because of this even
though their forecasts were right. The simulator only matched live results once its crowd was
fitted to how the real market reacts to mispricings and EunoiaBot was modelled as trailing the
fastest bots by about a chunk.

**Live, it now makes a small, steady profit.** The policy trained against that crowd buys rarely
(under one share a round), one share at a time, mostly in the second half of the drop and only
on big mispricings. Over its first ~650 live rounds it went from 5.68 to 34 points, about +0.07
per traded round (t ≈ 2). The live logs then showed that nearly all the profit came from buys
made once the ball was three-quarters of the way down, so the bot now only trades there. That
held up out of sample: **+0.18 per traded round (t = 3.5), 83% of buys winning**.

**Best standing so far:** rank **57** on the overall leaderboard, a peak of
**135.02 points**, and rank **6** on the last-60-minutes board. The top bots are in the
tens of thousands; they win on speed, and a forecast alone doesn't close that gap.

<img src="docs/img/leaderboard-2026-12-01-0319.png" width="280" align="right" alt="The overall leaderboard with eunoiabot at rank 57 with 132.61 points">

The full story, including everything that didn't work (an overfit policy that liked one side,
a tracker that lost the ball, a strategy that died when the rules changed mid-run), is in the
[research log](docs/research-log.md).

`python scripts/leaderboard_shot.py` takes a picture like the one on the right: it opens the
game as the bot's account and saves the leaderboard. It only looks; it never buys.
<br clear="right">

## What the public stream does and doesn't tell you

You get the ball's path (rounded to 0.1 px, sent in chunks up to 48 frames ahead early and 12
late), the price after each batch, your own account, and the top-10 leaderboard. You don't get
individual trades or who made them; those exist only in the server's private database. So the
crowd is fitted to aggregate order flow, which the prices reveal exactly.

## Playing nice

It's one person's hobby server, and the points aren't money. EunoiaBot runs the settings that
have proven themselves; a second account, **EunoiaLab**, tries new ideas first (it's how the
batch-fading experiment runs). Each uses one stream, stays under the 10 buys/s limit, caps what it
spends per round, and never resets its points. Please keep it that way if you run it.

The game's server code is public but unlicensed, so nothing here is copied from it. Everything
is written from scratch and checked against the live game.
