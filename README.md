# laplace-demon

> *An intellect which at a certain moment would know all forces that set nature in motion, and all positions of all items of which nature is composed… for such an intellect nothing would be uncertain.* — Laplace, 1814

A data logger and digital twin for [bouncemarket](https://bouncemarket.minhanhday.com/), the
browser game where a ball falls through pins and players trade Left/Right shares on where it
lands ([Show HN](https://news.ycombinator.com/item?id=50667726)).

The server adds a secret random turn at every pin bounce, so no demon can know the outcome
for certain. What it *can* know is the exact probability. This repo builds that probability, and a
simulated market to test strategies against, before any of them touches the live game.

## What's here

| Layer | Module | What it does |
| --- | --- | --- |
| Logger | `demon.logger` | Records the public SSE stream losslessly (one read-only connection, never trades) into hourly JSONL files |
| Rounds | `demon.rounds` | Assembles raw events into rounds: full path, every quote, net order flow, outcome, top-10 leaderboard before/after |
| Physics twin | `demon.physics` | Vectorised NumPy engine matching the server's integrator. Monte Carlo `p_left` over the hidden nudges, from an exact state or from rounded stream positions |
| Market twin | `demon.market` | The LMSR market maker (b = 7, cent rounding, caps), plus inverting quotes back to the net share count |
| Opponent twin | `demon.opponents` | House traders (the server's counterparty rules) and parametric archetypes: informed stream-readers, high-confidence snipers, noise humans and momentum traders. Fits the population to logged flow with the cross-entropy method |
| Simulator | `demon.sim` | Round bank (pre-computed drops with belief curves), frame-accurate market simulation (latency, stream look-ahead, 10 buys/s limit, close 12 frames before the last row), backtesting, and a gym-style `BounceEnv` for RL |

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'

demon log                    # leave running; Ctrl-C to stop. Writes data/raw/
demon rounds                 # raw events -> data/rounds.jsonl
demon stats                  # calibration of market prices, top-10 P&L per round

demon bank -n 1000           # simulate 1000 drops with MC beliefs -> data/bank.npz (~2.5 min on 16 cores)
demon fit                    # fit the opponent population to your logged rounds -> data/population.json
demon eval --population data/population.json --edge 0.05   # backtest the baseline strategy
pytest
```

RL: `BounceEnv(bank, population)` has `reset()` / `step(action)` with gymnasium semantics (one
episode = one round, reward = round profit), and drops into any PPO or DQN loop.

## How faithful is the twin?

Checked against the live stream (see `tests/`):

- **Board:** default geometry is identical to `GET /board`.
- **Physics:** free fall reproduces the streamed path to the 0.1 px rounding until first contact. One-frame-ahead predictions from estimated states have a median error of 0.04 px, which is the rounding noise.
- **Market:** every logged quote is explained exactly by LMSR with b = 7.
- **Close rule:** betting closes 12 frames before the ball first crosses y = 516, on every logged round.
- **Opponents:** approximate. The public stream carries only aggregate quotes, so individual trades and their accounts are not observable. Fitted to 810 real rounds, the simulated order flow matches the real flow in each quarter of the betting window to within ~1–2 standard errors, and the best simple strategy earns about what the real top bots do. Parameters are not uniquely identified (see `docs/research-log.md`).

## Data you can and can't get

The stream gives: the ball path (rounded to 0.1 px, up to 48 frames ahead early on and 12 frames late in the drop), prices and costs at each broadcast (every 36 frames early, every 6 late), online count, your own account, and the top-10 leaderboard. Per-trade data with accounts exists only in the server's private round log.

## Etiquette

This is one person's hobby server, and the points aren't money.

- The logger opens **one** stream with a stable guest id and backs off on refusal, like the real page.
- Don't run many accounts or many streams: the server limits both per IP, for good reason.
- Anything that trades live should respect the 10 buys/s limit and stay on a single account.

The game's server source is public, but it has no license, so this repo implements everything
independently and checks it against the live stream rather than copying code.
