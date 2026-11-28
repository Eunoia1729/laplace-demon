# Research log

Entries: Observation → Hypothesis → Test → Result → Next.

## 2026-11-29: Is the game predictable from the stream?

- **Observation:** HN commenters describe exact solvers for the start position, and prices snapping to 0.99 within a frame.
- **Hypothesis:** the drop is deterministic from `start_x`, so a solver wins every round.
- **Test:** read the game's public server source and docs (randomness notes).
- **Result:** that was true until a recent update. The server now turns the velocity by a secret random angle (std 0.003 rad) at every pin bounce, seeded per round and revealed only after landing. The author's own analysis puts 95% certainty at a median of ~46 frames before close, even with perfect state knowledge. Exact solving is dead, but the *probability* is computable by Monte Carlo over nudges.
- **Next:** build the MC belief as the core signal; measure how early it beats the market price.

## 2026-11-29: What does the public stream actually reveal?

- **Observation:** each `game` event carries `first_position`, `positions`, `frame`, `prices`, `costs`.
- **Hypothesis:** per-trade data (who bought what) can be logged.
- **Test:** 25 s and 40 s captures of `/events`.
- **Result:** no. Only aggregate quotes. But quotes invert exactly to the net share count under LMSR b=7 (0 unexplained quotes), so aggregate order flow per broadcast *is* recoverable. Broadcasts are every 36 frames early and every 6 in the final stretch. Positions run 13 frames ahead early (the code says 48; observed messages carry ~36 new positions each), and 6–7 late. The top-10 leaderboard gives per-round P&L for those accounts. `foob` gained ~3.5 points/round over 3 rounds.
- **Next:** log for hours; check how much of the 36-frame early cadence hides intra-window flow.

## 2026-11-29: Can the opponent population be identified from flow?

- **Observation:** the CEM fit on synthetic data (known truth) lowers the stats distance 55 → 15.
- **Hypothesis:** the 8 flow statistics (signed and absolute flow per quarter of the window) identify the 7 population parameters.
- **Test:** fit to stats simulated from a known population.
- **Result:** partly. Total and informed flow are matched, but the parameters trade off: truth had 8 informed and 2 noise traders, the fit found 5.7 informed and 8.5 noise. Different mixes give the same aggregate curve.
- **Next:** add identifying stats. Candidates: flow regressed on (MC belief − price) gap, flow autocorrelation, and response delay after big belief moves. Also fit on top-10 leaderboard P&L, which separates winners from noise.

## 2026-11-29: First real fit (810 rounds, 3 h of logging)

- **Observation:** 810 complete rounds, 0 disconnects, 0 quotes LMSR can't explain. The market's price on the eventual winner is 0.51 / 0.57 / 0.71 / 0.91 / 0.98 across the 0–25 / 25–50 / 50–75 / 75–90 / 90–100% of the betting window. The final quarter's flow is *entirely* toward the winner: |flow| 22.43 = signed flow 22.43 shares. Top-10 P&L over the run: foob +1.88/round, fast_trades_jev +1.64, le-botty +0.92, prrrrrrrrrrrrr +0.89; everyone else in the top 10 was about flat.
- **Hypothesis:** the v0.1 archetypes (informed with fixed confidence 0.5 and burst 3, plus noise and momentum) can reproduce this.
- **Test:** CEM fit on 8 flow stats.
- **Result:** no. The best distance was 43; the model is too busy early (Q1 |flow| 6.3 vs 3.3 real) and too quiet late (Q4 19.6 vs 22.4). Letting the fit also tune the informed traders' confidence and burst made it *worse* (65): one archetype can't be both mild-early and aggressive-late. Adding a separate **sniper** archetype (acts only above a confidence threshold, buys in bursts) fixed it. Distance 2.8 in-fit, 10.6 on 800 fresh simulations, all stats within ~1–2 s.e. except Q2 toward-winner (+1.2, ~4 s.e.). Fitted: ~3.0 informed (edge 0.21, latency 2 f), ~3.1 snipers (confidence 0.94, burst 4), ~1.2 noise, ~0.2 momentum per round.
- **Next:** fix the Q2 excess; add flow-vs-belief-gap stats for identifiability.

## 2026-11-29: What does the baseline strategy earn against the fitted market?

- **Observation:** against the built-in guess population, the baseline informed strategy earns +1.9/round; against the *fitted* population, only +0.24 at the same settings (edge 0.05, latency 3 f).
- **Hypothesis:** the real market is efficient enough that only a selective, fast trader profits.
- **Test:** sweep edge and latency, 2000 rounds each, budget 10.
- **Result:** at 3 f latency, edge 0.15 is best at +1.49 ± 0.08/round. That's close to the real leaders (+1.6–1.9), a good sanity check on the twin. Profit falls steeply with latency: at edge 0.15, 6 f gives +0.91, 10 f +0.46, 14 f +0.33. Higher edge thresholds partly offset latency (edge 0.25 at 14 f: +0.46). Measured from the user's machine: a warm request takes a median 136 ms ≈ 8 frames, so about 10–14 frames effective once stream delivery is included. Caveats: the hero's belief here comes from the exact state (optimistic vs rounded stream positions), and seed-to-seed variation is ~±0.3 at edge 0.1.
- **Next:** (1) hosting near the server is worth roughly 3x profit; (2) measure belief from rounded positions (`RoundBank.from_logged`) to remove the exact-state optimism; (3) train an RL policy in `BounceEnv` against the fitted population and compare with edge 0.15–0.25.
