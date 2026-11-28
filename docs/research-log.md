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
