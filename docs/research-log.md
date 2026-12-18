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
- **Result:** at 3 f latency, edge 0.15 is best at +1.49 ± 0.08/round. That's close to the real leaders (+1.6–1.9), a good sanity check on the twin. Profit falls steeply with latency: at edge 0.15, 6 f gives +0.91, 10 f +0.46, 14 f +0.33. Higher edge thresholds partly offset latency (edge 0.25 at 14 f: +0.46). Measured from my machine: a warm request takes a median 136 ms ≈ 8 frames, so about 10–14 frames effective once stream delivery is included. Caveats: the hero's belief here comes from the exact state (optimistic vs rounded stream positions), and seed-to-seed variation is ~±0.3 at edge 0.1.
- **Next:** (1) hosting near the server is worth roughly 3x profit; (2) measure belief from rounded positions (`RoundBank.from_logged`) to remove the exact-state optimism; (3) train an RL policy in `BounceEnv` against the fitted population and compare with edge 0.15–0.25.

## 2026-11-29: Is our belief better than the market on real drops?

- **Observation:** with beliefs from a 12-frame window fit, our forecast beat the market's price before 75% of the betting window but lost after it (Brier 0.061 vs 0.043 at 75–90%), and was underconfident late (said 0.6–0.8, ball went left 91%).
- **Hypothesis:** (a) stale beliefs (stored every 6 frames); (b) a wrong nudge size; (c) bias in the window-fitted state, which chaos amplifies over the remaining bounces; (d) a look-ahead leak on reconnect.
- **Test:** store beliefs every 2 frames; sweep nudge 0–0.005 and state-noise scale on 250 rounds; read the server's reconnect code; build a full-history particle filter (`physics.track`).
- **Result:** (a) helped a little. (b) ruled out: Brier was flat in nudge. (d) ruled out: reconnects never get more than a normal page has. (c) confirmed: a first tracker with a Gaussian observation model *lost* the ball in 46/80 rounds (it pulled particles to the centre of the 0.1px rounding box over 60 frames of free fall). Using the uniform rounding-box likelihood cut that to 18/80, and adding local re-seeding when lost gave tracked beliefs that beat the market: Brier 0.140 vs 0.164 at 50–75% of the window, a tie at 75–90%, and still slightly behind at 90–100% (0.007 vs 0.005). Buying 1 share whenever tracked edge > 0.15, at real quoted costs, would have made +0.13 to +0.22/share through 75% of the window and +0.04 at the very end.
- **Next:** reduce the remaining track losses (more particles, or jitter tied to nudge size).

## 2026-11-30: ES policy, overfitting, and the first live run

- **Observation:** an ES-trained MLP looked like +1.49/round on held-out real drops at 12 f vs +0.73 for the best edge rule, but it bought Right far more than Left.
- **Hypothesis:** a spurious side preference; the held-out set happens to lean right (45.7% left).
- **Test:** score it on mirror images of the held-out drops.
- **Result:** confirmed. Mirrored, it scored +0.28, and on average below its own untrained base. The policy is now side-symmetric by construction (one network scores "buy this side" from that side's features), it trains on drops plus mirrors, and `demon train` always tests on held-out drops plus mirrors.
- **Live (EunoiaBot, edge 0.2, burst 3, ≤3 points/round):** 8 rounds, 16 buys, all accepted. Points went 10.00 → 10.81 (+0.10/round). But fills averaged **+0.45 above the quoted cost**: from seeing a price to the server accepting the buy took 0.2–0.8 s (the first buy on a cold connection, ~0.7 s RTT), and other bots move the price within that window. The twin's 12-frame latency assumption understates real slippage.
- **Next:** measure the stream's own delivery lag; model slippage from live fills and refit; keep the sender's connection warm; trade from a host near the server.
- **Symmetric ES result (12 f, 120 generations, held-out drops + mirrors, 3000 rounds):** ES policy +1.71 ± 0.09/round, vs its untrained base +1.03 ± 0.07 and the best edge rule (0.15) +0.84 ± 0.07. The gain survives mirroring, so it isn't a side bias. Caveat: it's measured in the twin, which understates live slippage (see above). The next check is whether the policy's edge over the rule holds once slippage is calibrated from live fills.

## 2026-11-30: Live drawdown with the trained policy

- **Observation:** with the ES policy live (cap 3 points/round), the bot went 10.81 → 22.98 over 20 rounds, then slid to 12.02 over the next ~35. The slide began around a game update (a "last 60 min" leaderboard tab, lowercase names).
- **Hypothesis:** (a) the update changed the rules; (b) the forecast degraded; (c) slippage; (d) variance plus oversized bets.
- **Test:** check recent quotes against LMSR; compare live Brier and fills before and after the peak; compare stake size with Kelly.
- **Result:** (a) no: every quote still fits LMSR b=7. (b) no: on live decisions the forecast still beats the market's price through 75% of the window (Brier 0.240 vs 0.281 early, 0.114 vs 0.123 at 50–75%), and its Brier on bought sides was the same before and after the peak. (c) small this session: +0.07 paid over the quote on average (vs +0.45 in the first live run), but 4% of fills were >0.3 over, and the spend cap counted quotes, so one round lost 4.2 against a cap of 3 (now fixed). (d) most likely: bought sides had average belief 0.46 but won only 36% after the peak (53% before), about 1 s.e. on ~30 independent rounds. The policy buys underdogs at ~0.35, where Kelly stakes ~17% of the bankroll per round; 3 points on 10–20 was about twice that.
- **Next:** spend at most 8% of the balance per round (`--spend-fraction 0.08`, roughly half-Kelly) and keep the live P&L log long enough to measure the edge properly.
- **Update, 07:38:** even at 8% of the balance, the bot slid 12.33 → 7.64 over 15 rounds, with losses far above the quoted spend. **Cause:** longshot fills. In the last 8 minutes, buys quoted under 0.10 averaged 0.03 quoted vs **0.16 paid** (n=21), and every other price range paid ~0.1 over the quote. From home, by the time an order lands, the cheap side has already been bought up. The simulator doesn't reproduce this: its fills are far closer to the quote. Live trading stopped at 7.64 points.
- **Net live result so far:** 10.00 → 7.64 over roughly 130 live rounds. The forecast beats the market's price live, but execution from a ~12-frame connection gives the edge away.
- **Next:** (1) don't buy below ~0.15 quoted; (2) model fills from the live log (fill ≈ f(quote, delay, recent price change)) and retrain against it; (3) trade from a host near the server before trying again.

## 2026-11-30: Calibrating fills, and a policy for the real delay

- **Observation:** live fills cost more than the simulator predicted at 12 frames.
- **Test:** compare live fill/quote by price bucket with the simulator at 12–60 frames of latency.
- **Result:** live matches the simulator at **~36 frames** (0.6 s) below 0.6, e.g. quoted 0.21 → paid 0.32 live vs 0.30 at 36 f. Live per-share P&L over 472 buys: longshots under 0.15 lost (−0.025, won 4%), everything else was flat to slightly positive, +0.011 overall. Even at 36 f, though, the simulator says the old policy earns +0.95/round, so it still misses something; the likely culprit is adverse selection (real bots are better informed than our simulated ones when they disagree with us).
- **Retrained** at 36 f with a 0.15 minimum price: +0.77 ± 0.10/round on held-out drops + mirrors, vs its untrained base +0.17 and the best edge rule +0.25. Given the simulator's optimism, the live expectation is much lower. It's now live with the 8%-of-balance cap.
- **Hosting:** the game runs in Render's default region (Oregon). Google Cloud's always-free e2-micro in us-west1 is the cheapest close host ($0). See docs/deploy.md.

## 2026-11-30: 415 live rounds with the 36-frame policy

- **Result:** 7.64 → 16.01 (round ~110) → 9.33 at round 415: +1.69 overall, about +0.004 per round. Within noise of zero. With the longshot filter and 8% sizing the losses stayed small, but from a home connection (~0.6 s effective delay) the forecast's edge doesn't survive execution.
- **Stopped** at 9.33 points. The bot shouldn't trade live again until it runs close to the game server (Oregon, docs/deploy.md), followed by recalibrating fills there and retraining for that latency.

## 2026-11-30: Moving to Oregon

- Deployed to a free Google Cloud e2-micro in us-west1-b. Warm round trip 29 ms (1.8 frames) vs 107 ms from home: not the few ms hoped for (traffic still goes through Cloudflare), but 3.7× better. Decisions take a median 8 ms and p95 20 ms on the small CPU. The first numba call took 3.8 s, so the kernels now warm up at startup.
- Running live there with the 36-frame policy and the same guards (0.15 minimum price, 8% of the balance per round), starting from 9.33 points.
- **Next:** after an hour, compare its fills with the simulator to find the new effective latency, then retrain for it.
- **The rules changed under us.** At 03:32 UTC on 30 Nov, about an hour before the Oregon deployment, the game switched to **batch clearing**: buys are collected for 0.1 s (6 frames) and each batch clears at one price; a buy's response waits for its batch (hence ~138 ms buys even from Oregon, where a GET takes 29 ms). The simulator, the opponent fit (810 rounds, all pre-change) and both policies assume the old continuous market. The 09:00–09:30 local slide in the previous live session lines up with the change too.
- **Oregon result under the new rules:** 9.33 → 6.96 over 34 rounds. Stopped and the service disabled.
- **Next:** model batch clearing in `market`/`sim`, log a few hours under the new rules (the bot's dry-run logs the stream; buy responses now include the exact price charged), re-fit the opponents, retrain, and only then trade again.

## 2026-11-30: Retraining for batch clearing

- **Data:** 353 complete rounds played since the change (134 from the laptop, 219 logged in dry-run on the VM).
- **Opponents:** fitted with the batch-clearing simulator, distance 4.5. The market got thinner: ~1.4 informed bots and ~1.4 snipers per round, against ~3 of each before. Speed matters less inside a 0.1 s batch.
- **Forecast vs market, new rules:** tracked beliefs beat the market's price in *every* phase now: Brier 0.240 vs 0.252 (0–25%), 0.228 vs 0.234, 0.149 vs 0.174 (50–75%), 0.054 vs 0.066 (75–90%), and 0.013 vs **0.031** at 90–100%, where under continuous trading we lost (0.007 vs 0.005). Batch clearing seems to have slowed late price discovery, which is exactly where a fast, accurate forecast helps.
- **Policy:** ES at 6 frames (the VM) with a 0.15 minimum price: +1.52 ± 0.05/round on held-out drops + mirrors, vs +1.36 for the best edge rule (0.3) and +0.90 for its untrained base. The simulator has been optimistic before, so the live number is what counts.
- **Live:** deployed on the VM with the same guards (0.15 minimum, 8% of balance per round), starting from 6.96 points.
- **Live result, 100 rounds:** 6.96 → 6.07. With exact prices from the server: over 72 buys, the forecast was spot on (belief on bought sides 0.617, won 0.625), but **fills averaged 0.28 above the quote** (quoted 0.36, paid 0.63) at every price level, so profit/share was −0.007. That's crowding inside the batch: when the forecast sees a mispricing, other bots see it too, they all join the same 0.1 s batch on the same side, and the larger side pays the cost of the whole move. The price we actually get is about fair. The simulator badly underestimates this; its opponents don't pile into the same batch.
- **Stopped** at 6.07. **Next:** (1) fit the opponents to per-batch reactions (how much same-side flow follows a jump in our belief, within one batch), not quarter-level aggregates; (2) or trade only when belief beats quote + ~0.3, the measured crowding cost; (3) look for mispricings the crowd *doesn't* see, which is where the forecast's edge over the market (Brier 0.149 vs 0.174 at 50–75%) has to come from.

## 2026-11-30: Modelling the crowd

- **Observation:** live fills under batch clearing ran +0.28 over the quote; the simulator said +0.07.
- **Hypotheses:** (a) bots crowd into the same batch; (b) everyone reacts to the same chunk of path at the same time; (c) we're slower than the fastest bots.
- **Tests and results:**
  - Per-batch reaction late in the drop is *weaker* in reality than in the simulator, so (a) alone doesn't explain it.
  - Early in the drop the stream sends a chunk every 36 frames, so every view jumps together (b). Modelling that in the simulator moved its slippage only from +0.07 to +0.07–0.12.
  - Fitting the opponents to the **reaction curve** (net shares bought after a given forecast–price gap, early and late) matched the early curve closely (e.g. +7.21 real vs +6.68 sim at a gap of 0.15–0.30), but the simulated fills were still too good: the fit had made the crowd slower (8 f) than our hero (6 f).
  - Making the crowd fast (1 f) and sweeping our own latency: **at 36 frames, simulated fills are +0.23 over the quote and P&L −0.09/round, against +0.28 and about −0.01 live** (c). This is the first simulator setting that reproduces the live results. Even from Oregon we effectively trail the fastest bots by about a chunk.
- **Retrained in that simulator** (250 drops, tested on 103 held out + mirrors): ES policy **+0.150 ± 0.017/round**, trading 1.3 shares/round with a 74% win rate. Edge rules 0.1–0.2 lose (−0.23 to −0.71), edge 0.3 makes +0.11, and the untrained base (what was live) makes −0.51. The policy buys one share at a time, 75% of them in the second half of the drop, only on big gaps (belief 0.70–0.85 vs quote 0.30–0.41), where the crowd reacts least.
- **Live:** deployed on the VM with the usual guards.
- **Live, 500 rounds (Oregon, crowd-aware policy):** 5.68 → 25.09 points. With exact prices: 308 buys over 267 traded rounds; fills still +0.31 over the quote (the crowd still gets in first), but the shares it picks won 71.8% against an average price of 0.656, so +0.061/share. Per traded round (the independent unit): **+0.071 ± 0.036, t ≈ 2.0**, the first live result that's plausibly more than luck. Smaller than the simulator's +0.15/round, though; the simulator still flatters it somewhat. Growth speeds up as the balance grows, since bets are 8% of it.

## 2026-11-30: Who wins, and why our size can't grow

- **Market research** (the author's public player studies, plus our leaderboard logs). Before batch clearing, the money was in the first ~40 ms after each early broadcast: foob, fast_trades_jev and prrrrrrrrrrrrr each run up to 20 streams (the per-address limit) to be written early in the shuffled fan-out and answer in 13–25 ms. The market maker gives away ~4.8 points a round in total; the top three now make ~700–1,000 points an hour *each* (last-hour board at 09:20 UTC: foob +1,024, prrrrrrrrrrrrr +994, fast_trades_jev +728, ..., EunoiaBot +22.6 at #9). So most of their profit is other players' losses, earned with balances in the tens of thousands.
- **Crowded vs uncrowded buys (418 live buys, crowd-aware policy):** buys that paid about the quote made **+0.29/share** (n=56); buys that paid above it made +0.04 (n=362). By phase: 0–50% of the window −0.04/share (95% crowded), 50–75% +0.04, **75–100% +0.30 (62% crowded)**. By ball depth: ≥0.9 of the last pin row made +0.196 ± 0.034. Whether a naive position-based forecast agreed with ours didn't change crowding (87% either way).
- **Experiment: depth ≥ 0.75, 15% of the balance, 2 shares a decision.** 50 rounds: 35.75 → 29.03. All 41 buys paid above the quote (+0.38), won 0.56 at an average 0.76: −0.20/share. Buying 2 shares makes *us* the larger side of the batch, so we pay the excess cost of our own move on top of the crowd's. Size can't grow per batch.
- **Now:** depth ≥ 0.75 alone, back to 1 share and 8% sizing, from 29.03. Note that the 0.75 cutoff was chosen on the same data, so only new rounds count as evidence.
- **Depth gate alone, 500 rounds (1 share, 8%):** 27.65 → 53.26 points. 202 buys over 143 traded rounds: still +0.31 over the quote, but they won 83% against an average 0.70. **+0.127/share, +0.179 ± 0.052 per traded round (t = 3.5)**, against +0.061/share and t ≈ 2.0 without the gate. All of these rounds came after the cutoff was chosen, so this is out-of-sample.

## 2026-11-30: Where our time goes

- **Observation:** after reaching 126 points the bot went flat (+6 over ~775 rounds), and fills got worse: **+0.42 over the quote** on the last 300 buys, against +0.31 before.
- **Hypothesis 1: more streams would see each chunk sooner** (the top bots run up to 20). **Test:** 8 streams on our account from the VM for 2 minutes, timing every chunk on each. **Result:** no. Every stream got every chunk within a few ms of the others (one stream alone trailed the best of 8 by 3 ms median, 8 ms p90), and no stream was reliably first. The shuffled fan-out is worth ~10 ms at most, which matters to a 15 ms bot but not to us. We stay on one stream.
- **Hypothesis 2: we're slow after the chunk arrives.** **Test:** timestamps in the live logs. **Result:** yes. Decisions happen on the event that carries the chunk, but the order leaves **59 ms (median) after it arrives**. Nearly all of that is the particle filter stepping through the chunk one frame at a time from Python, ~1.3 ms a frame on the e2-micro (48 ms for a 36-frame chunk), then the belief (~9 ms). The network is fine: 33 ms round trip; buys take ~137 ms only because the server answers when the 0.1 s batch clears.
- **Change:** the filter now runs a whole chunk in one compiled call, with 500 particles instead of 2000. On 120 logged drops, 500 particles forecast as well as 2000 (Brier 0.189 vs 0.189 mid-drop, 0.069 vs 0.071 late) at a quarter of the cost: a 36-frame chunk takes 2.9 ms instead of 15 ms on the laptop. The raw stream is now written to disk after deciding, not before.
- **Live, first 115 rounds with the faster tracker:** orders leave **18 ms** after the chunk (was 59), fills are **+0.30 over the quote** on 40 buys (was +0.42), and points went 133.17 → 140.31. A small sample, but the right direction.
- **Refitting the crowd** to the last 10 hours (2,699 rounds, 600 tracked): a single 12-iteration fit looked good (distance 193) but was a lucky draw; re-scored on 1,200 simulated rounds it was *worse* than the old model (335 vs 296). A longer fit seeded from the old model, 200 rounds per candidate, came out at 263: more noise traders (0.3 → 2.1 a round) and bigger sniper bursts (3 → 4).
- **Retraining** against that crowd, with the depth gate now part of the policy so training matches live: on 200 held-out drops + mirrors the new policy makes +0.078 ± 0.013/round, the live one +0.081 ± 0.015. No gain, so the live policy stays. It holds up against the busier crowd, which is the useful part.

## 2026-12-01: Which batch we land in, and why size should now pay

- **Observation:** after the speed fix, orders leave 19 ms after a chunk arrives. Is that fast enough to be in the same batch as the fast bots?
- **Test:** the stream's `price` event comes once per trading batch, with its frame and new costs. Matched each of 234 live buys (since 21:46 UTC) to the batch it cleared in.
- **Result:** **85% of our buys land in the first trading batch after the chunk**, with the fast bots. In those batches the price goes from 0.41 to 0.91 on average and everyone on that side pays the batch's average, 0.71 for us. The +0.3 "premium" is the crowd's shared price, not lateness. Cutting more milliseconds won't change it.
- **Size counterfactual:** rebuilt each batch from the quotes either side of it (LMSR inversion + the batch-clearing rule; 64% of buys reproduce our paid price within 0.02, and only those are used), then re-cleared it with extra shares of ours. The crowd alongside us is large (median 22 shares, p90 34), so our extra shares barely move the average:

  | crowd in our batch | buys | won | 1 share | 2 | 3 | 5 |
  |---|---|---|---|---|---|---|
  | 0–2 shares | 6 | 50% | −2.2 | −4.4 | −6.7 | −11.7 |
  | 3–9 | 11 | 82% | +2.7 | +5.1 | +7.1 | +10.5 |
  | 10+ | 117 | 85% | +15.5 | +28.8 | +40.3 | +57.9 |

- **Why the earlier 2-share test lost:** the sender sent shares one at a time, and the server answers only when the batch clears, so share 2 always went into the *next* batch, usually alone, paying its own move. Fix: one warm connection per share, all sent at once.
- **Next:** live test with 3 shares per buy sent in parallel and the per-round cap raised from 3 to 8 points (8% of balance and the 30-point floor unchanged). Check that a decision's shares all clear at one price.
- **Live, 3 shares in parallel, 771 rounds:** 180.45 → 228.16. 743 shares won 75% at an average 0.689, +0.064/share: about 1.4× the 1-share profit per round, not the 2.6× the counterfactual promised. The counterfactual is optimistic: replaying the same hours through it at the live settings predicts +88 against +47.7 real, so it underprices our fills by ~0.06 a share (it can't see the other side's flow).

## 2026-12-01: Trading earlier in the drop doesn't pay

- **Hypothesis:** now that our buys land in the crowd's batch, the early phase (cut by the depth gate) might be profitable.
- **Test:** replayed 3.5 hours of recorded stream through the live trader (dry run) at gates 0.75, 0.5 and none, plus edge rules 0.2/0.3/0.4 with no gate; priced each buy by re-clearing its batch with our shares, less the 0.06 a share the method is known to flatter us by.
- **Result:** there's little to take early. With no gate the policy adds only 29 decisions below depth 0.6 (≈ +6) and 49 at 0.6–0.75 (≈ +12, within noise). Edge rules find more early trades but they're worth ~0 (edge 0.2: +15 ± 13 below 0.6) and *lose* at 0.6–0.75 (−21 and −10). Early mispricings are rare and the fast bots price them first.
- **Kept the 0.75 gate.** The ceiling for what the public stream lets us see looks like ~20–40 points an hour; the hourly top 5 needs ~70–280.
- **Next:** 5 shares a decision instead of 3 (from 262.25 points). The sender now skips a share that would break the rate limit instead of delaying it into a later batch alone.

## 2026-12-01: Fading crowded batches, live

- **Hypothesis:** batches where the crowd buys 10+ shares overshoot (on 4 h of stream, the bought side won 54–73% against post-batch prices of 0.64–0.88), so buying the other side right after should pay; the replay, pricing our order into the next batch with everyone else's flow, said +0.10 to +0.14 a share.
- **Live:** 38 one-share fades on EunoiaBot made −0.008/share; on EunoiaLab, 171 shares (5 per fade, crowd's side ≥ 0.6) made **−0.041/share**. (A first EunoiaLab run was void: a bug sent each fade's shares one at a time into later batches.)
- **Why:** we do get into the very next batch (39 of 43 fades), but so does a crowd of other faders. The reversal batch overshoots the other way (e.g. 0.28 → 0.62 for our side, which then drifts back to 0.48), and we pay its average. Whatever overshoot exists is already being taken at a fair price.
- **Lesson:** the replay overstated the main strategy by ~0.06/share and the fade by ~0.15. Offline screens need an edge bigger than that to mean anything.
- **Next:** EunoiaLab runs the proven main strategy with aggressive sizing as a baseline (docs/lab.md), and new ideas go on top one at a time.

## Profit by gap, finer bins (2026-12-01)

Over EunoiaBot's last 2,497 decisions (about 2 shares each), profit per share by gap (forecast minus quote) is: 0.3–0.4 +0.030 ± 0.012, 0.4–0.5 +0.076 ± 0.018, 0.5–0.6 +0.170, 0.6–0.7 +0.182, 0.7+ +0.224. The jump is at 0.5, but 0.4–0.5 still pays. EunoiaLab's E5 (10 shares at gap ≥ 0.5) paid +0.145/share against EunoiaBot's +0.183 at 3 shares over the same rounds, so 10 shares cost about 0.04/share in extra price. E6 tests 10 shares from gap 0.4.

## Waiting a batch, and the big gaps we skip (2026-12-01)

Two offline checks over EunoiaBot's and EunoiaLab's decisions since about 07:00 UTC, with the price events from the raw stream.

**Waiting for the crowd's batch to clear doesn't pay.** Our side costs 0.87 right after the batch we buy in, 0.78 after the next one and 0.75–0.84 after that, against our average fill of 0.70 and a win rate of 0.73 (gaps under 0.5) or 0.80 (gaps of 0.5 and up). Buying in the crowd's batch is still the cheapest way in; the reversion after it never gets back below our fill.

**We skip a quarter of the big gaps.** Taking, per round, the first chunk where our side's forecast beats its quote by 0.5 or more (377 rounds): the policy bought 282, declined 33 that cost 0.15 or more, and the 0.15 floor blocked 62 longshots. With the fill estimated as quote + 0.68 × (post-batch cost − quote) (the ratio our own fills show), those skipped ones are worth more, not less: declined +0.26/share (won 97%), longshots +0.31 (won 76%, quote 0.08), against +0.16 for the ones we took. Gaps of 0.3–0.5 at quotes under 0.15 are a loser (−0.22, won 17%), so the 0.15 floor is right for small gaps and wrong for big ones. EunoiaLab's E9 now buys 10 shares on every gap of 0.5 or more.

## EunoiaBot takes the 10-share big-gap buys (2026-12-01 21:54 UTC)

Promoted from EunoiaLab (E5, E7): EunoiaBot now buys 10 shares when its forecast beats the quote by 0.5 or more, 3 otherwise (`--big-gap 0.5 --big-size 10 --max-rate 10`, and `--max-spend 15` so 10 shares at ~0.7 fit in a round). On EunoiaLab, 10 shares at those gaps made the same per share as EunoiaBot's 3 (+0.15), so about 1.5 points a decision instead of 0.5; at ~26 such decisions per 300 rounds that should add ~+0.7 points per 10 rounds. EunoiaLab moved to big gaps at depth 0.5–0.75 only, so the two accounts no longer buy in the same batches.

First 345 rounds after the promotion (to 2026-12-02 ~23:10 UTC): EunoiaBot +87.1 points, P10 +2.52 ± 0.53 (about +1.2 before), +0.167/share over 522 shares; 10-share buys at gap ≥ 0.5 made +0.15 to +0.17/share, same as at 3. Hourly #4 (67.7), overall #30 at 758 points.

## The opening bet (2026-12-02)

Betting opens at frame 0 of the drop with the price at 0.50 (cost 0.52), and the first chunk already carries 49 positions. Over 11,680 rounds of EunoiaBot's logs, the forecast on that first chunk (frame ≤ 6) is close to calibrated while the cost is still 0.52:

| forecast | rounds | won | won − 0.52 |
|---|---|---|---|
| 0.55–0.60 | 3,521 | 0.553 | +0.03 |
| 0.60–0.65 | 2,200 | 0.576 | +0.06 |
| 0.65–0.70 | 703 | 0.646 | +0.12 |
| 0.70–0.80 | 324 | 0.704 | +0.18 |
| 0.80–0.90 | 48 | 0.771 | +0.24 |

By frame 60 the cost has caught up (0.70–0.80 forecasts face 0.63), so the edge lives in the first batch or two. In LMSR with b = 7 our own shares move the price a lot, so the bet is sized Kelly-style: buy until the standing price reaches the (shrunk) forecast. EunoiaLab's E11 tests it; the first shares filled at 0.52, one at 0.69, so others trade the opening too.

EunoiaBot added the opening bet with E11's sizing (`--early-frames 6`, shrink 0.85, margin 0.03) on 2026-12-02 ~03:05 UTC. E12's fuller sizing lost (−0.057/bet over 98 bets): when several shares go out at once, the fastest one gets the 0.52 opening price and the rest land in the next batch at ~0.67.
First 340 rounds with the opening bet on EunoiaBot: +117.8 points, P10 +3.47 ± 0.66. Opening bets: 98, 207 shares, won 60%, fill 0.566, +12.9 (+0.13/bet ± 0.12, about half of EunoiaLab's E11 rate; 60% won against 66% there). Main strategy +105.0 at +0.18/share. 1,118.6 points, hourly #4 (96.1), overall #28.

E15 (recalibrated forecast, mid-drop, gap ≥ 0.2): 300 rounds, 31 shares at +0.140/share, matching the offline +0.132. The edge is real, but blending the belief with the price shrinks gaps, so it fires about once per 10 rounds (P10 +0.15). E17 tries gap ≥ 0.1 with 2 shares for volume.

E16 (cheap side, quote 0.02–0.15, gap ≥ 0.3, depth ≥ 0.9): 28 shares at +0.345/share, P10 +0.32. Fills cost only 0.01–0.07 above the quote: the crowd doesn't trade longshots this late, so this is the first edge we've found without a batch premium. It doesn't overlap EunoiaBot (min cost 0.15). E18 scales it to 3 shares at gap ≥ 0.2.

E17 (recalibrated forecast, gap ≥ 0.1, 2 shares, depth 0.25–0.75): 300 rounds, 366 shares at +0.086/share, +31.4 points, P10 +1.05 ± 0.38. Lowering the gap cut the per-share edge (0.14 → 0.09) but multiplied volume 12×. It's the first strategy that profits in the mid-drop window EunoiaBot avoids. E19 tests 3 shares.

EunoiaBot added E17's mid-drop rule on 2026-12-02 09:40 UTC (`--ens-gap 0.1 --ens-size 2 --ens-max-spend 2`): between depths 0.25 and 0.75, where its main strategy doesn't trade, it buys 2 shares when the recalibrated forecast beats the quote by 0.1, from its own 2-point-a-round budget. At that point it had 1,530.3 points, overall #24, hourly #5. Over its last ~1,600 rounds the opening bet had faded to +0.005/share (926 shares), against +0.13/bet in its first 340 rounds.

Are we using every buying moment? Replaying the policy over 9,007 logged EunoiaBot rounds: it decides once per 6-frame batch (the clearing rate), and its internal budget never runs out early (it rarely buys before depth 0.75, so gating it inside or outside the policy gives the same 0.41 deep buys a round). Its spend cap never binds either (median 1.56 points in a traded round, max 8.9 against a cap of 15). What limits volume is the policy only buying at gaps ≥ 0.3. Batches it skips past depth 0.75 are positive but thin by the plain belief (+0.02–0.04/share at gap 0.1–0.3), and better by the recalibrated forecast: gap ≥ 0.15 comes ~0.5 times a round at +0.04–0.06/share, as good as the policy's own buys. E20 tests buying 2 shares on those.

E18 (cheap side at 3 shares, gap ≥ 0.2): 144 shares at +0.081/share, P10 +0.39 ± 0.33, last 150 rounds negative. Below a 0.6 gap these longshots are flat; E16's +0.345 on 28 shares was mostly luck. Fills were still uncrowded (premium 0.03–0.05), so the problem is the forecast near the bottom, not the crowd. Rejected.

E20 (late-window batches the policy skips, ensemble gap ≥ 0.15, 2 shares): 261 shares at +0.028/share, P10 +0.24 ± 0.32 — half the replay's +0.05 and indistinguishable from zero. Rejected. The fill model overstates edge on these marginal gaps.

EunoiaBot over the 482 rounds after adding the mid-drop rule (09:40 UTC): +78.9 points, P10 +1.64 ± 0.60. Main strategy +0.113/share (687 shares, +77.3); mid-drop rule +0.015/share (540 shares, +8.1), far below E17's +0.086 on EunoiaLab; opening bet −0.023/share (267 shares, −6.1). Since 06:00 UTC the opening bet has gone from +0.13/bet to a loss. 1,608.9 points, overall #23.

EunoiaBot dropped the opening bet on 2026-12-02 14:38 UTC (removed `--early-frames 6`) after it lost −0.023/share over 482 rounds. 1,806.7 points at the restart.

**Server buy limit (probe, 2026-12-02 22:30 UTC, EunoiaLab, scripts/limit_probe.py):** one share per /buy request, at most **10 accepted per rolling second per player**. A burst of 25 at once got 10 accepted and 15 rejected (HTTP 429, "too many buys at once, slow down."). 30 buys paced at 25/s got the first 10 within 0.44 s, then rejections until ~1.0 s after the first, then 7 more. No per-batch, per-round or holdings cap showed up. So one account can buy ~10 shares a second, ~100 in a drop. The 10-share burst cost 0.42 → 0.54 as our own shares moved the price.

**Offline RL on recorded drops (2026-12-03).** 9,007 EunoiaBot drops → 106,222 batch moments from depth 0.25 (about 12 per drop). Action: 0–6 shares on the side the recalibrated forecast favours. Reward: shares × (won − average fill), where the fill is the crowd-adjusted price plus our own LMSR impact. Two fill models: base (0.68 of the crowd's move) and pessimistic (all of it, 1.5× our impact). Train on the first 70% of drops, test on the last 30% (2,703).
- **The fill model is miscalibrated in a way that matters.** For 2 shares it predicts −0.005/share on E17's slice (live +0.086) and +0.065 on E20's (live +0.028), so it ranks mid against late the wrong way round. Any policy learned in this replay learns the fill model's errors.
- **GRPO** (numpy, groups of 8 sampled share counts per moment, PPO clipping, entropy bonus). The standard version (advantage divided by the group's standard deviation) collapsed to buying ~5 shares everywhere (−28.5 P10). Dividing by the spread rescales a winning group (gain 1 − price per share) and a losing group (loss = price per share) to the same size, so only the win rate is left, and that is above 50% on our chosen side. Without the division (Dr. GRPO) it learns sensibly.
- **Test results (P10 under base / pessimistic fills):** E17 rule +0.34 / −0.65; late gap ≥ 0.3 at 3 shares +1.45 / −0.18; direct regression trained on base +4.71 / −0.82; GRPO trained on base +4.47 / −0.54 (10 shares a drop); GRPO trained on pessimistic +1.44 / +0.38 (2.4 shares a drop, the only policy positive under both). Both GRPO policies buy mostly at depth ≥ 0.9, where the fill model was most optimistic against live. Not deployed: waiting for E21's exploration data (random share counts with logged probabilities) to fit fills per share count and context, then retrain and score against the exploration log.

**E21, exploration (2026-12-03 09:00–18:50 UTC, 2,702 rounds).** At each batch from depth 0.25 where the recalibrated forecast beat the quote by ≥ 0.05, EunoiaLab bought k shares, with k = 0 (probability 0.7) or uniform on 1–5, and logged k and its probability. 15,131 decisions, 4,537 with k > 0, 9,981 shares, +200 points (+0.020/share; the account went 434.7 → 632.6). Since k was random, the cells compare fairly:
- Fill premium over the quote rises with our own size: +0.075 (1 share), +0.084, +0.100, +0.122, +0.143 (5 shares), about +0.017 per extra share.
- Per decision: k = 1 +0.055, 2 +0.026, 3 +0.141, 4 +0.114, 5 −0.106. Best around 3.
- By gap: below 0.15 only 1 share pays (+0.03 to +0.09); 0.2–0.3 is best at 3 (+0.32); ≥ 0.3 gives +0.44 to +0.54 for 3–5 shares. Depth ≥ 0.9 is the best window (3 shares +0.19).
- **Report bug found on the way:** scripts/lab_report.py took round outcomes from only the last 4 hourly raw files, so buys older than 4 hours were scored against the wrong round (E21 showed −818 for what was +200). Experiments E5–E20 (~75 min each) and the opening-bet decision (2-hour window) were unaffected. It now takes outcomes from the journal.

**GRPO with fills fitted to E21.** Premium per share = 0.125 + 0.015·(n − 1) + 0.003·depth − 0.177·quote + 0.488·gap (residual sd 0.073). The replay now gives +0.046/share mid-drop and +0.073 late for 2 shares. Retrained GRPO and scored each policy by IPS on E21's logged decisions (no fill model needed) and by replay on the 2,703 test drops (P10 on eligible moments): k = 1 always +2.4 / +2.1; E17 rule −0.0 / +0.8; gap ladder (1 at gap ≥ 0.1, 3 at ≥ 0.2, 4 at ≥ 0.3) +2.8 / +3.2; GRPO as a lookup table +5.1 ± 1.1 / +4.6 ± 0.6; full GRPO network (replay only) +5.7. Learned table, depth rows 0.25/0.5/0.75/0.9, gap columns 0.05/0.1/0.15/0.2/0.3: (0 1 1 5 5), (1 1 3 5 5), (1 3 3 5 5), (1 3 3 5 5). Capped at 4 because E21 had 5 shares falling off at gap 0.2–0.3. Live test: E22.

**E22, learned sizing live (2026-12-03 18:57–22:40 UTC, 1,003 rounds).** GRPO's table capped at 4: P10 +4.05 ± 0.65, +406.2 points, 7,829 shares at +0.052/share. The offline estimates (IPS +5.1, replay +4.6) held up. EunoiaBot over the same 1,005 rounds: +3.06 ± 0.42 (+307.3). The difference is about 1.3 standard errors: suggestive, and the first time a lab strategy has beaten EunoiaBot head to head. E23 (uncapped, 5 shares at gap ≥ 0.2) follows.

**Depth cutoff sweep.** Trading depths below 0.30 with the learned table (first row: 1 share at gap 0.1–0.2, 4 at ≥ 0.2) adds +0.029 ± 0.012 P10 from a cutoff of 0–10%, +0.021 at 15%, +0.018 at 20%, +0.009 at 25%. One share on every gap ≥ 0.05 adds nothing. Early gaps are rare (~0.16 a round below 25%) and small (~0.08), so the gain is tiny, but the table handles every depth, so it now runs without a cutoff (frames 0–6 skipped). Live: E24.

**Depth cutoff, fine analysis (1% bins, 9,007 drops, bootstrap over drops).** With the learned table there are no trades below depth 0.06: the first row only buys at gap ≥ 0.1, and gaps that big don't appear that early. Value of a cutoff c (P10 from trades below 0.30): 0.00–0.06 +0.0286, 0.07 +0.0308 (the best point estimate, one bin of 0.6 trades per 1,000 drops), 0.10 +0.0278, 0.15 +0.0214, 0.20 +0.0185, 0.25 +0.0093. Bootstrap best cutoff: median 0.07, 90% interval 0.07–0.16. Using 0 instead of 0.07 costs 0.002 P10 (about 1 point per 5,000 rounds), within noise, so no cutoff is kept (one parameter fewer). A live A/B can't separate these: they differ by under one trade per 1,000 drops.

**Audit of EunoiaBot's hard-coded limits, and a learning loop instead.** EunoiaBot runs on thresholds set one at a time: min quote 0.15, main strategy only past depth 0.75, 3 shares (10 at gap ≥ 0.5), a separate 2-share mid-drop rule, gap thresholds 0.1/0.3/0.5, fixed forecast-blend weights, budgets that never bind. Tested on E21's recent data:
- The recalibrated forecast is still roughly calibrated (0.65 → won 0.67, 0.75 → 0.74); it is under-confident below 0.6 (0.42 → 0.48) and refitting it improves test log-loss only from 0.5045 to 0.5005.
- A general expected-value policy, k* = argmax k·(P(win) − quote − premium(k)) over k ≤ 10, both sides, no minimum quote, gap or depth thresholds (win model: logistic on belief and price with smooth depth terms, 430,068 rows), beats the learned table in replay (+6.0 vs +4.7 P10). But the replay uses the fill model it optimises. Scored on E21's logged decisions it trails: −1.0 ± 1.3 P10 (Platt recalibration on recent data: −1.1 ± 1.3). The win model, fitted on older drops, under-predicts recent mid-range sides by 0.03–0.05.
- 10 hours of exploration (15,131 decisions, 30–300 per cell) can't separate policies about 1 P10 apart, and E21 never tried quotes under 0.15, gaps under 0.05, frames 0–6 or more than 5 shares. So the limits can't be settled once from a fixed dataset.
- Built instead: (1) the size table can come from a JSON file (`--policy-table`); (2) permanent ε-exploration (`--explore-eps`, `--explore-kmax`, `--explore-wide`): a random 0–k_max shares on a fraction ε of decisions, also outside the table's limits, every probability logged; (3) scripts/learn_policy.py estimates each cell's value for every share count by self-normalised IPS (no fill model), changes a cell only when the gain is ≥ 2 s.e. with ≥ 30 samples, reports cells outside the limits as candidates, and scores a re-learned or candidate table against the current one. On E21 it reproduces the table's +5.2 P10 and proposes no changes at 2 s.e.; capped-at-4 versus the full table: −0.09 ± 0.95.

## 2026-12-04: shadow relearning, every 6 hours

Ten hours of data can't separate tables about 1 P10 apart, but data keeps piling up, so the table is now re-learned continuously rather than picked once. `scripts/retrain.py` runs every 6 h from a systemd timer:
- **Re-learning.** learn_policy.py re-fits the table from the lab's logged exploration of the last 72 h. Each decision is weighted 0.5^(age/24 h), so the table follows a drifting market.
- **Lab promotion.** The re-learned table and any challengers in lab/challengers/ are scored against the current table on the same rounds. A winner by 2 s.e. replaces lab/policy.json, which the trader reloads at its next round.
- **EunoiaBot switch.** The lab table's per-round IPS value is paired with EunoiaBot's actual points change, matched by landing time in blocks of 20 rounds. After 3 retrains in a row ahead by 2 s.e., EunoiaBot switches to the table.
- **Later updates and rollback.** Once on the table, EunoiaBot picks up lab tables that beat its own table 3 times running. If, after 1,000 rounds, it does worse than its old rules by 2 s.e., it rolls back and the switch is barred for 48 h.

First run: the table holds (no cell clears 2 s.e.). Lab table minus EunoiaBot is +1.07 ± 0.64 P10 over 4,533 matched rounds. E24 and E25 were dropped; L1, the permanent loop with 10% exploration over 0–8 shares, follows E23.

## 2026-12-04: what the top bots do; learning loop v2; EunoiaBot on the table

- **The gap.** foob and codergautam2 gain about +3.5 points per round each, trading in 98% of rounds and up in 81–84% of them. EunoiaBot gains +0.37 per round. Between them the top two take more than the market maker's whole payout (b ln 2 ≈ 4.85 per round). By the time betting closes, the market is at about 0.99/0.01. Late in the drop our forecast beats the market (log-loss 0.38 vs 0.49 at depth 0.9–1.0), but we buy about 8 shares per round. The likely gap is late-drop volume.
- **Doubly robust estimator.** Whether the chosen side won is known for every decision, so every share count can be scored at every logged decision. A small price-premium model, plus an IPS correction for its bias, makes table comparisons on E21 about 3× tighter than plain IPS (± 0.28 vs ± 0.95 P10). This only works if the counterfactual share count is cut to what the round's spend budget allowed: a third of E21's decisions hit the cap.
- **Sequential promotion.** A challenger table is frozen and judged only on later rounds, with a normal-mixture confidence sequence (α = 0.05) checked every 30 minutes. It is promoted or dropped as soon as the evidence is decisive.
- **E23.** The full table without the 4-share cap: P10 +5.77 ± 0.60 over 1,005 rounds (E22 with the cap: +4.05 ± 0.65).
- **EunoiaBot switched (02:57 UTC).** The first v2 run paired the lab table's value with EunoiaBot's actual points over about 4,600 rounds: table ahead by +1.87 P10, confidence-sequence lower bound +0.09. EunoiaBot was switched to the table automatically (old unit in eunoiabot.service.legacy; rollback armed against its legacy P10 of 3.13 ± 0.15).
- **Incident.** An ad-hoc analysis loaded the full logs on the 1 GB VM. It froze the VM and stopped both bots from 02:21 to 02:56 UTC, until a reset. Analyses now run on copies; the retrain job bisects the logs and reads only the window.
- 04:41 UTC: the 15-point per-round cap on table buys is gone (user's call). The limit is now 8% of points at round start (about 380 for EunoiaBot), on both accounts (lab run L3). The cap had cut short 5.5% of buy decisions in E22/E23 (cap 10). The doubly robust estimator allows for that, but it held back the largest counts late in rounds where earlier buys had spent the budget.
- Why only about 4.5 buys per drop: the server sends about 25 position updates per drop (36-frame chunks early, 6-frame later). On about 12 of them our forecast favours a side at all. 7 of those have a gap under 0.05, where every share count is worth about 0. 0.8 are in frames 0–6, 0.3 have quotes under 0.15, and 4.2 can be traded. The median gap is 0.038: the market mostly agrees with our forecast, so trading opportunities, not rules, limit volume.

## 2026-12-04: a sharper forecast (stacked model), on EunoiaLab, then EunoiaBot if it wins

I replayed 1,720 logged drops (Dec 3 20:00 – Dec 4 02:00) through the live tracker and recorded the belief at k = 128, 512 and 2,048 Monte Carlo samples at every game event.
- **Sampling noise.** At k = 128 the belief carries about ±0.032 of sampling noise, comparable to the median gap (0.038). k = 512 halves it, but the cost is linear: 25 ms on the laptop at 512, 100 ms at 2,048.
- **Raw physics vs the market.** The raw belief beats the market only at depth under 0.25 (log-loss 0.652 vs 0.670) and from 0.9 down (0.093 vs 0.122). The current blend with price beats the market at every depth.
- **Stacked model.** Per depth bin, a logistic fit on logit(belief), logit(price), and the change in each since the previous event (5-fold, split by round). Log-loss improves by only 0.002–0.004, but in a 1-share simulation (real outcomes, quote + 0.12 premium) it finds 1.45 gaps of 0.15+ per round instead of 0.94: +1.85 vs +1.64 P10 at k = 128, and +2.01 at k = 512. Mid-drop the price-move weight is negative (about a third of a crowd move reverts) and the belief-move weight positive.
- **Deployment.** `--forecast stack` is live on EunoiaLab (run L4, 05:43 UTC). retrain.py pairs the lab table's per-round value with EunoiaBot's actual change from that point, switches EunoiaBot's forecast once the lab is clearly ahead (anytime-valid test), and rolls it back after 1,000 rounds if EunoiaBot's P10 is clearly below its pre-switch level.
- **Runner fix.** The runner was OOM-killed at its 200 MB cap writing L3's end-of-run reports. It now counts rounds from "landed" lines only and skips reports for superseded runs.
- 07:33 UTC: EunoiaLab now runs on a 1 h on / 2 h off cycle (run L5 = L4 + duty [60, 120]). With both accounts on the same table, 72% of EunoiaBot's buys shared a batch and side with an EunoiaLab buy, and paid 0.141 over the quote against 0.089 when alone. Part of that is selection (shared batches are the obvious ones), but the cost could reach about 2 P10. Comparing EunoiaBot's P10 in lab-on and lab-off hours will measure it directly. Learning and the forecast test now run about 3× slower.

## 2026-12-04: why the top bots are so far ahead (working theory) and reacting to price events

- **Where the leaders' money comes from.** The market maker pays at most about 4.85 points per round, but foob, codergautam2 and yuzu take about 10 per round between them, so most of their profit is other players' bad trades. Aligned with each round's payout (the leaderboard snapshot one interval earlier; correlation 0.88 with EunoiaBot's own fills), foob earns as much in rounds where our physics pointed the wrong way mid-drop (+3.48) as in easy ones (+3.52), and more where our late physics was unsure (+4.04). It is up in 84% of rounds in every bin.
- **How the two price feeds behave.** Early in the drop, ball positions come in 36-frame chunks every 0.6 s. Price events come every 0.1 s batch, and the price swings batch to batch (e.g. 0.61 → 0.19 → 0.27 → 0.24 → 0.19) as the crowd and humans pile in and overshoot. In one sample drop the winner sat at about 0.80 for 4 s before the end. The price on a game event matches the latest batch at that moment, but 56% of the time it differs from the batch price seen just before (mean |diff| 0.09).
- **What we were doing.** We decided only on game events, i.e. exactly when the whole crowd reacts to new positions, so we paid 0.12 over the quote. Late in the drop our forecast is under-confident (0.83 → right 91%, 0.94 → 96% of the time) and has 0.05–0.08 of edge per share before premium, which the premium wipes out.
- **Change.** `--react-price` (EunoiaLab run L6, 07:46 UTC) also decides on every batch's price event, with the latest belief and the stacked forecast (about 1 ms, no physics), and buys the dips between position chunks. The decision log tags each decision with `"src"` (game or price), so the premium and doubly robust value of each source can be compared. retrain.py now carries the lab's strategy flags (forecast, react-price) over to EunoiaBot once the lab is clearly ahead in the paired test.
- First 111 rounds of L6 (07:46–08:10). Price-event buys paid 0.073 over the quote, against 0.112 for game-event buys. Profit per share by source and gap: game <0.1 −0.037 (767 shares), 0.1–0.2 +0.058 (448), ≥0.2 +0.096 (367); price <0.1 −0.028 (1,141), 0.1–0.2 +0.016 (331), ≥0.2 +0.383 (54). Points change per round is exactly won − paid (regression on 860 EunoiaBot rounds, residual 0), so logged fill prices are what is charged. Small-gap price-event trades are the main drag, so the policy is now two learned tables, {"game", "price"}, re-learned separately per decision source by the doubly robust loop (08:11).

## 4 Dec, 10:25 UTC: ideas from the Show HN thread, checked against our data

The Show HN thread has comments from players and bot authors about what the top bots do. Each claim, checked on 1,720 recorded drops (game and price events), our buy logs and the live server:

- **Instant arbitrage (left + right < 1)?** No. Left plus right cost is always 1.00–1.04.
- **Hedging both sides.** Buying each side at its lowest price in the round would lock in 0.61 per pair. But each buy's expected value is P(win) − cost whatever else you hold, so a hedge only lowers variance. Our 8% budget never binds now, so lower variance buys nothing. Simple two-sided threshold rules (buy any side under θ, balanced or not) made −0.06 to +0.09 a round.
- **Latency.** The VM reaches Cloudflare's Seattle edge in 10 ms (TCP). The origin sits behind it (uvicorn). Buy round trips have a 67 ms floor (mostly waiting for the 0.1 s batch). From receiving an update to sending the order takes 27 ms (median; 11 ms of it is thinking). A player in the thread reports 21 ms round trip from a Seattle VPS. Prices barely move in the 0.1 s before a game update reaches us (mean |Δlogit| 0.016), then move in the first two batches after it (0.136, 0.168). Nobody acts on the positions before we receive them.
- **Where our premium comes from.** Fill minus quote for 1-share batches is 0.074. Our own LMSR impact is 0.014 of that; the rest (+0.060, and +0.12 for 2–3 shares) is the crowd moving the price before our batch clears.
- **Delay instead of joining the crowded batch?** No. Game-update trades at gap ≥ 0.1 make +0.076 per share filled one batch later, +0.061 two batches later, +0.043 four batches later. The first batch is best.
- **Fade or follow sharp moves (no forecast)?** Following a 0.3 s move of ≥ 1 logit loses 0.01–0.06 per share. Fading early moves makes +0.02 to +0.04.
- **Manipulation** (push the price with no news, let followers pile on, buy the other side): quiet-batch jumps of ≥ 0.4 logit (1.1 a round) partly revert within 0.3 s and nobody follows them. Fading at +0.3 s is flat (−0.004 ± 0.010). Not profitable in the current market.
- **Exact solver, buying the certain winner.** Our tracker is calibrated and sharper than the price in the middle of the drop. Above 0.995 confidence it was right 0.998–1.000 of the time. At the quote, buying the believed winner up to 0.98 would make +0.7 a round. With a one-batch-late fill it is +0.1: dips in the winner's price are bought back by others in the very next batch.
- **Volume is the gap.** Betting stays open 7.4 s per round, so the 10 buys/s limit allows about 74 shares per player per round. Net order flow is at least 86 shares a round. EunoiaBot buys about 3 shares a round at about +0.18 each. foob's roughly +3.5 a round needs near rate-limit volume at about +0.05 a share.
- **Flow taking (replay).** One share on each price event whose forecast beats the quote by g, filled at the next event's cost. Stacked forecast before half depth: +0.050/share, 4.4 shares/round at g = 0.04. Tracker belief after half depth: +0.047/share, 8.3 shares/round. Together about +0.6 a round, against EunoiaBot's ~0.6 a round now. This disagrees with L6's live small-gap price trades (−0.028/share), so it needs a live test.
- **Change.** Added `--flow-gap` (1 share per price event, stack forecast above `--flow-split` depth, belief below, own budget `--flow-spend-fraction`) and `--flow-prob` (the chance a round trades flow at all). Landed lines now carry `flow <on> <shares>`. EunoiaLab run **L7** = L6 + `--flow-gap 0.04 --flow-prob 0.5` (10:23 UTC), so flow and non-flow rounds can be compared within the same account and hours (`scripts/flow_ab.py`). The table and price-table learning carry on (the learner reads only "explore" rows). If flow rounds come out clearly ahead, flow goes to EunoiaBot.
- **11:13 UTC, more volume.** EunoiaBot now flow-trades too: `--flow-gap 0.04 --flow-prob 0.8` (unit backup ~/eunoiabot.service.preflow). The 20% of rounds without flow are its own control group. `--flow-gap` takes a list, and each flow round draws one gap from it. Lab run **L8** (flow in 80% of rounds) sweeps gap 0.01 / 0.02 / 0.04 / 0.08 to find where more volume stops paying. `scripts/flow_ab.py` reports each gap separately.
- **11:30 UTC, more than 1 share per flow decision.** Each flow decision now sizes by the LMSR rule, shrunk: buy until the price would be half-way to the forecast (`--flow-shrink 0.5`), at least 1 share and at most `--flow-max` (a list; each round draws one cap). Replay at gap 0.04 (one-batch-late fills, own price impact included): cap 1 +0.43 a round (12.7 shares), cap 3 +0.83, cap 5 +0.95 (20 shares), cap 10 +1.09 (21 shares). Unshrunk sizing buys 33–39 shares a round for less (+0.83 to +0.87). EunoiaBot: `--flow-max 5`. Lab run **L9**: gap 0.02 / 0.04 / 0.08 × cap 1 / 10.
- **12:15 UTC, flow sizing joins the doubly robust loop.** Comparing whole rounds was too slow: after 55 rounds the flow effect was anywhere from +1.8 to −1.1 a round, depending on which round a payout is credited to. Each flow decision is now a logged bandit decision. With `--flow-table`, the share count comes from a third policy table, "flow" (gap columns 0.02 / 0.04 / 0.06 / 0.1 / 0.15 / 0.2 / 0.3, quotes 0.03–0.97). With probability `--flow-eps`, a decision takes a random 0..`--flow-kmax` instead. Every decision at gap ≥ 0.02 is logged (k = 0 included) as `kind: explore, src: flow`. Flow buys keep their own kind, so the learner matches them only to flow decisions. The premium model gets a flow indicator (flow buys land in quiet batches). retrain.py re-learns the flow table with the others. The lab's strategy flags now include `--flow-table`, so a clear lab win in the paired test moves EunoiaBot to the learned flow table, with the usual rollback. Lab run **L10**: `--flow-gap 0.02 --flow-prob 1 --flow-table --flow-eps 0.3 --flow-kmax 10`, starting table [1,1,1,1,2,3,4] in every depth row. EunoiaBot keeps its rule-based flow (gap 0.04, up to 5 shares, 80% of rounds).

## 5 Dec, 12:30 UTC: retrain job was running out of memory
- Since flow learning started (L10 logs about 29k flow decisions in 17 h), retrain.py has been killed for running out of memory at its 250 MB cap on most runs. It also read EunoiaBot's whole journal unfiltered for the paired test. Few runs finished, so the forecast test sat at 54 blocks from 23:43 to 04:45.
- **Fix.** journalctl now filters to landed lines itself (`-g " landed "`). The data window is down from 72 h to 24 h, matching the 24 h half-life. The job is capped at 40% CPU so it cannot slow the traders. A manual run took 207 s and finished. The forecast test then had 94 blocks, with the lab at −6.4 P10 against EunoiaBot (confidence bounds −15.0 to +2.2). Side effect: a test older than 24 h now sees only its last 24 h of lab data.
- **L10 so far (1,635 rounds, doubly robust).** No flow-table cell has changed yet: best-k gains are +0.01 to +0.37 per decision, all within 1.5 s.e. The flow table as it stands is worth about the same as no flow at all (no flow minus current +0.2 ± 0.6 P10). Uniform larger counts lose: 3 everywhere −7.3 ± 4.1 P10, 6 everywhere −33.7 ± 8.2. A count growing with the gap (0,0,1,3,5,6,8) is +2.9 ± 4.2. The lab lost 459 points over these rounds, much of it exploration (random 0..10 counts at gaps from 0.02). Only 54% of flow shares were filled, because flow, exploration and table buys share the 10 buys/s limit.

## 5 Dec, 09:00 UTC: EunoiaBot's live flow trades, realized profit per share
5,354 rounds since the 5-share flow change (4 Dec 11:20). Each buy is scored against the landed side.
- Table (explore-kind) buys: 40,036 shares, +0.072/share (+0.54 a round). Flow buys: 67,687 shares, +0.029/share (+0.37 a round).
- Flow by gap: < 0.06 −0.001 ± 0.004 (17,299 shares); 0.06–0.1 +0.016; 0.1–0.2 +0.043; ≥ 0.2 +0.088 ± 0.005. By quote: < 0.15 +0.070 (9,489 shares); > 0.85 −0.010. By depth: < 0.5 +0.022; ≥ 0.5 +0.033.
- Our own rate limit dropped 22,000 shares (16,019 flow, 6,028 table), so zero-edge flow shares were taking slots from table buys worth +0.07.
- **Change (09:00).** EunoiaBot now runs `--flow-gap 0.06 --flow-rate 6`: no flow in the zero-edge band, and flow sends at most 6 shares a second (counting everything sent or queued), leaving the rest of the 10/s limit to table buys. Unit backup: ~/eunoiabot.service.pregap06.

## 5 Dec 20:15 UTC: EunoiaLab stopped

EunoiaLab was down to 65 points, close to the 30-point floor, and I stopped it on request. The lab runner had been killed by the OOM killer at 19:02, so the lab traded nonstop with the L10 flow-table exploration (eps 0.3, k up to 10) instead of on its duty cycle. The runner is not restarted. Flow-table exploration at these sizes loses money; any further lab run needs a smaller kmax and a runner that survives memory pressure.

## 5 Dec 20:12 UTC: EunoiaBot back to flow gap 0.04

Flow gap 0.06 with a cap of 6 flow buys per second made about 118 points an hour over 11 hours, against about 238 an hour for gap 0.04 over the 22 hours before it. Per-share profit went up, but the lost volume cost more than it saved. EunoiaBot is back on the gap 0.04 unit; the gap 0.06 unit is saved as ~/eunoiabot.service.gap06.

## 5 Dec 20:35 UTC: flow cap 5 vs 10, per-round A/B on EunoiaBot

The cap of 5 flow shares per decision was a guess. With shrink 0.5 the LMSR size is under 5 almost always below gap 0.2 (1-3% of decisions), but at gap 0.2 and above it is over 5 in 39% of decisions, about 2,900 shares capped over 5,000 rounds. Those are the most profitable flow shares (+0.088 each), so EunoiaBot now draws the cap per round from {5, 10}; the landed line records it, and scripts/flow_ab.py splits by cap. Expected gain is small, about +0.03 per round, since our own price impact makes the extra shares cost more. Unit before this: ~/eunoiabot.service.pre10.

## 5 Dec 22:50 UTC: why EunoiaBot earns less, and VM upkeep

**The decline is market-wide.** Points per hour for the top bots, in 3-hour blocks:

| From (UTC) | foob | codergautam2 | martingale | EunoiaBot |
|---|---|---|---|---|
| 4 Dec 15:00 | 981 | 1,048 | 147 | 300 |
| 4 Dec 21:00 | 953 | 945 | 127 | 295 |
| 5 Dec 03:00 | 764 | 721 | 107 | 252 |
| 5 Dec 09:00 | 484 | 445 | 85 | 84 |
| 5 Dec 18:00 | 534 | 476 | 74 | 88 |

Everyone's rate roughly halved, and yuzu-on-head stopped earning on 5 Dec around 09:00. The net order flow in the market went up over the same period (about 72 shares a round on 3 Dec, 81-121 on 5 Dec), so there is more bot trading and less losing money to take from. Our profit per share fell steadily in both trade types (table buys +0.09 to +0.04, flow +0.035 to about -0.01), and our tracker's accuracy lead over the market price shrank from about 0.010-0.030 Brier to 0.001-0.014. Fill slippage and round-trip time (median 103 ms) did not change. Neither flow cap (5 or 10) nor the gap 0.06 setting caused it.

**VM upkeep.** The lab runner died at 19:02 because scripts/early_check.py loaded the whole 173 MB decision log (19 OOM kills since boot). It now streams. Old raw logs and live logs were archived to the laptop and trimmed on the VM. New in deploy/: a 1 GB swapfile, journal cap 100 MB, a daily cleanup timer (raw logs older than 2 days packed, packs kept 10 days, live logs kept 3 days), a 5-minute watchdog (EunoiaBot down or hung, points near the floor, low memory, disk, OOM kills, failed units) that writes to alerts.log and Cloud Logging, and two Cloud Monitoring alert policies (watchdog alert, VM down). The lab runner is now a proper unit that stops EunoiaLab whenever it stops; eunoialab is no longer enabled at boot.

## 6 Dec: what the top bots do that we don't

Per-round P&L from the leaderboard snapshot right after each round ends (exact: it matches our own `me` points), 3,112 rounds from 12 sampled hours on 3-5 Dec:

| Bot | Mean/round | Up in | Upset rounds* | Other rounds | Corr. with players online |
|---|---|---|---|---|---|
| foob | +2.79 | 79% | +4.20 | +2.64 | +0.12 |
| codergautam2 | +2.82 | 77% | +4.59 | +2.63 | +0.14 |
| EunoiaBot | +1.24 | 67% | -0.30 | +1.44 | +0.02 |

*Upset: the eventual winner was priced under 0.3 at mid-drop (10% of rounds).

- Regressed on the money winner-side buyers made in each stage of the drop, foob and codergautam2 earn a flat ~+2.1 a round plus more when the winner moves in the first half (stage 0.25-0.5 strongest); nothing from the last 10%. They are not late snipers.
- In upset rounds our mid-drop forecast was as wrong as the market (winner at 0.36-0.38 for both at depth 0.5-0.75). The leaders still made more in those rounds, so they hold cheap winner shares the market and we priced as losers.
- Fading price jumps with no forecast loses 0.02-0.06 a share after fills at every stage and size, so it is not plain contrarian trading.
- Players online fell from about 80 (3-4 Dec) to about 50 (5 Dec); the leaders' profit rises with it.
- Working theory: the mid-drop price is largely set by the leaders' own estimates, which are more precise than ours. They profit by correcting other players' trades by a few cents, many times a round. Our Monte Carlo belief at k = 128 has about ±0.03 of sampling noise, the size of the gaps they trade, so our small-gap trades select on our own noise (flow at gap < 0.06 earned nothing). Next: cut belief noise (fixed per-round nudge draws so the belief changes only with new positions, more samples, or a faster VM) and test small-gap trading again.

## 6 Dec: belief noise, a learned value network, and flow gap 0.2

**Small-gap flow stopped.** Over the 1,143 EunoiaBot rounds after the 20:18 rollback, flow buys lost money at every gap under 0.2 (< 0.06: -85 points over 4,167 shares; 0.06-0.1: -47; 0.1-0.2: -67) and made +46 at 0.2 and up. Table buys made +0.048 a share. Per the rule "stop what loses over 100+ rounds", EunoiaBot now runs `--flow-gap 0.2` (unit before: ~/eunoiabot.service.pregap20).

**How noisy is the belief?** Replaying 150 recorded drops (3,872 betting updates) through the live tracker: two calls on the same state differ by 0.030 (sd per call), from resampling 128 of 500 particles and fresh nudges. Fixing the draws per round barely helps (0.030 to 0.030 against a 2,000-rollout reference), because the particles change between updates. Rolling out all 500 particles with their weights cuts it to 0.019 (depth 0.9+: 0.018 to 0.009) and improves Brier slightly (0.1036 to 0.1028). On the VM it costs 21 ms instead of 5 past depth 0.75, and 54 instead of 15 at 0.5-0.75, so `--belief-all-prob` uses it from depth 0.75. It first ran on half of EunoiaBot's rounds; the landed line records `belief all|k128`.

**Could a generic learned model replace the physics?** Trained an MLP on simulated drops (server physics with nudges; inputs the last 6 or 12 rounded positions, label the outcome): 2M drops, 32M samples, 4x512, GPU. On recorded live rounds it is clearly worse than the tracker at every depth (Brier 0.189 vs 0.157 at depth 0.5-0.75, 0.112 vs 0.081 at 0.75-0.9, 0.057 vs 0.029 at 0.9+; overall log-loss 0.397 vs 0.315; the market 0.317). On simulated drops it is 0.186 against 0.160 for Monte Carlo from the exact state. The outcome hangs on the ball's exact position against the pins, which the physics gets for free and a network has to learn from scratch; scaling 4x in data and size closed only a little of the gap. The physics tracker stays.

**A/Bs moved to EunoiaLab.** Experiments stay off the main account, so EunoiaBot went back to one flow cap (5) and the k = 128 belief, keeping gap 0.2 (unit before: ~/eunoiabot.service.prelabonly). EunoiaLab now runs B1: EunoiaBot's flags (same size table) plus both per-round A/Bs (`--flow-max 5,10 --belief-all-prob 0.5`), on a 60/60-minute duty cycle, for 1,500 rounds or until it falls under 25 points.

**Learning loop back on.** B1 ran 825 rounds (EunoiaLab about 65 to 178 points). It was then replaced by L11: the same strategy flags as EunoiaBot, but on the lab's own table (lab/policy.json) with 10% random share counts (0-10) and a fixed 10-point budget per round, so retrain.py's doubly robust learner gets fresh exploration data again. B1's two per-round A/Bs (belief, flow cap) carry on inside L11. It keeps the 60/60 duty cycle and runs until replaced; a broke account resets to 10 points.

**Duty cycle dropped.** The user is fine with EunoiaLab and EunoiaBot trading in the same batches, so after 280 rounds L11 was replaced by L12: the same flags, trading all the time.

## 7 Dec: an RL policy that picks the side and the size

Until now RL only sized trades: the side (and whether to trade) came from a fixed rule on the physics forecast, and a learned table chose the share count. The new `demon.rl` policy decides both. At every batch it sees 11 features (physics belief, market price, both quotes as gaps, depth, frame, price moves over about 1 and 5 batches, belief move, players online, quote spread) and picks one of 11 actions: hold, or buy 1/2/3/5/8 shares of left or right. It is a 64-64 tanh MLP with a softmax, numpy only.

**Training.** Policy gradient on expected profit, with every action's return filled in. Once a round lands, both sides' outcomes are known whatever we did, so the return of buying n shares of a side is `fill * n * (won - quote - premium(n))`. Only the premium (fill price over the quote) is modelled: a regression on 143k logged explore decisions, with fill rate 0.75. The side needs no importance weights. Training data is mirrored left-right.

**Data.** Every game event while betting was open in EunoiaBot's 4-6 Dec raw logs, joined to its logged belief (same timestamp): 266k rows, 18,489 rounds (scripts/rl_build.py).

**Held-out result** (last 20% by time, 3,790 rounds; same reward model for both):

| Policy | Per round |
|---|---|
| RL policy (greedy) | +0.58 ± 0.03 |
| Current rules (forecast + table) | +0.34 ± 0.03 |
| Difference | +0.25 ± 0.03 |

- With fills 1 cent a share worse than the model, the difference is still +0.16; with 2 cents worse, +0.08.
- The fill model checks out against real outcomes for game-event buys: within about 1 cent a share at every gap, a little optimistic below a gap of 0.03.
- The gain comes from depth 0.5 and deeper, and from bigger sizes at gaps of 0.1 and up (about 6 shares where the table buys 1-3).
- Trades at physics gaps under 0.1 add about nothing. About 2 shares a round go against the physics side, roughly break-even.

**Live.** EunoiaLab runs it as L13 (`--rl-policy lab/rl_policy.json --rl-eps 0.1 --explore-spend 15`): 10% of decisions take a uniform random action, and every decision logs its features, action and probability. A new timer, demon-rl-train (every 3 h, nice 19, 300 MB cap, one BLAS thread, about 2 s of CPU per fit), retrains on the lab's own last 72 h once it has 300 rounds. It replaces the policy only if the new one beats the current one on the held-out rounds.

**L13 live: a loss.** Over 2 hours, about 560 rounds each:

| Bot | Per round | Points |
|---|---|---|
| EunoiaLab (RL v1) | -0.28 ± 0.12 | 156 to 3, broke |
| EunoiaBot | +0.49 ± 0.10 | |

Of the -166 points on RL buys, -128 came from non-greedy actions: softmax sampling plus 10% uniform random actions, which include buying the wrong side. Fills were also worse than the model at every gap above 0.1:

| Gap | Paid over the quote (live) | Model |
|---|---|---|
| 0.15-0.2 | +0.145 | +0.106 |
| 0.2-0.3 | +0.211 | +0.148 |
| 0.3+ | +0.322 | +0.238 |

80-95% of placed shares filled live, against 75% in the fit. At gaps of 0.2 and up, the premium ate the whole edge (won minus quote +0.278, premium +0.279). Those are the batches where EunoiaBot and the crowd buy too.

**RL v2 (L14).**
- Actions: 0-10 shares a side, 21 in all.
- Trained with the premium fitted on L13's live fills: slope on gap 0.74 (was 0.52), fill rate 0.945.
- Held-out under that premium: +0.18 a round against +0.06 for the rules. It buys 1-3 shares, not 5-8.
- That premium is pessimistic for a bot trading alone: under it the rules score +0.06, while EunoiaBot really makes about +0.5.
- Live it always takes the best action. Exploration (5%) varies only the share count on the chosen side, since the side's outcome is known after the round anyway.
- The VM retrain now adds the newest 120k historical rows (lab/rl/hist.npz) to the lab's own. First run: 23 s CPU, kept v2 (new minus current -0.05 ± 0.03).

**L14 (RL v2), 1.5 h, 416 rounds.**

| | Per round | Detail |
|---|---|---|
| Greedy actions | +0.074 ± 0.067 | +31 points on 3,379 shares, +0.009 a share |
| Exploration | -0.110 | -46 points on 748 shares |
| EunoiaBot, same rounds | +0.37 ± 0.12 | |

The account broke 9 times: the fixed 15-point budget is more than the 10 points a reset gives, so it sat out reset cooldowns. L15 narrows exploration to the greedy count ± 2 (`--rl-span 2`), and budgets 30% of points per round instead of a fixed 15.

## 7 Dec: why RL trailed EunoiaBot, and an hourly test on EunoiaBot

**Breakdown over the same 512 rounds** (RL greedy +0.09 a round, EunoiaBot +0.38):

1. **Second in line.** About half of RL's shares were trades EunoiaBot made at the same moment. RL's buys went through in 96 ms against EunoiaBot's 80, so RL usually landed in the batch after EunoiaBot's. On matched fills it paid +0.05 a share more, about 0.2 a round. This is a cost of running both accounts, not of the policy.
2. **Extra trades worth nothing.** RL's trades that EunoiaBot didn't make came to -2 points on 2,207 shares.
3. **Too small at big gaps.** At gaps of 0.2 and up, RL averaged 2.6 shares to EunoiaBot's 3.6. It had been trained on L13's clash-inflated premium.
4. **Budget.** 20% of the shares RL wanted were cut by the small account's budget.

**v3.** The premium is now piecewise in gap (kinks at 0.1 and 0.2), fitted on EunoiaBot's own fills: 73k decisions, fill rate 0.915. Held-out:

| Policy | Per round |
|---|---|
| v3 (greedy) | +0.45 ± 0.02 |
| Current rules | +0.38 ± 0.03 |
| Difference | +0.07 ± 0.02 |

It buys at most 3 shares per decision.

**Hourly test on EunoiaBot** (user approved, 7 Dec 01:12 UTC, 24 h):
- Flags: `--rl-policy data/rl_policy.json --rl-alt-hours --rl-temp 0 --rl-eps 0.2 --rl-span 2`. The policy trades in odd UTC hours (no flow); the usual strategy trades in even hours. 20% of RL decisions explore the count within ±2 of the greedy one (the user's 80:20).
- The landed line records `mode rl|base`.
- scripts/rl_ab_guard.py (timer demon-rl-ab, hourly at :02) restores ~/eunoiabot.service.prerl if an RL hour loses more than 150, if points fall 400 below the start, if RL hours trail base hours by 2 s.e. (after 4 of each), or at the end.
- EunoiaLab is paused for the test (queue saved as lab/queue.jsonl.paused), so its RL trades don't land in the hours under test.

**Hourly test result (7 Dec 01:12-17:02 UTC).** The guard ended it after 8 RL hours and 8 base hours, because RL hours trailed by 32 ± 16 points an hour.

| Hours | Rounds | Per round |
|---|---|---|
| Base | 2,166 | +0.72 |
| RL, all | 2,146 | +0.61 |
| RL, greedy actions | | +0.55 (19,610 shares, +0.060 a share) |
| RL, exploration | | +0.06 (7,984 shares, +0.015 a share) |

- Base won 6 of the 8 hourly pairs.
- RL is much closer than in the lab (+0.09 vs +0.38 there), but still behind.
- Exploring up to 2 shares above the greedy count made money, so v3's cap of 3 shares a decision is too small.
- EunoiaBot is back on ~/eunoiabot.service.prerl.
- EunoiaLab resumed as L16: v3 with 20% exploration within ±3 shares, to learn the larger sizes.

**Breakdown of the hourly test by trade type.** In base hours the rule buys made +1,403 on 19,512 shares (+0.072/share) and flow trades +155 (+0.06/round). RL hours had flow switched off, so like for like it was rules +0.65/round against RL greedy +0.55. RL bought 41% more shares at +0.047/share: it decides each batch on its own and keeps buying as its own buys move the price.

## 8 Dec: calibrated GBDT, log-odds pooling, and correcting the replay

**GBDT win model.** LightGBM on the 11 RL features predicts P(left wins), trained on mirrored rows and symmetrised, with isotonic calibration on the next 20% of rounds. The policy takes the action with the highest expected profit under the premium model, less 0.03 a share (`demon.rl.GBDTPolicy`, trained by scripts/gbdt_train.py, stored as plain arrays so the VM needs no new packages; 0.8 ms a decision). On the newest 20% of EunoiaBot's rounds (3,698):

| model | log-loss | EV policy, per round | shares a round |
|---|---|---|---|
| belief alone | 0.5121 | −0.185 | 14.7 |
| logistic on the features | 0.4873 | +0.490 | 7.7 |
| GBDT + isotonic | 0.4844 | **+0.574 ± 0.030** | 6.9 |
| network policy (v3 recipe) | | +0.451 ± 0.024 | |
| rules (forecast + table) | | +0.375 ± 0.033 | |

The gain over the belief is largest deep in the drop (log-loss 0.4085 → 0.3756 past depth 0.75). EunoiaLab runs it as L17 with the usual 20% size exploration.

**Log-odds pooling** of the GBDT, the price and the belief (logistic weights on the logits, fitted on the calibration split, optionally by depth) gives the GBDT a weight of 0.92–0.94 and the price 0.04: log-loss 0.4841, but EV policy +0.56, no better. The trees already blend the two. Pooling price and belief alone: 0.4922, +0.29.

**Arbitrage check.** Over 266,424 logged moments, the two quotes never summed below 1 (min exactly 1, median 1.03). In LMSR a pair of left and right shares costs exactly 1, so there is no pure arbitrage. Buying the other side after a favourable move only cuts variance; it adds points only when that side is itself underpriced, which the policy already scores.

**Correcting the replay with GBDT.** 32,158 real RL decisions with fills (EunoiaBot's test and EunoiaLab, 54,899 shares). Two GBDT regressors (fill share and price over the quote) on side-oriented features plus shares placed, spend so far this drop and account. On the newest 30%, per placed share:

| slice | real | old replay | linear refit | GBDT-corrected |
|---|---|---|---|---|
| all | +0.019 | +0.022 | +0.023 | +0.020 |
| EunoiaBot | +0.043 | +0.028 | +0.027 | +0.044 |
| EunoiaLab | −0.001 | +0.018 | +0.020 | +0.001 |
| gap ≥ 0.2 | +0.045 | +0.068 | +0.054 | +0.048 |
| greedy only | +0.031 | +0.043 | +0.037 | +0.033 |

Squared error per decision falls from 0.038 to 0.027. The linear model can't see that EunoiaLab, trading against EunoiaBot, pays more, and it overstates big-gap buys.

Scoring the policies sequentially through each drop with the corrected costs (newest 20% of rounds):

| policy | as EunoiaBot | as EunoiaLab | shares a round |
|---|---|---|---|
| rules | +0.51 ± 0.03 | +0.01 ± 0.04 | 8.2 |
| network (v3 recipe) | +0.54 ± 0.03 | +0.10 ± 0.03 | 11.0 |
| GBDT EV, linear premium (L17) | **+0.81 ± 0.04** | **+0.26 ± 0.03** | 6.9 |

The GBDT keeps its lead under the corrected costs. Using the corrected cost models inside the policy fails, though. Unconstrained, it buys 40–87 shares a round, far outside the data; it exploits the trees' flat extrapolation. Held to the observed range (≤ 6 points a drop, ≤ 5 shares a batch), it makes +0.17 to +0.50, worse than L17, because argmax over noisy cost predictions picks the noise. The correction is a better scorer, not a better policy input. The corrected replay still puts the network slightly above the rules, while live it was the other way round, so it isn't fully unbiased; L17's margin of +0.3 over the rules is larger than that error.

**Locking in across time.** Buying one side and later the other when the two prices paid sum below 1 locks a profit, and in 78% of drops a share bought at the drop's first moment could later be matched that way (45% with a locked margin of 0.3 or more). But the second share is just a buy of the other side at its later quote, and those earned −0.004 ± 0.003/share (margin ≥ 0.1: +0.002 ± 0.003) before the premium over the quote. The locked profit is the first buy's, already earned in expectation; matching it changes the variance, not the points.

**L18: trading at volume with GBDT costs.** `GBDTPolicy` can now take its costs from two GBDT regressors fitted on real fills (scripts/fills_build.py → data/rl/fills.npz; gbdt_train.py --fills), with spend so far this drop as an input (7.7 ms a decision on the VM). The replay says it would buy ~29 shares a round on EunoiaLab, far outside the logged range, so the trees there are extrapolating; the run collects fills at that volume to refit them. L17 (linear premium) runs about 700 rounds first; a one-shot timer swaps the queue to L18 at 01:58 UTC on 8 Dec.

**L17 result (718 rounds, 7 Dec 23:21 to 8 Dec 01:58 UTC).** Greedy +0.074/round (+0.015/share), fading: +0.20 over the first 209 rounds, +0.08 over the next 299, −0.06 over the last 210. Exploration +3.4 points. Below the +0.1 bar for a EunoiaBot test.

**Learning on fresh rounds.** demon.gbm is a numpy histogram GBDT (log-loss and squared error; quantile bins, level-wise trees, Newton leaves), so the VM can retrain without lightgbm. On the set_bot split it matches LightGBM: log-loss 0.4840 vs 0.4844, EV policy +0.570 vs +0.574; on fills, test MSE 0.00449 vs 0.00445. scripts/gbdt_retrain.py retrains from EunoiaLab's rl rows of the last 72 h, EunoiaBot's rl rows and the newest 60k historical rows, weighting rows by age (half-life), and swaps the win model only if it scores at least as well as the current one on the newest 15% of rounds.

The first trial (half-life 24 h, 132k rows, 2,762 fresh EunoiaLab rounds) kept the current model: on the newest 1,378 rounds, fresh +0.425 ± 0.053/round (log-loss 0.4559) against the current +0.493 ± 0.048 (0.4520). The win model isn't stale; more data beats recency. The live fade is in execution: the replay credits L17 with about +0.49/round on these rounds, while live it made +0.07, the same gap the cost study found for EunoiaLab (real −0.001/share vs the linear model's +0.018).

So the retrain also refits L18's GBDT cost models on the latest real fills every run, whatever happens to the win model (`--costs`). Timer demon-gbdt-train, every 3 hours at :20 (half-life 72 h, margin 0.02, output lab/gbdt_cost_policy.json, which L18 hot-reloads). The neural retrain (demon-rl-train) is disabled.

## 18 Dec: why EunoiaBot stopped earning

EunoiaBot went from +6,152 points on 9 Dec (+0.94/round) to +3,803, +3,423, +1,300, +571, +372 on 10–14 Dec, −561 and −434 on 15–16 Dec, and about 0 since (38,065 on 18 Dec). Over the same days foob gained about 1,050 points an hour, con about 130 and martingale about 85, so the market still pays; the drop is ours.

**9–15 Dec: our view of the game went stale.** Game events reached the VM later and later: the delay beyond the best in each drop had a median of 2 ms on 7 Dec, 21 ms on 9 Dec, 39 ms on 11 Dec and 127 ms on 13 Dec, with p90 0.8–1.3 s and p99 2.5–3.8 s, and events came every ~230 ms instead of every 100 ms. On 15 Dec (the oldest buys still in the log) order round trips had a median of ~250 ms (p90 ~1 s, earlier ~50 ms), and fills averaged **+0.20 over the quote**: table buys lost 947 points on 37,027 shares (−0.026/share), flow trades made +254. Batch-by-batch crowd size (from price moves) stayed at 1.3–1.6 shares per batch throughout, so the crowd didn't grow; we got slower.

**From 16 Dec 00:51 UTC: the server changed.** The lag is gone (median 8 ms, p90 15 ms, events every 100 ms, round trip ~55 ms), but the stream no longer sends price events (7,200 an hour on 13 Dec, none now) and a buy's reply no longer carries its fill price (`price: null`; the buy is accepted). Fill prices can be recovered from each round's `last_won` in the "me" event: spent = shares on the winner − last_won. Over 17–18 Dec (8,712 rounds with buys, 64,408 shares): our shares won **77.8%** of the time, the average quote was 0.559, and the average fill was **0.778**: +0.219 over the quote, which takes the whole edge (P&L −0.0004/share; at the quote it would have been +14,086 points). In rounds whose buys all sat in one batch (743 rounds), the median quote was 0.550, the median fill 0.840, and the cost quoted one batch (6 frames) later was 0.910: the fill matches the price after the batch clears (mean absolute difference 0.065), not the quote. Orders now appear to clear at the batch's end price, so buying in a batch where others pile into the same side costs their whole move; being first within the batch no longer helps. Those single-batch rounds still made +0.09/share (96% wins); the rounds where the bot buys batch after batch lose it back.

The size table (data/policy.json) hasn't changed since 6 Dec: retrain.py finds "no exploration data in the window" (EunoiaBot runs with --explore-eps 0 and EunoiaLab has run RL experiments since 7 Dec). The GBDT retrain has crashed since 16 Dec on the null fill prices.

**Correction (later on 18 Dec): the server dropped batch clearing, it didn't change how batches clear.** The game's source is public (github.com/Minh-Anh/bouncemarket). Its commit 089c93e on 16 Dec 00:50 UTC reverted rules version 5 (batch clearing, 29 Nov–15 Dec) to version 4: every buy is charged the market maker's cost the moment it arrives, one after another, and there are no price messages between "game" broadcasts. Early in a drop a broadcast goes out about every 0.6 s carrying the next 48 frames of path, at a price that hasn't moved since the last one; in the last 90 frames before betting closes, one every 6 frames, 12 frames ahead. So it is a race again: the first bots to answer a broadcast buy at its stale price, and everyone after pays for their move. The game's own study (docs/player-study.md there) found the money is in the first 40 ms after a broadcast, with foob and fast_trades_jev answering ~20 ms after the server writes it. Batch clearing is why 9 Dec was our best day: it took the race away, and we won on forecasting.

A buy's reply still carries the player's round total `spent`, so each share's exact cost is the difference from the reply of the share before it (keyed by shares held, as replies come back out of order). Over 12:00–18:00 UTC on 18 Dec (12,186 shares): quote 0.560, paid 0.777, won 0.780, +0.003/share. Our reaction time, from receiving a broadcast to sending the order, had a median of 31 ms (p10 16, p90 42), on top of a ~26 ms network round trip (VM → Cloudflare SEA → Render on GCP us-west1, where the game runs; /health 26–30 ms):

| reaction | shares | slip over quote | per share |
|---|---|---|---|
| < 20 ms | 1,734 | +0.12 | **+0.097** |
| 20–40 ms | 8,652 | +0.23 | −0.008 |
| 40–80 ms | 1,784 | +0.23 | −0.035 |

The forecasts are still good; what loses is buying against a stale quote. By forecast minus the price actually paid: below −0.10, 3,494 shares, −199 points; −0.10 to 0, −44; 0 to +0.10, +98; above +0.10, 1,206 shares, +180.

**Probe chains (L19b).** Send one share; read its real cost from the reply; send the next only while the forecast beats the next share's cost (the LMSR step from the paid price) by `--probe-margin`, up to `--probe-max` a decision; a newer decision ends the chain. Offline on the same fills, the same decisions with continuation at margin 0 made +245 points against +35. With `--probe-fade`, when the probe shows the crowd pushed its side past the forecast and the other side now beats the forecast by that much, the chain switches sides once (the first share after a probe, other-side edge ≥ 0.10: +0.028/share; ≥ 0.15: +0.053). EunoiaLab runs it from 18 Dec 18:10 UTC with EunoiaBot's table, `--explore-spend 4 --probe-margin 0.03 --probe-max 10 --probe-fade 0.1 --switch-interval 0.0005`.

A LightGBM model of P(left) from the newest rounded positions (14 features, 12M simulated frames from 300k drops) is far worse than the particle filter on real broadcasts: Brier 0.135 against 0.104 (the broadcast price 0.108). The path is too chaotic to compress into a fast model of the state; a fast belief has to come from the filter's own particles.

## 18 Dec, 21:34 UTC: probe chains promoted to EunoiaBot

- L19b on EunoiaLab over 90 minutes before promotion: 140.8 → 223.7 points (+83, no resets). EunoiaBot on the old settings went 38031 → 38003 over the same span.
- EunoiaBot's unit gained `--probe-margin 0.03 --probe-max 10 --probe-fade 0.1 --switch-interval 0.0005`. Base 38004.63. The old unit is at /etc/systemd/system/eunoiabot.service.pre-probe. A guard (/usr/local/bin/probe_guard.sh, timers probe-guard-1h and probe-guard-3h) restores it if the service is down or points are more than 30 below base.
- Turned off demon-retrain, demon-gbdt-train and demon-rl-ab. The RL test ended long ago and the GBDT cost policy is unused. The size-table relearn would now score cells on probe shares only, because chain and fade fills are logged under their own kinds, so it could zero out the cells that start chains. It needs rework before it comes back.
- Fixes:
  - Explore, chain and fade buys now count toward the round's buys and spend. They used to log "bought 0", and the zero count reset `round_start_points` on every account update.
  - fills_build.py and learn_policy.py use the logged `paid` when the reply has no price.
- EunoiaLab queue, one change each from L19b, 300 rounds apiece:
  - L20a: margin 0;
  - L20b: probe-max 20;
  - L20c: explore-min-gap 0.02;
  - L20d: probe-fade 0.05;
  - then L19c, the control.
