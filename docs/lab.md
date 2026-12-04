# EunoiaLab

A second account for trying ideas before EunoiaBot gets them. EunoiaBot runs only what has
proven itself here; EunoiaLab is allowed to lose, and resets to 10 points when it's broke.

## Goal

**Finish a 60-minute window in the top 5 of the last-60-minutes leaderboard.**

The bar moves with the hour: on 1 Dec the #5 spot needed 70–280 points, about 100 typically. At
~250 rounds an hour that's **3 to 11 points per 10 rounds**.

**Metric: P10, points gained per 10 rounds**, averaged over at least 150 rounds, with resets left
out (`scripts/lab_report.py`). Milestones:

| | P10 | about | |
|---|---|---|---|
| M1 | > 0, clearly | | the idea makes money at all |
| M2 | ≥ 1 | 25 points an hour | as good as EunoiaBot |
| M3 | ≥ 3 | 75 points an hour | top 5 in a quiet hour |
| M4 | top 5 for a full hour | | the goal |

A 10-point bankroll is the hard part: P10 of 3 means risking a large share of the balance every
round. Since a broke test account can start again at 10, EunoiaLab sizes for the most expected
profit rather than for survival, and compounds as it grows.

## Method

Hill climbing: one change at a time against the current best ("champion"), each run for 150+
rounds or until it's clearly worse. 200 rounds only pin P10 down to about ±0.45, so runs are also
compared per decision against EunoiaBot over the same rounds (`gap_check`), which is much sharper. Every run goes in the ledger below and the research log.
Ideas are screened offline first on the recorded stream where possible.

## Ledger

| # | idea | settings | rounds | P10 | verdict |
|---|---|---|---|---|---|
| E0 | fade any crowd of 10+, 1 share | `--fade-min 10 --fade-size 1` | 11 | — | replaced quickly by E1 |
| E1 | fade, crowd's side ≥ 0.6, 5 shares, 15% of balance | `--fade-min-price 0.6 --fade-size 5 --fade-spend-fraction 0.15` | 152 | −0.56 | invalid: a bug sent the 5 shares one at a time, each into a later batch (paid 0.29–0.57 on a 0.13 quote); 10.5 → 2.0 |
| E1b | E1 with the shares sent together | same | 153 | −0.46 | **the fade doesn't pay**: 171 shares at −0.04 (replay said +0.13). We land in the very next batch (39 of 43), but so do many other faders: the reversal batch pushes our side from 0.28 to 0.62 and we pay the average, 0.42 |
| E2 | EunoiaBot's proven main strategy, sized hard: 50% of balance a round | `--size 3 --spend-fraction 0.5 --max-spend 100` | 203 | **+1.51 ± 0.41** | **champion; M2 reached.** 10 → 40.7, +0.155/share, #8 on the hourly board (30.7 vs 63 for #5) |
| E3 | E2, trading from depth 0.6 instead of 0.75 | `--min-depth 0.6` | 202 | +0.39 ± 0.49 | rejected: more shares (248) but +0.03/share against E2's +0.16; 40.7 → 48.6 |
| E4 | E2 + 6 shares when forecast − quote ≥ 0.5 (EunoiaBot's live decisions: +0.18 to +0.22/share there, +0.02 at 0.3–0.4) | `--big-gap 0.5 --big-size 6` | 203 | +0.77 ± 0.46 | not better overall, but the big bets held up: 14 big-gap decisions at 5.8 shares made +0.12/share (EunoiaBot, same rounds, 3 shares: +0.10). The small-gap trades were the weak part (+0.01). Also found: running the same policy, EunoiaLab and EunoiaBot join the same batches and raise each other's price |
| E5 | 1 share on small gaps, 10 on gaps ≥ 0.5, up to 10 buys/s | `--size 1 --big-gap 0.5 --big-size 10 --max-rate 10` | 299 | **+1.44 ± 0.42** | kept (ties E2; +1.95 over the last 150 rounds); 60 → 98.75, overall #77. Big gaps: +0.145/share at 9.8 shares vs EunoiaBot's +0.183 at 3 over the same rounds, so ~1.4 points per decision against ~0.55 |
| E6 | E5, but 10 shares from gap ≥ 0.4 (EunoiaBot's history: 0.4–0.5 earns +0.076/share, n=748; 0.3–0.4 only +0.030) | `--big-gap 0.4` | 352 | +0.19 ± 0.56 | rejected: 10 shares at gap 0.4–0.5 made −0.019/share (n=17). 10 shares pay ~0.1 more over the quote than 3 (premium 0.46–0.49 vs 0.37), which eats a 0.4–0.5 edge. Gap ≥ 0.5 was also flat this hour for EunoiaLab (−0.00 to +0.03, small n) while EunoiaBot made +0.13; 98.75 → 106.31 |
| E7 | E5 again, to confirm it | `--big-gap 0.5` | 344 | **+1.39 ± 0.39** | **confirmed; champion with E5.** 106 → 156.8. Gap ≥ 0.5 at 9.9 shares: +0.155/share, same as EunoiaBot's 3 (+0.15–0.20). 1 share at 0.4–0.5: +0.187 (n=18) |
| E8 | E5 + 4 shares on gaps 0.4–0.5 (E6's 10 there cost too much in price) | `--mid-gap 0.4 --mid-size 4` | 342 | +1.33 ± 0.54 | no better; back to E5. 156.8 → 210.0 (#50 overall, hourly #6 with 47.3 vs 53 for #5). 4 shares at gap 0.40–0.45: −0.022/share (n=28; EunoiaBot +0.06 at 3), at 0.45–0.5: +0.178 (n=10) |
| E5' | E5 settings as the standing config | `--size 1 --big-gap 0.5 --big-size 10` | ~1100 | — | three runs at +1.33 to +1.44 say the size tweaks have plateaued; 210 → 263.6 |
| E9 | E5 + **override**: buy 10 on any gap ≥ 0.5 even when the policy declines or the quote is under min-cost. Mining 2,081 first gap crossings of EunoiaBot's rounds: a quarter of the ≥ 0.5 crossings were skipped, and those looked better (declined +0.26/share, quote < 0.15 +0.31, est.) than the ones taken (+0.16) | `--big-override` | 349 | +1.35 ± 0.60 | kept but small: at depth ≥ 0.75 the override found few extra trades (34 big-gap decisions vs ~26; no longshots), because the skipped ones mostly come earlier in the drop. 263.6 → 312.3, hourly #5 (37.9) at the end |
| E10 | E9 + override from depth 0.5 | `--big-min-depth 0.5` | ~130 | — | cut short: EunoiaBot took over 10-share buys at gap ≥ 0.5 (depth ≥ 0.75) on 2026-12-01 21:54 UTC, so EunoiaLab moved out of its way |
| E10b | big gaps only at depth 0.5–0.75, where EunoiaBot doesn't trade: 10 shares on gap ≥ 0.5, nothing else | `--big-min-depth 0.5 --big-max-depth 0.75` | 346 | +0.10 ± 0.12 | rejected: too rare. 5 trades in 346 rounds (+3.4 points); big gaps hardly ever open before depth 0.75. EunoiaLab stopped until the next experiment |
| E11 | **opening bet**: on the first chunk of a drop (frame ≤ 6) the market still sits at 0.52 while our forecast from the 49 positions sent with it is already calibrated (EunoiaBot's logs, 11,680 rounds: forecast 0.65–0.70 won 0.646, 0.70–0.80 won 0.704, 0.80–0.90 won 0.771). Bet once, Kelly-sized for LMSR: buy until the standing price reaches 0.5 + 0.85 × (forecast − 0.5) − 0.03 (1 share at 0.60, 4 at 0.70, 6 at 0.80), nothing else | `--min-depth 1.01 --early-frames 6` | 372 | **+0.66 ± 0.28** | **works**, with no other trading: 101 bets, 204 shares, won 66%, avg fill 0.574, +0.257/bet ± 0.101 (+25.96). Forecast 0.60–0.65: +0.15/bet at 1.5 shares; 0.65–0.70: +0.51 at 2.7. EunoiaBot never trades this early, so it can be added there without collision |
| E12 | E11 sized fuller: no shrink, no margin (3 shares at 0.62, 6 at 0.70, 10 at 0.80) | `--early-shrink 1.0 --early-margin 0.0` | 349 | −0.16 ± 0.54 | rejected: 98 bets, 346 shares, fill 0.585, −0.057/bet. At 0.60–0.65, 3 shares made +0.08/bet against E11's +0.15 with 1.5; only the first share or so gets the opening price. Partly bad luck (won 58%), but no sign that more shares pay. **E11's sizing promoted to EunoiaBot** (2026-12-02 ~03:05 UTC); EunoiaLab stopped |
| E13 | Kyle-style mid-drop: 1 share whenever forecast − quote ≥ 0.2, depth 0.2–0.75 only (EunoiaBot's dead zone), policy bypassed | `--gap-rule 0.2 --size 1 --min-depth 0.2 --big-max-depth 0.75 --max-spend 5` | 300 | +0.03 ± 0.24 | rejected: 151 shares at +0.012/share (+0.9). The plain gap in mid-drop doesn't beat the crowd's batch premium, as the research agent found offline | offline: first crossings of 0.2–0.3 at frontier 100–499 won 0.66–0.72 at quote ~0.50, but 82% land in a crowded batch |
| E14 | same band, gap ≥ 0.3, 2 shares | — | dropped | | the research agent found plain gap ≥ 0.3 in this window earns only +0.051 offline |
| E15 | research H1: **recalibrated forecast**, p* = σ(a + b·logit(belief) + c·logit(price)) by depth (belief weight 0.57–0.80, price 0.53–0.75; 10,665 rounds), 1 share at the first p* − cost ≥ 0.2, depth 0.25–0.75 | `--gap-rule 0.2 --ensemble --min-depth 0.25 --big-max-depth 0.75 --max-spend 1` | 300 | +0.15 ± 0.07 | edge holds, volume doesn't: 31 shares at +0.140/share (+4.4), matching offline; gap 0.2–0.4 bins +0.16–0.18. Shrinking toward the price makes a 0.2 gap rare, so E17 lowers it to 0.1 with 2 shares | out-of-sample +0.132 ± 0.012/share (n=690, both halves +0.13) against +0.051 for the plain gap |
| E16 | research H2: **cheap side near the bottom**: quote 0.02–0.15, gap ≥ 0.3, depth ≥ 0.9 | `--min-cost 0.02 --max-cost 0.149 --gap-rule 0.3 --min-depth 0.9 --max-spend 1` | 300 | +0.32 ± 0.24 | promising: 28 shares at +0.345/share (+9.7); fill premium only 0.01–0.07, so no crowd here. Volume is the limit, so E18 buys 3 shares at gap ≥ 0.2 | +0.138 ± 0.018 (n=519); EunoiaLab's past buys under 0.15 made +0.18 (n=119); EunoiaBot never buys under 0.15 |
| E17 | E15 with more volume: ensemble gap ≥ 0.1, 2 shares, depth 0.25–0.75 | `--gap-rule 0.1 --ensemble --size 2 --min-depth 0.25 --big-max-depth 0.75 --max-spend 2` | 300 | +1.05 ± 0.38 | **works**: 366 shares at +0.086/share (+31.4), best mid-drop result; every gap bin positive (0.0–0.2 +0.07, 0.3–0.4 +0.12, 0.4+ +0.22–0.41). Depth 0.25–0.75 doesn't overlap EunoiaBot's window, so a promotion candidate | E15 made +0.14/share on 31 shares; does the edge survive a smaller gap? |
| E18 | E16 scaled: cheap side, 3 shares, gap ≥ 0.2, depth ≥ 0.9 | `--min-cost 0.02 --max-cost 0.149 --gap-rule 0.2 --size 3 --min-depth 0.9 --max-spend 3` | 300 | +0.39 ± 0.33 | rejected: 144 shares at +0.081/share (+11.7), last 150 rounds negative. Gaps 0.2–0.4 were flat to negative (−0.01 to −0.03); the profit came from ~10 decisions at gap ≥ 0.6 (+0.34/share). E16's +0.345 was partly luck on 28 shares | uncrowded fills should let size scale without paying more |
| E20 | **missed moments late in the drop**: past depth 0.75, buy 2 shares on batches the policy skips when the recalibrated forecast beats the quote by 0.15 (the policy's own picks are left to EunoiaBot) | `--min-depth 0.75 --size 0 --ens-gap 0.15 --ens-size 2 --ens-min-depth 0.75 --ens-max-depth 1.1 --ens-max-spend 3` | 300 | +0.24 ± 0.32 | rejected: 261 shares at +0.028/share (+7.4), half the replay's estimate and not distinguishable from zero | replay of 9,007 EunoiaBot rounds: the policy buys only at gap ≥ 0.3 (0.41 decisions/round); skipped batches with ensemble gap ≥ 0.15 come ~0.5/round at +0.04–0.06/share after modelled fills |
| E19 | E17 at 3 shares | `--gap-rule 0.1 --ensemble --size 3 --min-depth 0.25 --big-max-depth 0.75 --max-spend 3` | — | — | cancelled: EunoiaBot now trades the same window with the same rule, so the accounts would share batches | does it scale, or does the batch premium (0.09–0.17 at 2 shares) eat it? |
| E21 | **exploration**: at each batch from depth 0.25 with recalibrated gap ≥ 0.05, buy k shares with k = 0 (p 0.7) or uniform 1–5, logging k and its probability | `--size 0 --explore --explore-prob 0.3 --explore-max 5 --explore-min-gap 0.05 --explore-spend 4` | 2,702 | +0.73 ± 0.30 | data run: 9,981 shares at +0.020/share (+200). Fill premium +0.075 (1 share) to +0.143 (5); best around 3 shares; the best share count grows with the gap | for learning share counts offline |
| E22 | **learned sizing**: GRPO's table of share counts by depth and recalibrated gap (fills fitted to E21), capped at 4 | `--size 0 --explore --size-table --explore-max 4 --explore-spend 10` | 1,003 | **+4.05 ± 0.65** | **works**: 7,829 shares at +0.052/share (+406.2), in line with the offline +4.6 to +5.1. EunoiaBot over the same 1,005 rounds: +3.06 ± 0.42 (+307.3). First lab strategy to out-earn EunoiaBot head to head | offline: IPS on E21 +5.1 ± 1.1 P10, replay on 2,703 test drops +4.6 ± 0.6; gap ladder +2.8 / +3.2; E17 rule −0.0 / +0.8 |
| E23 | E22 without the cap: GRPO's full table (5 shares at gap ≥ 0.2) | `--size 0 --explore --size-table --explore-max 5 --explore-spend 10` | queued | | is the cap needed? E21 had 5 shares at +0.08 ± 0.21 against +0.32 ± 0.12 for 3 at gap 0.2–0.3, but +0.48 ± 0.15 at gap ≥ 0.3 |
| E24 | E22 with no depth cutoff: the table decides at every depth (first row above 0.25), frames 0–6 skipped | `--size 0 --explore --size-table --explore-max 4 --explore-min-depth 0 --explore-spend 10` | queued | | cutoff sweep on 9,007 drops (E21 fill model): 0–10% adds +0.029 ± 0.012 P10 against +0.009 at 25%; 1 share on every gap adds nothing |
| E25 | **learning loop**: the table, plus 10% of decisions at a random 0–8 shares, also outside the table's limits (cheap quotes, gaps under 0.05, frames 0–6), every probability logged; re-learned with scripts/learn_policy.py | `--size 0 --explore --size-table --explore-max 5 --explore-eps 0.1 --explore-kmax 8 --explore-wide --explore-min-depth 0 --explore-spend 12` | queued | | keeps re-testing every limit EunoiaBot hard-codes, so the policy can follow the market |

## Orchestration (from 2026-12-02)

Experiments now run from a queue: `scripts/lab_runner.py` (systemd unit `eunoialab-runner` on the VM) takes the next entry of `lab/queue.jsonl`, points the `eunoialab` service at it through a drop-in, waits the given number of rounds (or aborts under a points floor), appends the reports to `lab/results.jsonl` and moves on. With an empty queue it stops EunoiaLab. A research agent mines the logs offline for new hypotheses in parallel; promising ones go into the queue, and clear winners get promoted to EunoiaBot.

## Queue (hypotheses, from betting and auction theory)

- **Don't let a learned filter veto a big mispricing (E9).** The policy and the 0.15 floor were fitted to the average decision; at gaps of 0.5 or more the simple edge rule should win. Offline: +0.26 to +0.31/share on the skipped ones.
- **Strong evidence, earlier entry (E10).** In a sealed batch everyone with the same signal pays the same averaged price, so the profit is in moving before the crowd's signal fires. Earlier than depth 0.75 loses on average (E3), but big gaps at frontier 150–250 still came out +0.12/share offline. Test `--big-min-depth 0.5` with the override.
- **Kelly-shaped size.** Kelly stakes in proportion to edge over odds, (p − q)/(1 − q). Size n = clamp(k × gap / (1 − quote), 1, 10) instead of two tiers. Two tiers already capture most of this; try it if E9 and E10 hold.
- **Winner's curse in the batch.** Our fill is set by how many others pile into the same batch. If the crowd's size could be predicted from the quote's distance from 0.5 or from the last batches, we could size down when a big pile-up is likely. Needs a crowd model from price events first.
- Rejected offline: buying in the batch after the crowd (its cost never falls back below our fill, 2026-12-01 research log).
| E23 | full table, no share cap (5 at gap ≥ 0.2) | P10 +5.77 ± 0.60, 1,005 rounds | beats E22 (+4.05) |
| L1 | permanent learning loop: lab/policy.json (doubly robust, sequential tests every 30 min) + 10% random 0–8 shares | running | EunoiaBot moved to the table 02:57 UTC Dec 4 |
