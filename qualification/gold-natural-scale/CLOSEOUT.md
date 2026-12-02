# Independent closeout of natural-only Gold PPO

**Decision — Negative under tested conditions. Retain the released policy.** The frozen release won 112/512 natural Gold games (21.88%). Fit A won 115/512 (22.46%); fit B won 109/512 (21.29%). The preregistered mean gain was **0.00 percentage points**, with a paired 95% interval of **[−2.34, +2.34]**. For these two fitted models the upper bound falls below the three-point target. Neither the outcome nor the signed decision rule justifies protected confirmation or checkpoint replacement. [Signed preflight](PREFLIGHT.md) · [Primary results](evidence/results.json)

## Fresh natural outcomes

Each table row has 256 assigned Red Deck Gold starts. Counts refer to a boss cleared at the named ante. An Ante-8 clear is a native full-game win.

| Panel / actor | Ante 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 / win |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · release | 233 | 205 | 169 | 135 | 103 | 82 | 65 | 54 |
| A · fit A | 236 | 208 | 169 | 143 | 112 | 90 | 72 | 59 |
| A · fit B | 238 | 205 | 170 | 135 | 103 | 88 | 67 | 58 |
| B · release | 237 | 207 | 181 | 154 | 112 | 83 | 68 | 58 |
| B · fit A | 235 | 203 | 172 | 144 | 104 | 74 | 64 | 56 |
| B · fit B | 234 | 199 | 166 | 138 | 97 | 77 | 64 | 51 |

Fit A gained five wins on the first panel and lost two on the second. Its fit-only / release-only counts were 19/14 and 12/14, respectively, for a pooled gain of +0.59 points [−2.34, +3.52]. Fit B gained four wins and lost seven. Its corresponding discordances were 17/13 and 6/13, for −0.59 points [−3.32, +2.15]. The reversal on the second panel occurred in both fits. Mean Ante-6 clearance was −0.10 points [−2.83, +2.73] versus release. All four prospective spending conditions failed. I independently recomputed the 20,000 root-level bootstrap draws within the two panels, keeping all three actor outcomes together in each draw. This quantifies uncertainty across new game roots for these two fits. Training-seed variance and effects of still larger PPO budgets remain unresolved. [Per-root outputs](evidence/dev/) · [Analysis code](../gold_natural_scale.py)

Ante 3–6 accounted for 246/400 release losses, 245/397 fit-A losses and 238/403 fit-B losses. Small or Big blinds accounted for 177, 183 and 171 losses, respectively. Deck edits were visible in all 112, 115 and 109 winning runs, and in 310/400, 301/397 and 304/403 losing runs. Inventory consumable uses per legal decision presentation were 2,359/3,413, 2,351/3,438 and 2,328/3,353. These are repeated decision opportunities. The edit check observes size and public composition marginals; changes that preserve those marginals can be missed. Survival changes access to shops and items, so the counts supply no causal estimate for a particular purchase, edit or hand strategy.

## Fit and replay integrity

I checked the release and final checkpoint hashes, registered split digests, and nine execution-source or registration digests against the execution revision. The four local streams contained 524,864 distinct planned identifiers and excluded all 82,495 prior local identifiers in scope. Both fits loaded every released tensor. Their realized configs differed only in training seed, natural origin stream and output directory. I reconstructed every reset against its prescribed tick/lane entry and reconciled all 32 final frontiers per fit. The upstream release's full pretraining root list remains unavailable. [Provenance](evidence/run-provenance.json) · [Seed registration](evidence/registration.json)

| Training measure | Fit A | Fit B |
|---|---:|---:|
| Actual sampled decisions / Adam updates | 262,144 / 512 | 262,144 / 512 |
| Distinct natural starts exposed | 1,552 | 1,545 |
| Completed wins / losses / truncations | 331 / 1,189 / 0 | 332 / 1,181 / 0 |
| Ante-5–8 decision rows | 94,715 | 92,948 |
| Mean logged approximate KL | 0.000330 | 0.000392 |

All 64 blocks per fit ran one epoch at constant LR 0.00001 with finite losses, zero native fallback, zero restores and matching optimizer exposure. Both raw final models changed. The inherited validator also reports a false wall-start source gate, which is expected for arms with restores disabled. Native checks enforce zero-or-one reward and match its positive rows to winning terminals. GAE breaks at episode boundaries. Both fits therefore received hundreds of actual success rewards. These data do not diagnose which preceding actions received useful credit. [Fit receipts](evidence/fits.json)

I checked each tape's seeds, active masks, command and digest dimensions, and each lane's active command count against its reported steps. The guarded evaluator replayed **all 267,013 decisions across 48 tapes and 1,536 games** with matching public observation, native legal-mask and terminal digests. All 336 winning executions, over 156 distinct roots, had a recorded Ante-8 boss clear. No actor truncated or took a fallback. This independent audit used frozen files and the completed worker's replay checks. It establishes the outcome in the pinned simulator under greedy v5 inference, native ordering and random unlocks. [Replay evidence](evidence/dev/) · [Evaluator](../gold_midgame.py)

The stage took **46 minutes 58 seconds** of its 55-minute allowance. The two fit workers took 1,027 and 967 seconds, followed by 821 seconds for evaluation and replay. Peak sampled worker RSS/physical-footprint maximum was 1.21 GB, and no guard fired. The original coordinator enforced the hard cumulative deadline; the separate pre-second-fit reserve receipt recorded 309 seconds of projected headroom. The reproduction coordinator now also enforces that forecast before fit B. Foreground-game responsiveness was unmeasured. [Completion](evidence/complete.json) · [Resource guards](evidence/guards/) · [Reserve check](evidence/second-fit-reserve.json)

## Next decision

**Test whether the release can make better last-discard choices before funding more training.** The upstream authors report roughly five points of conditional blind-clear probability available on those decisions. This run did not measure that gap; it establishes that two longer outcome-only fits left the mean natural win rate unchanged. On fresh training-only natural Gold roots, retain at most one eligible state per root and report the eligible-root denominator. Select a legal alternative using resampled futures consistent with the visible state. Score that choice and the release's discard on a separate set of fresh, shared futures with the identical frozen continuation. Include no-disagreement cases and report root-paired blind clearance, eventual full-game wins, and time per decision. Spend on distillation only if the held-out choices demonstrate a reproducible advantage. This gives a direct test of learnable tactical information without selecting a fitted checkpoint on these development panels. [Upstream result and scope](../../README.md) · [Native resampling implementation](../../engine-py/src/whatif.rs)

Signed by the independent Astra extra-high reviewer, 2026-12-02 UTC. Preflight SHA-256 `9289aa34a76e85f6c4162139cb7a4f20ea4651ac456b97d25e03f5f2c394fad7`. Completed result SHA-256 `4f787484005077e579ad579620d68a60375842985250940d9976627f571cc048`.
