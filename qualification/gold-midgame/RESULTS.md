# Gold midgame practice increased exposure without improving natural wins

**Retain the released Forkei policy.** Restoring naturally reached Ante 3–6 builds during PPO yielded 67 wins on 256 fresh natural Red Deck Gold starts. The matched natural-start fit won 69, and the release won 70. The primary paired difference was **−0.78 percentage points, 95% interval −4.69 to +3.13**. Practice uniquely won 13 roots, natural uniquely won 15. The exact two-sided paired test gave p = 0.851. The preregistered threshold for funding an independent training-seed confirmation was +4 points with a positive lower bound, positive results on both panels, and preserved boss-six/release outcomes. These fits missed that threshold. Only one optimizer seed pair was tested. [Signed preflight](PREFLIGHT.md) · [Frozen splits](evidence/registration.json) · [Per-panel paired intervals](evidence/results.json)

| Actor | Panel A wins /128 | Panel B wins /128 | Pooled win rate and Wilson 95% interval | Boss 4 /256 | Boss 6 /256 | Boss 7 /256 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen SP320M release | 36 | 34 | 27.34% [22.25, 33.11] | 151 | 95 | 82 |
| Natural-start PPO | 32 | 37 | 26.95% [21.89, 32.70] | 160 | 93 | 83 |
| Midgame-practice PPO | 32 | 35 | 26.17% [21.17, 31.88] | 151 | 91 | 77 |

All three actors cleared the second boss on 210/256 starts. Practice minus natural was −3.52 points at the fourth boss [−8.20, +1.17] and −0.78 at the sixth [−5.08, +3.52]. The frozen release lost at Antes 3–6 on 115/186 losses. Phase and named-blind failure counts for all actors are retained. The fresh development roots were fixed before training and differ from the earlier protected release panels. No model was selected on an old or new test set. [All outcomes](evidence/results.json)

## What the practice arm actually learned from

Both fits initialized all policy tensors from the same 7.23M-parameter release, used the same explicit natural reset-candidate stream, sampled 65,536 legal decisions and took 128 Adam steps. The sole environment treatment enabled trajectory-derived midgame restores. The reward was +1 only on the first Ante 8 win, verified against actual native terminal flags on every training row. No run truncated and no native fallback occurred. The raw final model was evaluated for both arms. [Fit checks](evidence/fits.json) · [Natural progress](evidence/natural/progress.csv) · [Practice progress](evidence/practice/progress.csv)

The frozen probe independently qualified the source across all four antes. In training, the practice arm restored on 106/407 eligible resets (26.0%). This translated to **12,266/65,536 decisions (18.7%)**, from 91 public builds spanning 72 distinct natural roots. Fifty-three roots contributed a lower-band build and 30 an upper-band build; a root can contribute to both. Seventy restored entries had an enhancement, and 60 had a deck size other than 52. Every restore matched the native source observation and masks exactly, with a distinct resampled hidden world. The most-used origin supplied 5.71% of restored decisions; the effective number of origins by row mass was 43.7. [Lineage](evidence/practice/lineage.jsonl) · [Exposure](evidence/practice/exposure.json)

Practice raised optimizer-row exposure to Antes 5–8 from 21,791 to 26,440. The natural arm saw 73 winning reward rows. The practice arm saw 60 wins from natural starts plus 31 from restored states. The higher reward count and changed state distribution occurred together. Neither training wins nor the ability to solve a restored build predicted the registered all-start improvement here. Mean block KL was 0.00061 (natural) and 0.00051 (practice); mean clip fractions were 0.63% and 0.46%. [Training outcomes and metrics](evidence/summary.json)

## Native behavior and verification

| Actor | Native evaluation decisions replayed | Starts with an observed deck edit /256 | Observed item-action edits | Use-consumable choices / legal decision opportunities |
|---|---:|---:|---:|---:|
| Release | 47,834 | 217 | 1,835 | 1,334 / 1,907 |
| Natural | 47,987 | 214 | 1,841 | 1,307 / 1,889 |
| Practice | 47,065 | 218 | 1,848 | 1,292 / 1,815 |

The native engine replayed **142,886 live decisions across all 768 complete executions**, including 206 winning executions on 89 distinct shared roots. Every replay reproduced the public observation, action masks and recorded transition fields at each live step. The 24 compressed tapes retain exact commands for each root. Item-action edits count verified changes in deck size or reconstructible visible card composition. These counts describe behavior; their desirability depends on the build and subsequent play. The games are Forkei simulator runs. [All tapes and terminal rows](evidence/dev/) · [Tape hashes](evidence/summary.json)

## Compute, artifacts and revisit condition

The one-thread M1 Max fits averaged 269.9 and 267.8 decisions/s including worker startup and checkpoint writes. Their guards sampled peaks of 1.04 and 1.09 GiB. The three-actor evaluation including replay took 429.1 seconds. The original background-priority extension build hit its eight-minute setup deadline. A single-thread utility-QoS build under the same memory, thermal, disk and foreground-load limits finished in 34.5 seconds. All modeling and replay then completed under those limits; 25 minutes 34 seconds elapsed from the first build to the final result, within the 35-minute budget. [Guard receipts](evidence/guards/)

Preserved raw checkpoints, relative to the checkout:

| Arm | Local path | SHA-256 |
|---|---|---|
| Release | `runs/weights/balatroai-net-SP320M.pt` | `21eca8a011500dc114d8085c2bfd73d108d9ec9891b042813926e28250f6c1f0` |
| Natural | `runs/gold-midgame-v1/natural/checkpoints/final.pt` | `2a00921c2ec80159509804078953dda3230ffca54751ccb94e8eebf17a5eb92e` |
| Practice | `runs/gold-midgame-v1/practice/checkpoints/final.pt` | `f2cf20da84bc9166d8764f2a876393ac99fd420416fcbc1e8164eb7cc5e52c32` |

Revisit practice only with evidence that the proposed states expose an actionable continuation problem or a materially different source/credit mechanism. Increasing this allocation alone lacks support. The independent reviewer recommends testing two separately seeded natural-only fits at 262,144 decisions each with 512 new common roots, before a larger commitment. The measured rates imply roughly 33 fit minutes plus 14 evaluation/replay minutes (55-minute proposed ceiling). This tests update scale without spending more on the failed practice allocation. [Signed closeout](CLOSEOUT.md) [Reproduction](REPRODUCE.md) · [Experiment register](../EXPERIMENT_REGISTER.md)
