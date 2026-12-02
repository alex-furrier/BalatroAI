# Two natural Gold fits tied the release on average

**Retain the released SP320M policy.** Two independently trained policies won 115 and 109 of the same 512 fresh natural Red Deck Gold games. The release won 112. The preregistered mean of the two paired win differences was **0.00 percentage points, 95% interval −2.34 to +2.34**. The +3-point target lies outside this interval for these two trained checkpoints. Both fits gained on the first panel and lost on the second. [Registration](PREFLIGHT.md) · [Paired results and all terminal counts](evidence/results.json) · [Independent closeout](CLOSEOUT.md)

| Policy | Panel A /256 | Panel B /256 | Wins /512 | Rate and Wilson 95% interval | Boss 4 /512 | Boss 6 /512 | Boss 7 /512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Released SP320M | 54 | 58 | 112 | 21.88% [18.51, 25.66] | 289 | 165 | 133 |
| Natural fit A | 59 | 56 | 115 | 22.46% [19.06, 26.27] | 287 | 164 | 136 |
| Natural fit B | 58 | 51 | 109 | 21.29% [17.96, 25.04] | 273 | 165 | 131 |

Fit A won 31 games that the release lost and lost 28 that the release won. Its paired uplift was +0.59 points [−2.34, +3.52]. Fit B had 23 gains and 26 losses, giving −0.59 points [−3.32, +2.15]. Averaged over fits, the effect on Ante 6 boss clearance was −0.10 points [−2.83, +2.73]. All 512 starts count toward every endpoint. The bootstrap resampled the three actors together by root within each 256-root panel, keeping the correlations between their outcomes. Its interval covers root sampling conditional on these two fits. [Win discordances by panel](evidence/audit.json)

The registered confirmation decision required positive win gains from both fits, a mean gain of at least three points, a positive lower confidence bound and nonnegative mean Ante 6 clearance. The experiment failed the confirmation gate. The earlier 65,536-decision pilot used other training and evaluation roots. The two studies establish outcomes at their respective budgets; attributing a difference between them to the extra decisions alone would require a matched dose comparison.

## Training and resource measurements

Both models initialized from identical release weights and used fresh optimizers. They used independent training root streams and Torch seeds, sampled from the native v5 policy, and received +1 only on the first win. The learner's observations excluded the logged root IDs. No trajectories were restored. Each fit made 64 rollout blocks and 512 Adam/EMA updates with 262,144 actual sampled decisions and optimizer presentations. All model parameters and losses were finite, both models changed, and native action fallback was zero. [Resolved commands and split hashes](evidence/registration.json) · [Fit validation](evidence/fits.json)

| Metric | Fit A | Fit B |
|---|---:|---:|
| Completed natural training games | 1,520 | 1,513 |
| Training wins with native +1 reward | 331 | 332 |
| Remaining live lanes | 32 | 32 |
| Mean logged approximate KL | 0.000330 | 0.000393 |
| Mean logged PPO clip fraction | 0.00323 | 0.00378 |
| Fit wall time | 1,027.3 s | 967.1 s |
| Native decisions/s, including startup and checkpoints | 255.2 | 271.1 |
| Peak process memory sampled by guard | 1.08 GiB | 1.12 GiB |

The M1 Max ran one low-priority, one-thread CPU worker at a time. A late first-fit budget check left 309 seconds beyond the projected remaining training and 918-second evaluation reserve. The full evaluation and replay used 820.8 seconds. Collection, optimization, validation and evaluation finished in **46 minutes 58 seconds** of the 55-minute cap. Thermal state and memory pressure stayed normal at the recorded samples. The experiment did not measure retail-game frame times. [Guard receipts](evidence/guards/) · [Budget check](evidence/second-fit-reserve.json)

## What changed in natural play

| Policy | Verified native evaluation decisions | Roots with a visible item-driven deck edit /512 | Observed edits | Inventory use / legal use opportunities |
|---|---:|---:|---:|---:|
| Release | 88,861 | 422 | 3,309 | 2,359 / 3,413 |
| Fit A | 90,490 | 416 | 3,361 | 2,351 / 3,438 |
| Fit B | 87,662 | 413 | 3,350 | 2,328 / 3,353 |

The release lost 246 of its 400 losses at Antes 3–6. The corresponding counts were 245/397 for A and 238/403 for B. All three actors used consumables and edited decks on most roots. Deck edits count observable changes in size or composition on eligible item actions. These frequencies cannot identify the causal value of a particular purchase, card or timing decision.

All **1,536 executions** reached native terminals, including **336 winning executions on 156 distinct roots**. The 48 compressed tapes reproduced **267,013 live decisions** with matching native transition fields, public observations and legal-action masks. Winner tapes are retained alongside losses. These are Forkei engine outcomes. [Tapes and terminal rows](evidence/dev/) · [Tape hashes, loss and optimizer summaries](evidence/audit.json)

## Checkpoints and disposition

| Checkpoint | Location relative to checkout | SHA-256 |
|---|---|---|
| Release | `runs/weights/balatroai-net-SP320M.pt` | `21eca8a011500dc114d8085c2bfd73d108d9ec9891b042813926e28250f6c1f0` |
| Fit A, raw final | `runs/gold-natural-scale-v1/fit_a/checkpoints/final.pt` | `0702f21ef788ccad734c514a3372901a7aba446646a6fe16546864f36720010d` |
| Fit B, raw final | `runs/gold-natural-scale-v1/fit_b/checkpoints/final.pt` | `e2a517db340c4c5dc09b6e17803a69c7db64faf7e928a9bcc5426d597859ec24` |

The study froze 524,864 stream identifiers disjoint from 82,495 earlier local identifiers. Upstream did not publish the original pretraining seed list. Both final checkpoints remain available for training-only diagnosis. Additional full-game evaluation on a protected panel was conditional on the development gate and was not funded. [Source revision and hashes](evidence/run-provenance.json) · [Reproduction](REPRODUCE.md) · [Experiment register](../EXPERIMENT_REGISTER.md)

The independent reviewer recommends a fresh training-only test of last-discard decisions. Sample alternatives from the visible hand, select them on public-compatible futures, then score them with separate new futures and the same downstream policy. Count how often these opportunities occur and follow games through later survival and full wins. Forkei's author-reported conditional blind-clear gap is a hypothesis for this released policy on Gold. Train a tactical improvement only if the advantage survives that separation. [Independent review and source](CLOSEOUT.md)
