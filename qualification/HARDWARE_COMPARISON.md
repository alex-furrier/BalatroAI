# Forkei training benchmark on the M1 Max and proposed L40S comparison

The [December 2 follow-up](MODAL_ATTEMPT.md) records the matched M5 result and the one Modal attempt, including the provider's image-build charge.

The M1 Max CPU completed **28,672 PPO decisions at 331.0 decisions/s warmed**. The fit and resumed-trainer wall times together gave **261.8 decisions/s**. The launch log's creation-to-final-output interval, which includes Python startup and the benchmark's receipt/checkpoint verification, was 113.19 seconds, or **253.3 decisions/s**. This is a full sampled collector and PPO measurement. The CUDA comparison awaits verification of the existing personal workspace's gross usage ceiling. There is no measured L40S rate or cross-hardware speedup.

| Identical 4,096-decision initial block | M1 Max CPU | M1 Max MPS with CPU operator fallback | Modal L40S |
|---|---:|---:|---:|
| Synchronized block wall time | 12.63 s | 99.45 s | Pending budget verification |
| Training decisions/s | 324.2 | 41.2 | — |
| Committed Adam/EMA updates after block | 8/8 | 8/8 | — |
| Later warmed blocks | 331.0 decisions/s, five blocks | Unavailable after guard stop | — |
| Entire fit + resumed-trainer window | 28,672 / 109.52 s | 4,096 completed in the first block; partial second block excluded | — |

Matched conditions were source commit `227a83b7`, release SHA beginning `21eca8a0`, the mixed deck/stake training distribution from the checkpoint, obs v5, native solver, sampled legal actions, identical seed, 32 lanes × 128 steps, PPO minibatch 512, microbatch 64, four Rust threads, fp32/eager and one PPO epoch. Six collection blocks initialize the fit, and the seventh runs after a fresh-process restore. Production CUDA uses a different 512-lane BF16/CUDA-graph profile; its rate belongs in its own column. A matched configuration does not guarantee identical sampled actions across hardware. The [registered protocol](BEHAVIOR_PROTOCOL.md) predates the protected games.

The M1 CPU fit used 86.07 seconds for 24,576 decisions and 23.45 seconds for the 4,096-decision restore. Adam/EMA counters advanced 48→56, finite losses and nonzero model changes were confirmed, and every block had zero native action fallback. PPO updating occupied 61.5% of the measured initial-fit block time, actor forward/selection 35.6%, native stepping 2.6%. Sampled trainer peaks were 1,016 MiB RSS and 976 MiB physical footprint; pressure and thermal readings remained normal. The trainer averaged 1.30 CPU cores during the first full subprocess window. The sampling, learning and checkpoint tests measure engineering functionality, not policy improvement. [CPU receipts](evidence/benchmark-v2/cpu.json) · [Transferable training-state manifest](evidence/benchmark-v2/state-manifest.json)

Stock PyTorch 2.7.1 MPS stopped in the score-preview feature builder at `aten::index_copy.out`. Enabling PyTorch's documented operator fallback made inference numerically usable: 56/56 greedy action tuples matched, with max absolute value error 0.00000143 and chosen-log-prob error 0.00001574. The initial synchronized PPO block finished with 13.84 s rollout and 85.49 s optimization, finite losses, zero native action fallback, and a persisted checkpoint with 8 Adam steps, 8 EMA steps and changed weights. The MPS driver reported 1.35 GiB allocated at that boundary. These operation-level CPU fallbacks are distinct from an invalid game action replaced by the simulator. [Fixed-state parity](evidence/benchmark-v2/mps-fallback-parity.json) · [MPS block and checkpoint hash](evidence/benchmark-v2/mps-partial.json)

The Mac guard stopped the MPS fit during the second block. The original receipt combined thermal, memory pressure, footprint and disk checks into a single error, so its triggering sensor cannot be identified retrospectively. The next check showed pressure level 1 and nominal thermal state. The workload was left stopped. Future runs persist all sensor values when a limit fires. The first-block comparison favors CPU by 7.9× on this pinned workload. We have no complete matched MPS fit and cannot derive a general Apple GPU performance ratio.

## Replication

From a bootstrapped checkout, use a new output directory each time:

```sh
.venv/bin/python qualification/bench.py --device cpu --profile matched --weights runs/weights/balatroai-net-SP320M.pt --out runs/comparison-cpu
.venv/bin/python qualification/modal_bench.py --offline
```

The L40S worker would verify the same native tape and fixed-state decisions, chosen log probabilities and values, run the matched fp32 profile with TF32 disabled, then the production profile within the same 25-minute worker limit. It measures nvidia-smi utilization, CPU core-seconds, PyTorch VRAM high-water marks, synchronized updates, and persistence by committing and reloading the Volume on the same worker. Both profiles retain independent output directories and hashes. The hard $10 limit applies before credits. The personal workspace authenticated; the supported billing CLI exposes usage, and the workspace cap must be verified from the official Usage & Billing page. No Modal training, image build or volume creation ran in this study. [Modal configuration and price](MODAL.md) · [Provider budget documentation](https://modal.com/docs/guide/budgets)

Use the CPU route on this M1 Max for small local iterations with the released Forkei architecture. Evaluate affordable L40S decisions per dollar and complete iterations per hour from the actual two-profile receipt if funding conditions are verified. The earlier 20k/s figure remains an upstream hardware claim.
