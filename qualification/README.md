# Portable Forkei qualification

The [experiment register](EXPERIMENT_REGISTER.md) links the frozen comparison, GPU benchmark attempt and Gold training study.

This directory attaches a reproducible evaluation and training benchmark to Forkei/BalatroAI. Use the [measured migration comparison](MIGRATION.md), [independent strategy and source review](../docs/INDEPENDENT_TRANSFER_REVIEW.md) and [Modal plan, price and approval boundary](MODAL.md). The parent BalatroNET Metal checkout is a separate historical archive with its own commits, checkpoints and simulator. None of those models are load-compatible with this trainer.

The second handoff adds the [measured CPU and MPS comparison](HARDWARE_COMPARISON.md) and [frozen-policy Gold audit](STRONG_POLICY_AUDIT.md). The updated source and state live inside the sibling directory `Forkei-handoff-v2`. Original v1 bundles and receipts remain separately preserved. In the v2 state archive the checkpoint is the CPU matched-profile step 28,672, with 56 optimizer/EMA steps. Its manifest explicitly identifies the originating device, schedule and saved state.

## Versions and attribution

Upstream `master` was verified at `227a83b75a53a277c4aeac2636b6c3f3a01fe823`. Release `v0.1.0` points to `b2ee6a64c26cd55daea815b1a10dfd521bd6a213`. The engine, expert and Python wrapper trees are identical between them. Only the README and replay-mod files changed. The original MIT license is included. It covers the repository code; Balatro and its game assets belong to their respective owners. The released checkpoint is downloadable from the author's release; attribution and its manifest are retained. This bundle includes source, action tapes and metrics. [Source](https://github.com/Forkei/BalatroAI/tree/227a83b75a53a277c4aeac2636b6c3f3a01fe823) · [MIT license](../LICENSE) · [Weights](https://github.com/Forkei/BalatroAI/releases/tag/v0.1.0)

The asset is `balatroai-net-SP320M.pt`, 29,404,364 bytes, SHA-256 `21eca8a011500dc114d8085c2bfd73d108d9ec9891b042813926e28250f6c1f0`. It contains model tensors, configuration, best score and stage counter 320,012,288. Its optimizer, full training history, original RNG streams and live episodes were not released. All checkpoint reads in the qualification force PyTorch's weights-only loader. Rust 1.93.1, CPython 3.12.13, uv 0.11.29, maturin 1.8.6, PyTorch 2.7.1 and exact transitive package hashes are pinned. macOS arm64 and Linux x86_64 have explicit lock targets. [Python lock](uv.lock) · [Rust pin](../rust-toolchain.toml)

## M1, M5 and Linux setup

Start in a directory containing the transfer bundle. Substitute another checkout directory name if desired. The bundle includes upstream history and the qualification branch; the workspace location is arbitrary.

```sh
awk '$2 ~ /[.]bundle$/ { print }' Forkei-transfer.SHA256 | shasum -a 256 -c
git clone -b local/mac-modal-qualification Forkei-BalatroAI-transfer.bundle Forkei-BalatroAI
cd Forkei-BalatroAI
git fsck --no-dangling
```

With the pinned uv and rustup toolchain available and the platform C compiler/linker installed, build the Python extension locally. New Macs require Apple command-line developer tools; the Linux profile uses x86_64, a compatible NVIDIA driver for CUDA 12.6, build-essential and pkg-config. A new M5 must rebuild the extension. The bootstrap makes an isolated virtual environment, fetches public locked dependencies and verifies the released weights. It does not install global packages.

```sh
sh qualification/bootstrap.sh
cargo test --release --locked --manifest-path engine/Cargo.toml
cargo test --release --locked --manifest-path expert/Cargo.toml
.venv/bin/python engine-py/python/smoke.py --episodes 12 --vec-steps 100
.venv/bin/python qualification/parity.py --device cpu --weights runs/weights/balatroai-net-SP320M.pt --out runs/portability/cpu.json
.venv/bin/python qualification/local_eval.py --weights runs/weights/balatroai-net-SP320M.pt --out runs/portability/fresh --white 64 --gold 32
.venv/bin/python qualification/bench.py --device cpu --weights runs/weights/balatroai-net-SP320M.pt --out runs/portability/ppo-cpu
```

To reproduce the public rule-expert panel separately, use the command below. The audit command replays the compact held-out tapes and counts availability, selection and target fields by terminal outcome.

```sh
.venv/bin/python engine-py/python/expert_eval.py --panel SOLVE --n 1000 --stake 1 --threads 2 --out runs/portability/expert-solve.csv
.venv/bin/python qualification/action_audit.py qualification/evidence --out runs/portability/action-audit.json
```

The named qualification seeds are now disclosed replay fixtures. Fresh promotion roots must have a new preregistered namespace. The Mac uses CPU fp32 for the Torch policy and Rust CPU for simulation. These commands work without Metal; historical JAX Metal evidence belongs in the archive. On Linux/CUDA, run these commands on an already authorized machine with one GPU, or use the separately approved Modal job.

```sh
.venv/bin/python qualification/parity.py --device cuda --weights runs/weights/balatroai-net-SP320M.pt --out runs/portability/cuda.json
.venv/bin/python qualification/bench.py --device cuda --weights runs/weights/balatroai-net-SP320M.pt --out runs/portability/ppo-cuda
```

Every benchmark requires a fresh output directory. The local changes to the upstream trainer add opt-in timings, an explicit TF32 switch for the matched profile, and MPS synchronization at measurement boundaries. The short CPU smoke and the longer CUDA benchmark use different sizes. Use identical shapes, precision, threads and measured windows for any subsequent hardware speedup claim.

## Checkpoint and replay contracts

| Operation | What is verifiable |
|---|---|
| Transfer bytes | SHA-256 per file, Git pin, release file size/hash and receipt version. Verify before loading. Keep the small source bundle separate from optional binary training state. |
| Same-backend native replay | Feed the recorded seed, config, actions and masks/public-state hash sequence into the pinned Rust engine. Exact equality is required for every active row, terminal flag and score-related observation; all 22,493 local commands passed. |
| Same-backend PPO resume | The stock final checkpoint includes model, Adam state, EMA tensors/update counter, seed pool membership, config, best score and global step. Load from the fit checkpoint, continue global 128→192 and Adam/EMA 4→6, matching uninterrupted counters. Scheduler uses explicit LR warmup/horizon/global step; the uninterrupted control had the same horizon. Model weights still differed by max abs 0.0003969744 at step 192. |
| Exact interrupted training reproduction | This stock path reseeds NumPy/Torch, reconstructs vector lanes, and lacks complete Python/NumPy/Torch/device RNG snapshots, pool generator state, current native lane states, partial rollouts and collector counters. It cannot reproduce the uninterrupted optimizer trajectory from a mid-run transfer. Exact support would require boundary serialization of these states, hyperparameters/optimizer and scheduler clocks, graph/precision settings, native action trace and a same-host uninterrupted comparison. Mid-rollout recovery also requires pending buffer contents. |
| Cross-backend warmstart | Verify hashes and architecture; load the published weights with `--init-model` into a new training run with fresh optimizer, schedule, seeds and environment. Our own full checkpoint can carry optimizer state using `--resume`; moving devices still changes numerical and sampling trajectories. Never pool those runs as one exact replay. |
| Cross-host numerical and behavioral qualification | Replay the same native tape first. For 56 fixed public states, require ≥98% exact greedy packed tuples, max abs value error ≤0.005 and chosen-log-prob error ≤0.003 on matching actions in fp32. Report each quantity even if one fails. Then compare entire fixed-root win/boss/terminal results, with paired uncertainty and disagreement traces. A microscopic numerical difference can change a long game. |

For aggregate migration parity, reuse the 64/32 fixtures as a smoke: report all discordances, flag an absolute win-rate difference over 5 points on White or 10 points on Gold for diagnosis, and report the paired interval. These small panels cannot establish narrow equivalence. For a stronger validation use at least 256 fixed paired games per stake and a prospectively chosen noninferiority margin/cost. Preserve separate untouched roots for testing actual learning gains. CPU/GPU, PyTorch releases and operating systems have no blanket bitwise reproducibility guarantee. [PyTorch reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

## Moving training state

`Forkei-BalatroAI-transfer.bundle` is the minimal Git source handoff. The optional sibling `Forkei-training-state.tar.gz` contains the original release asset, our benchmark training checkpoint (192 decisions for v1; 28,672 for v2), exact byte manifest and the fit/restore receipts. It contains no engine binary, game assets, private account information or historical BalatroNET checkpoints. Extract into a new directory and check the SHA list there. Linux can substitute `sha256sum -c` for `shasum -a 256 -c`.

```sh
mkdir forkei-state
tar -xzf Forkei-training-state.tar.gz -C forkei-state
(cd forkei-state && shasum -a 256 -c SHA256SUMS)
```

The local PPO checkpoints are engineering restore fixtures. The released model supplies the strength baseline. On the original host, the larger research archive and ignored historical checkpoints remain in their original checkout. To migrate it later, inventory Git history, ignored weights and evidence as a separate archive, with its own checksums and storage budget. The independent review's sibling-repo links intentionally refer to that optional archive. No fallback to credentials stored inside the source or state bundle is needed.
