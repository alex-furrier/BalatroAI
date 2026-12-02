# One paid CUDA qualification, pending approval

The local SDK imported the complete app descriptor offline, the fixed Rust/Linux amd64 base manifest resolved, the locked files resolved for both target platforms, and the same benchmark and replay scripts ran on macOS CPU. The remote image has never been built in Modal. CUDA memory, speed, hardware availability and cross-device behavior remain unmeasured. No app was deployed, no remote volume created and no token written. [Offline descriptor](evidence/modal-offline.json) · [App](modal_bench.py)

## Price and limits

Choose one **L40S, 48 GB VRAM**, eight physical CPU cores with a matching upper limit, and 16 GiB host RAM. BF16 support and VRAM headroom suit the 7.23M-parameter policy, batched rollout storage and CUDA graphs. Eight CPU cores are deliberate because Rust simulation, compact observation packing and ordering run on the host. If the combination cannot be provisioned or the graph does not fit, capture the error and stop. GPU alternatives and changed batch shapes require a distinct experiment. [GPU guide](https://modal.com/docs/guide/gpu) · [CPU and memory](https://modal.com/docs/guide/resources)

| Item | Gross list-price arithmetic before credits |
|---|---:|
| L40S | $0.000553/s |
| 8 CPU cores | 8 × $0.0000131/s |
| 16 GiB host RAM | 16 × $0.00000222/s |
| GPU worker total | $0.00069332/s = $2.495952/h |
| 5 / 15 / 25 minutes at assigned resources | $0.2080 / $0.6240 / $1.0400 |
| Extra 5-minute startup allowance at same resources, conservatively | $0.2080 |
| Independent 90-second checkpoint reader, 1 core / 1 GiB | $0.00138 |

The 25 minutes bound the GPU invocation. Allow 5 additional minutes for container startup. At the author's 20k decisions/s the seven blocks would consume 22.94 seconds of steady-state training; at 2k/s they would consume 229.38 seconds. Image build, graph capture, warmup, restores, persistence and fixed-state checks are additional. These figures are scenarios. The 48 GB GPU's rate belongs in the resulting benchmark. Image build CPU, storage, egress, waiting or another billing cycle can affect the invoice. Published list rates show $0.09/GiB-month volume and $0.04/GiB egress before included allowances. [Pricing](https://modal.com/pricing) · [Billing](https://modal.com/docs/guide/billing)

**Proposed approval is one run, up to $10 incremental gross usage.** Before initiating it, confirm the intended personal workspace, its current-cycle usage and a workspace hard usage cap permitting at most $10 more total usage, including any existing jobs. For a new empty dedicated workspace this is a $10 usage cap. The workspace usage guard applies before credits. A net spend limit and the per-invocation timeout serve different purposes. Environment budgets are a Team/Enterprise compute-only feature. If a pre-existing workspace cannot enforce this envelope without changing unrelated workloads, the experiment awaits a suitable personal workspace. No plan purchase is necessary for the proposal. Use a reasonably short time window away from billing rollover, then verify usage and retained volume size. [Budget enforcement](https://modal.com/docs/guide/budgets)

## What the benchmark measures

One persistent Rust vector collector inside the trainer, 512 lanes × 128 actual decisions = 65,536 per PPO block; six blocks, then one fresh-process resume block. Total 458,752 native *training* decisions, excluding evaluation and replay. PPO minibatch 8,192, microbatch 1,024, one epoch; finite policy/value loss, nonzero weight change, 56 Adam/EMA steps and no masked-action fallback are required. The actor samples legal actions with the public v5 inputs, solver and mixed deck/stake configuration in the released checkpoint. No policy is promoted by this engineering benchmark.

The receipt separates the first block and the subsequent synchronized block rate, stage-level actor/simulator/rollout/update time and full invocation wall time. It includes PyTorch peak allocated/reserved VRAM, sampled nvidia-smi device memory/utilization, process RSS and CPU core-seconds. GPU utilization alone cannot identify CPU stalls or useful decisions/s. Distinguish H2D and solver costs included in stage timings from separately profiled kernels. Capture first-invocation image build and total billed usage from the personal app dashboard after the approved run; these cannot be observed offline. Cost per million = measured full-worker seconds × $0.00069332 × 1,000,000 / measured training decisions. [GPU metrics](https://modal.com/docs/guide/gpu-metrics) · [Training example](https://modal.com/docs/examples/long-training)

The app copies only the named public code/lockfiles and tiny public fixtures in `COPY`. It builds the pinned upstream master and downloads the public release by SHA. No secrets are mounted into the worker. One input, one GPU container, zero warm spare containers, zero application retries and one committed attempt marker. A replacement invocation after preemption refuses a second fit if it finds a partial attempt. Inspect the committed checkpoint/receipt before separately authorizing any recovery. Function timeouts reset across allowed retries, so the single-attempt marker and workspace budget matter. [Preemption](https://modal.com/docs/guide/preemption) · [Retries](https://modal.com/docs/guide/retries) · [Timeouts](https://modal.com/docs/guide/timeouts)

The stock trainer atomically replaces completed checkpoint files. The coordinator commits the mounted Volume after the parity check, after terminal phase receipts and on exit. A separate CPU container reloads it and hashes both final training checkpoints against the trainer's own receipts. The dashboard/Volume name is `balatro-forkei-qualification-v1`; the run directory is fixed to prevent silent overwrite. Fetch the small receipts first. Retire persistent storage only after confirming transfer and with authorization. [Volumes](https://modal.com/docs/guide/volumes) · [Checkpoint example](https://modal.com/docs/examples/long-training)

## Commands and authentication

Run locally now from the checkout to validate configuration without authenticating:

```sh
.venv/bin/python qualification/modal_bench.py --offline
```

After separate spend and workspace authorization, from an externally authenticated **personal** Modal profile and the approved workspace budget:

```sh
.venv/bin/modal run qualification/modal_bench.py
```

The presence-only query of Doppler project `dots`, config `dev_personal`, succeeded and returned no Modal-named keys (including `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`). This result is scoped to that config. A live Modal credential validity test was outside this offline check. Authenticate through the provider's normal personal mechanism if needed; keep credentials external to the checkout, bundle and volume. No work config was queried.
