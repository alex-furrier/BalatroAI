# L40S benchmark attempt and matched Mac result

On December 2 the owner authorized one personal Modal L40S invocation, a 1,500-second worker timeout and zero automatic retries. The released weights, PPO workload and evaluator were pinned to the Mac comparison. The launch used a detached checkout at `b0510fd`. Read-only authentication verified the intended personal workspace. The descriptor and its explicit source-file allowlist matched the qualified benchmark before submission. [Original benchmark](HARDWARE_COMPARISON.md) · [Official GPU guide](https://modal.com/docs/guide/gpu)

The CLI returned after 110.91 seconds. The image builder rejected the dependency lock before allocating an L40S or invoking the worker. Its resolver detected the removal of a package-specific release-age exemption (`writing-check-cli`). The lock had inherited exemptions for two unrelated tools from the original Mac. The app executed zero CUDA PPO decisions. L40S throughput, VRAM, checkpoint restore and replay parity remain unmeasured. Modal's app-attributed billing report posted **$0.00070171 gross** as of the time in the receipt, across CPU, memory and network egress. Final billing may settle later. [Local receipt](evidence/modal-01/receipt.json) · [Billing report documentation](https://modal.com/docs/guide/billing)

The portable fix supplies an explicit project resolver configuration, removes the two unrelated exemptions from the lock metadata, and keeps all 64 package records and both platform markers identical. On the M1, pinned uv 0.11.29 passed an offline lock check and a locked install dry run for both targets (48 packages for macOS arm64, 63 for Linux x86-64). The corrected descriptor includes the explicit configuration in its upload allowlist. A real Linux image build is still open. The original attempt was the only submission. A second attempt requires separate authorization. [Corrected descriptor](evidence/modal-01/corrected-descriptor.json)

```sh
uv lock --offline --check --config-file qualification/uv.toml --project qualification
uv sync --dry-run --offline --locked --config-file qualification/uv.toml --project qualification --python 3.12.13 --python-platform x86_64-unknown-linux-gnu --no-install-project
.venv/bin/python qualification/modal_bench.py --offline
```

The coordinating thread supplied the M5's one-off receipt, SHA-256 `87bcf05160c770fff9c4cd6c712b1bbe9ca8a8620088d0b472b70b250086aa5c`. Warmed matched CPU throughput was 627 decisions/s on M5 Max and 331 on M1 Max (1.89×). Including startup and verification, the corresponding rates were 476 and 253 decisions/s. The M5 matched the M1's 8,120 native tape decisions and 56 policy choices. The M5 figures are from that receipt. This stage ran exclusively on the M1 and the authorized Modal image builder.
