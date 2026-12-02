# Running the two-seed Gold experiment

Use a fresh local checkout containing the Gold training changes, build the native extension and verify the published release weight using [the project setup](../README.md). All paths below are relative to the checkout. The coordinator's exclusive start marker protects previous runs.

```sh
.venv/bin/python qualification/gold_natural_scale.py register
.venv/bin/python qualification/gold_natural_scale.py run
```

Registration deterministically regenerates two distinct training streams and two 256-root evaluation panels, checks disjointness from the earlier Gold and protected release experiments, and records the public weight, root and independent-review hashes. The source repository does not publish the original weight-training game list. This controls local reuse only.

Both new fits start from the SP320M release. They use different optimizer/sampler seeds and game streams, one fixed training recipe, and fresh optimizer states. The raw checkpoint at exactly 262,144 decisions is the sole evaluated checkpoint from each fit. Validation loads it, verifies the optimizer/EMA count, checks finite nonzero parameter changes and verifies zero fallback on every block. Restored checkpoints can serve as new weight/optimizer initializations. Exact interrupted training continuation requires live native environment and sampler state.

Evaluation collects and replays 48 chunks across the release and both fitted actors. The result file pairs the three actors by game root. It averages the two fit indicators per root and resamples these complete tuples within each predeclared development panel. Counting 1,024 fit games as independent comparisons would underestimate uncertainty from shared roots. Per-fit discordant root counts and confidence intervals are reported separately.

Replay a retained tape or regenerate aggregate statistics with:

```sh
.venv/bin/python -c 'import sys; sys.path.insert(0,"qualification"); from local_eval import verify; print(verify(sys.argv[1],threads=1))' runs/gold-natural-scale-v1/dev/fit_a/dev_a-0.npz
.venv/bin/python qualification/gold_natural_scale.py results
```

The coordinator uses a single M1 CPU training/evaluation worker at utility QoS and nice 15. It enforces 8 GiB process memory, at least 8 GiB available RAM, 15 GiB free disk, normal thermal/pressure readings, a sustained-host-busy stop and the common 55-minute wall cap. [Preregistered gate](PREFLIGHT.md) · [Seed and command manifest](evidence/registration.json)
