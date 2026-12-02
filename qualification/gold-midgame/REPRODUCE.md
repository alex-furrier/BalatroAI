# Reproducing the Gold pilot

Use the pinned macOS environment in [the qualification setup](../README.md) and the released weight with SHA-256 `21eca8a011500dc114d8085c2bfd73d108d9ec9891b042813926e28250f6c1f0`. Run in a fresh checkout from its root. Each attempt has an exclusive output directory. This pilot uses one CPU thread at low priority.

```sh
.venv/bin/python qualification/gold_midgame.py register
.venv/bin/python - <<'PY'
import sys, time
sys.path.insert(0, "qualification")
import gold_midgame as g
g.guard(
    [str(g.ROOT / ".venv/bin/maturin"), "develop", "--release", "--locked", "-m", "engine-py/Cargo.toml"],
    g.DEFAULT, "build", time.monotonic() + 480,
    {"CARGO_BUILD_JOBS": "1", "CARGO_TARGET_DIR": str(g.ROOT / "target/python"), "VIRTUAL_ENV": str(g.ROOT / ".venv")},
)
PY
.venv/bin/python qualification/gold_pilot_run.py
```

The coordinator charges build, frozen-source probe, both fits, greedy evaluation and exact native replay against the same 35-minute deadline. A stopped fit leaves checkpoints and partial decision receipts. Start any reconstruction from the release. An optimizer checkpoint alone omits the sampler, wall ring and live environment frontiers.

Training and probe use independent eight-character native seed streams. The engine allocates a candidate per lane per tick. Only candidates used for natural resets become new games. Two arms share the prescribed candidate stream while visiting different numbers of natural games. For a practice reset the engine selects a natural entry and an independent hidden world. The policy sees only engine observations. Each lineage event records the original root, entry's public digest and new world. Exposure counts optimizer rows before each action, including unfinished trajectories.

Each development chunk stores complete native commands, active masks and expected state digests in `dev/<actor>/*.npz`. To replay a retained tape:

```sh
.venv/bin/python -c 'import sys; sys.path.insert(0,"qualification"); from local_eval import verify; print(verify(sys.argv[1],threads=1))' runs/gold-midgame-v1/dev/frozen/dev_a-0.npz
```

The result file uses 20,000 paired whole-root bootstrap draws. Both actors share the same roots within each comparison. All starts, including early losses, contribute to the denominator. One optimizer seed pair measures the registered change for those fits. See the [signed preflight](PREFLIGHT.md) and [seed manifest](evidence/registration.json).
