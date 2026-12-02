# Reproduce the Gold last-discard comparison

The experiment ran in the project's pinned CPU environment on the Apple M1 Max. Use the existing [local setup](../README.md) and the released SP320M checkpoint. The native extension must come from the matching checkout. The generator checks the checkpoint and signed preflight hashes. The [registration](evidence/registration.json) contains the two complete 192-game panels and resolved public-observation config. Keep those roots reserved for reproducing these results.

The exact measurement source is at local commit `b19d6a6`. The final checkout includes readability edits and the completed evidence. [Executed source hashes](evidence/executed-source-sha256.json)

In a fresh checkout, with the project environment active, run from the repository root.

```sh
.venv/bin/python qualification/last_discard.py run
```

The coordinator writes phase receipts under `runs/gold-last-discard-v1/guards/`. It invokes the native tests, plays and replays the release, selects alternatives, plays and replays the natural hybrid, scores independent worlds, and computes paired intervals. The time limit covers all phases. The coordinator refuses to overwrite an existing run. In the original run the first release attempt stopped on an evaluator row-order assumption; the canonical join uses the seed. A second attempt stopped in the hidden-state fixture because its padded lanes had been sent an illegal dummy action; unused lanes now receive the ordinary actor's legal action. Both attempts preceded frozen choice construction and stayed on the original clock.

To verify the archived native tapes without running search or loading a checkpoint, use the single-threaded native replay in the same environment.

```sh
PYTHONPATH=qualification .venv/bin/python - <<'PY'
from pathlib import Path
from local_eval import verify

folder = Path("qualification/gold-last-discard/evidence")
for actor in ("release", "hybrid"):
    paths = sorted((folder / actor).glob("*.npz"))
    assert len(paths) == 12
    print(actor, sum(verify(path, threads=1) for path in paths), "verified decisions")
PY
```

Each native batch records ordered seed IDs, native commands, active lanes, configuration and per-step post-action digests. The digest covers packed public observations, masks, fallback and terminal fields. NPZ files can be opened with NumPy's `allow_pickle=False`. JSON branch records are gzip-compressed for the repository. Each row names its original root, candidate, within-origin world number, unsigned domain-separated key, decision count and binary endpoints. Selection branches end at blind completion or loss. Scoring branches end at native game termination. Reconstruction batches advance shorter lanes after their snapshots are saved. The selector never reads those padded transitions. Search actions and scores use resampled worlds exclusively. Repeated policies choosing the same discard share the same deterministic branch record. The original uncompressed files and guarded process logs are in the local run directory.
