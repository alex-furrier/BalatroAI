"""Export only the release, a verified PPO resume checkpoint, and their receipts."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

from fetch_weights import SHA


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def add_bytes(archive, name, value):
    data = value.encode()
    item = tarfile.TarInfo(name)
    item.size = len(data)
    item.mode = 0o644
    archive.addfile(item, io.BytesIO(data))


def export(weights, run, out):
    result = json.loads((run / "benchmark.json").read_text())
    phase = next(row for row in result["fits"] if row["name"] == "resume")
    files = {
        "release/balatroai-net-SP320M.pt": weights,
        "training/final.pt": run / "resume/checkpoints/final.pt",
        "receipts/benchmark.json": run / "benchmark.json",
        "receipts/resume-config.json": run / "resume/config.json",
        "receipts/fit.json": run / "fit/receipt.json",
        "receipts/resume.json": run / "resume/receipt.json",
    }
    sums = {name: sha(path) for name, path in files.items()}
    if (
        sums["release/balatroai-net-SP320M.pt"] != SHA
        or sums["training/final.pt"] != phase["checkpoint_sha256"]
    ):
        raise ValueError(
            "Source files disagree with verified release or training receipt"
        )
    manifest = {
        "format": 1,
        "source": "227a83b75a53a277c4aeac2636b6c3f3a01fe823",
        "model_source": "Forkei/BalatroAI v0.1.0",
        "device": result["device"],
        "step": phase["measured_updates"][-1]["step"],
        "adam_steps": phase["optimizer_step_after"],
        "ema_updates": phase["ema_updates"],
        "checkpoint_fields": phase["checkpoint_fields"],
        "scheduler": "global_step plus config warmup / horizon; no separate scheduler tensor",
        "rng_and_live_environment_saved": False,
        "same_backend_exact_training_resume": False,
        "file_sha256": sums,
    }
    payload = json.dumps(manifest, indent=2) + "\n"
    sums = {**sums, "state-manifest.json": hashlib.sha256(payload.encode()).hexdigest()}
    with (
        out.open("xb") as dest,
        tarfile.open(fileobj=dest, mode="w:gz", compresslevel=3) as archive,
    ):
        for name, path in files.items():
            item = tarfile.TarInfo(name)
            item.size = path.stat().st_size
            item.mode = 0o644
            with path.open("rb") as src:
                archive.addfile(item, src)
        add_bytes(archive, "state-manifest.json", payload)
        add_bytes(
            archive,
            "SHA256SUMS",
            "".join(f"{digest}  {name}\n" for name, digest in sums.items()),
        )
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(export(a.weights, a.run, a.out), indent=2))
