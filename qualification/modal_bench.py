"""Single-use CUDA qualification. Import and --offline make no service calls."""

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]
UPSTREAM = "227a83b75a53a277c4aeac2636b6c3f3a01fe823"
BASE = "rust@sha256:1d33950f982ca6411f5e0ee4850be46e03f066f1a9efaeb41922a0e59497c9c2"
MOUNT = "/bench-data"
RUN_ID = "forkei-v01-l40s-qualification-01"
GPU = "L40S"
GPU_SECONDS = 1500
CPU_CORES = 8
MEM_MIB = 16384
COPY = (
    "engine-py/python/train_v3.py",
    "qualification/modal_bench.py",
    "qualification/bench.py",
    "qualification/host_guard.py",
    "qualification/local_eval.py",
    "qualification/parity.py",
    "qualification/fetch_weights.py",
    "qualification/pyproject.toml",
    "qualification/uv.lock",
    "qualification/uv.toml",
    "qualification/evidence/tape-1-0.npz",
    "qualification/evidence/fp32-reference.json",
)

app = modal.App("balatro-forkei-qualification")
volume = modal.Volume.from_name(
    "balatro-forkei-qualification-v1", create_if_missing=True
)
image = (
    modal.Image.from_registry(BASE, add_python="3.12")
    .apt_install("git", "pkg-config", "build-essential")
    .pip_install("uv==0.11.29")
    .run_commands(
        "git clone https://github.com/Forkei/BalatroAI.git /opt/fork",
        f"git -C /opt/fork checkout --detach {UPSTREAM}",
    )
    .workdir("/opt/fork")
)
for filename in COPY:
    image = image.add_local_file(HERE / filename, "/opt/fork/" + filename, copy=True)
image = image.env(
    {
        "UV_PROJECT_ENVIRONMENT": "/opt/fork/.venv",
        "PYTHONPATH": "/opt/fork",
        "CARGO_BUILD_JOBS": "2",
    }
).run_commands(
    "uv sync --config-file qualification/uv.toml --project qualification --locked --python 3.12.13 --no-install-project",
    "cd engine-py && VIRTUAL_ENV=/opt/fork/.venv /opt/fork/.venv/bin/maturin develop --release --locked",
    ".venv/bin/python qualification/fetch_weights.py /opt/fork/balatroai-net-SP320M.pt",
)


@app.function(
    image=image,
    gpu=GPU,
    cpu=(CPU_CORES, CPU_CORES),
    memory=(MEM_MIB, MEM_MIB),
    volumes={MOUNT: volume},
    timeout=GPU_SECONDS,
    startup_timeout=300,
    retries=0,
    min_containers=0,
    max_containers=1,
    buffer_containers=0,
    scaledown_window=2,
    include_source=False,
    serialized=True,
)
def cuda_job():
    import subprocess

    dest = Path(MOUNT) / RUN_ID
    completion = dest / "complete.json"
    if completion.exists():
        return json.loads(completion.read_text())
    dest.mkdir(exist_ok=True, parents=True)
    # A replacement container encountering a preempted attempt exits before new training.
    with (dest / "attempt.json").open("x") as marker:
        json.dump({"started_epoch": time.time(), "upstream": UPSTREAM}, marker)
    volume.commit()
    root = Path("/opt/fork")
    py = str(root / ".venv/bin/python")
    weights = str(root / "balatroai-net-SP320M.pt")
    subprocess.run(
        [
            py,
            "qualification/parity.py",
            "--device",
            "cuda",
            "--weights",
            weights,
            "--out",
            str(dest / "parity.json"),
        ],
        check=True,
        cwd=root,
        timeout=120,
    )
    volume.commit()
    import hashlib

    deadline = time.monotonic() + 1250
    verified = {}
    for profile in ("matched", "native"):
        run_dir = dest / profile
        args = [
            py,
            "qualification/bench.py",
            "--profile",
            profile,
            "--device",
            "cuda",
            "--weights",
            weights,
            "--out",
            str(run_dir),
        ]
        child = subprocess.Popen(args, cwd=root, start_new_session=True)
        committed = set()
        try:
            while child.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Shared GPU time limit")
                for receipt in run_dir.glob("*/receipt.json"):
                    if receipt not in committed:
                        volume.commit()
                        committed.add(receipt)
                time.sleep(2)
            if child.returncode:
                raise RuntimeError(f"{profile} returned {child.returncode}")
        finally:
            if child.poll() is None:
                import os
                import signal

                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            volume.commit()
        volume.reload()
        report = json.loads((run_dir / "benchmark.json").read_text())
        verified[profile] = {}
        for phase in report["fits"]:
            with (run_dir / phase["name"] / "checkpoints/final.pt").open("rb") as src:
                actual = hashlib.file_digest(src, "sha256").hexdigest()
            if actual != phase["checkpoint_sha256"]:
                raise RuntimeError("Persisted checkpoint differs")
            verified[profile][phase["name"]] = actual
    completion.write_text(json.dumps(verified) + "\n")
    volume.commit()
    return verified


@app.local_entrypoint()
def main():
    print(cuda_job.remote())


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--offline"]:
        raise SystemExit("Use --offline to validate the descriptor locally.")
    assert all((HERE / p).is_file() for p in COPY)
    assert len(set(COPY)) == len(COPY)
    assert not any("runs/" in p or p.endswith((".pt", ".so", ".jkr")) for p in COPY)
    print(
        json.dumps(
            {
                "gpu": GPU,
                "seconds": GPU_SECONDS,
                "cpu": CPU_CORES,
                "memory_mib": MEM_MIB,
                "upstream": UPSTREAM,
                "base": BASE,
                "source_files": COPY,
            },
            indent=2,
        )
    )
