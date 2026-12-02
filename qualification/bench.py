"""Run synchronized, bounded upstream PPO and verify optimizer checkpoint continuation."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch
from fetch_weights import ensure

ROOT = Path(__file__).resolve().parents[1]


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parameter_difference(left, right):
    names = set(left) & set(right)
    assert names == set(left) == set(right)
    return max(
        float((left[k].double() - right[k].double()).abs().max())
        for k in names
        if left[k].numel()
    )


def read_ckpt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def optimizer_steps(state):
    clocks = {int(x["step"]) for x in state["optim"]["state"].values() if "step" in x}
    assert clocks
    return sorted(clocks)


def run(args):
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this profile")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    torch.set_num_threads(1)
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    weights = ensure(args.weights.resolve())
    release = read_ckpt(weights)
    cfg = release["config"]
    gpu = device == "cuda"
    n, t = (512, 128) if gpu else (8, 8)
    block = n * t
    batch, micro = (8192, 1024) if gpu else (32, 16)
    phase_blocks = (6, 1) if gpu else (2, 1)
    lr = 5e-5
    common = [
        sys.executable,
        "engine-py/python/train_v3.py",
        "--obs-version",
        "5",
        "--device",
        device,
        "--seed",
        "281003",
        "--n-envs",
        str(n),
        "--rollout-len",
        str(t),
        "--threads",
        str(8 if gpu else 2),
        "--batch",
        str(batch),
        "--micro-batch",
        str(micro),
        "--lr",
        str(lr),
        "--lr-warmup-steps",
        "0",
        "--lr-horizon",
        str(sum(phase_blocks) * block),
        "--ema-decay",
        "0.999",
        "--eval-n",
        "1",
        "--eval-every",
        "999999999",
        "--snap-every",
        "999999999",
        "--ckpt-minutes",
        "1",
        "--descriptors",
        "--endless",
        "--env-json",
        cfg["env_json"],
        "--amp",
        "bf16" if gpu else "off",
        "--graph-update" if gpu else "--no-graph",
        "--priority",
        "normal",
    ]
    for name in (
        "d_model",
        "n_layers",
        "n_heads",
        "d_ff",
        "d_trunk",
        "pv_prior",
        "ent_coef",
    ):
        common.extend(["--" + name.replace("_", "-"), str(cfg[name])])
    results = []

    def one(name, path, start, end, resume=None):
        run_dir = out / name
        run_dir.mkdir()  # A previous invocation cannot silently overwrite this run.
        metrics = run_dir / "synchronized.jsonl"
        argv = [
            *common,
            "--run-dir",
            os.path.relpath(run_dir, ROOT),
            "--total-steps",
            str(end),
            "--resume" if resume else "--init-model",
            os.path.relpath(path, ROOT),
        ]
        begin = time.monotonic()
        cpu = 0.0
        rss = 0
        gpu_util = []
        gpu_mib = []
        deadline = begin + (1100 if gpu else 270)
        with (run_dir / "trainer.log").open("w") as log:
            child = subprocess.Popen(
                argv,
                env={
                    **os.environ,
                    "BALATRO_BENCH_RECEIPT": str(metrics),
                    "OMP_NUM_THREADS": "2",
                    "RAYON_NUM_THREADS": str(8 if gpu else 2),
                },
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            proc = psutil.Process(child.pid)
            try:
                while child.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Training phase deadline")
                    try:
                        usage = proc.cpu_times()
                        cpu = max(cpu, usage.user + usage.system)
                        rss = max(rss, proc.memory_info().rss)
                    except psutil.NoSuchProcess:
                        pass
                    if gpu:
                        line = subprocess.check_output(
                            [
                                "nvidia-smi",
                                "--query-gpu=utilization.gpu,memory.used",
                                "--format=csv,noheader,nounits",
                            ],
                            text=True,
                            timeout=6,
                        ).strip()
                        load, memory = map(int, line.split(","))
                        gpu_util.append(load)
                        gpu_mib.append(memory)
                    time.sleep(0.5)
                if child.returncode:
                    raise RuntimeError(
                        f"Trainer exited {child.returncode}: {run_dir / 'trainer.log'}"
                    )
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
        elapsed = time.monotonic() - begin
        rows = [json.loads(line) for line in metrics.read_text().splitlines()]
        assert [q["step"] for q in rows] == list(range(start + block, end + 1, block))
        assert all(
            q["decisions"] == block
            and q["fallback"] == 0
            and all(math.isfinite(q[k]) for k in ("loss_pi", "loss_v", "elapsed_s"))
            for q in rows
        )
        ck = read_ckpt(run_dir / "checkpoints/final.pt")
        old = read_ckpt(path)
        max_change = parameter_difference(old["model"], ck["model"])
        assert max_change > 0 and ck["global_step"] == end and len(ck["ema"]) > 0
        before_steps = optimizer_steps(old) if resume else [0]
        clocks = optimizer_steps(ck)
        assert max(clocks) == max(before_steps) + (end - start) // batch
        assert ck["ema_n"] == (old["ema_n"] if resume else 0) + (end - start) // batch
        warmed = rows[1:] if len(rows) > 1 else []
        snapshot = {
            "name": name,
            "actual_decisions": end - start,
            "wall_s": elapsed,
            "wall_decisions_s": (end - start) / elapsed,
            "measured_updates": rows,
            "steady_decisions_s": sum(x["decisions"] for x in warmed)
            / sum(x["elapsed_s"] for x in warmed)
            if warmed
            else None,
            "cpu_core_seconds_sampled": cpu,
            "mean_used_cores": cpu / elapsed,
            "peak_rss_bytes": rss,
            "gpu_util_samples_pct": gpu_util,
            "nvidia_used_mib": gpu_mib,
            "max_parameter_change": max_change,
            "optimizer_step_before": before_steps,
            "optimizer_step_after": clocks,
            "ema_updates": ck["ema_n"],
            "checkpoint_fields": sorted(ck),
            "checkpoint_sha256": file_sha(run_dir / "checkpoints/final.pt"),
        }
        results.append(snapshot)
        (run_dir / "receipt.json").write_text(json.dumps(snapshot, indent=2) + "\n")
        if args.on_checkpoint:
            args.on_checkpoint()
        return run_dir / "checkpoints/final.pt"

    first = one("fit", weights, 0, phase_blocks[0] * block)
    final = one(
        "resume", first, phase_blocks[0] * block, sum(phase_blocks) * block, True
    )
    compare = None
    if not gpu:
        reference = one("uninterrupted", weights, 0, sum(phase_blocks) * block)
        a, b = map(read_ckpt, (final, reference))
        compare = {
            "global_step": a["global_step"],
            "optimizer_steps_equal": optimizer_steps(a) == optimizer_steps(b),
            "max_abs_param_difference": parameter_difference(a["model"], b["model"]),
        }
    outcome = {
        "device": device,
        "source_sha256": file_sha(weights),
        "gpu": torch.cuda.get_device_name() if gpu else None,
        "torch": torch.__version__,
        "fits": results,
        "local_resume_comparison": compare,
    }
    (out / "benchmark.json").write_text(json.dumps(outcome, indent=2) + "\n")
    if args.on_checkpoint:
        args.on_checkpoint()
    print(out / "benchmark.json", flush=True)
    return outcome


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.on_checkpoint = None
    run(args)


if __name__ == "__main__":
    main()
