"""Run or reproduce the preregistered Gold pilot on a personal Mac at background priority."""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "runs/gold-midgame-v1"
N = 32
TOTAL = 65536
PROBE = 16384
OPT_SEED = 1202307
WALL_SEED = 202612023
WEIGHTS = ROOT / "runs/weights/balatroai-net-SP320M.pt"
SHA = "21eca8a011500dc114d8085c2bfd73d108d9ec9891b042813926e28250f6c1f0"
GOLD = {
    "obs_version": 5,
    "stake": 8,
    "deck": "red",
    "unlock_mode": "random",
    "auto_order": True,
    "auto_card_order": True,
    "ordered_targets": True,
    "reward_blind_base": 0,
    "reward_boss_extra": 0,
    "reward_loss_frac_scale": 0,
    "reward_win_bonus": 1,
    "reward_post_goal_ante": 0,
}
WALL = {
    "prob": 0.25,
    "stakes": [8],
    "antes": [3, 6],
    "take": 1.0,
    "cap": 1024,
    "resample": True,
    "seed": WALL_SEED,
}


def sha(p):
    with p.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def write(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def roots(prefix, seed, n):
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def encode(x):
        suffix = []
        for _ in range(7):
            x, k = divmod(x, 36)
            suffix.append(chars[k])
        return prefix + "".join(reversed(suffix))

    return [encode(x) for x in random.Random(seed).sample(range(36**7), n)]


def register(out):
    streams = {
        "probe": roots("U", 1202305, PROBE + N),
        "train": roots("T", 1202306, TOTAL + N),
        "dev_a": roots("V", 1202308, 128),
        "dev_b": roots("W", 1202309, 128),
    }
    old = set()
    for file in (ROOT / "qualification/evidence").rglob("released-*.csv"):
        with file.open() as src:
            old.update(r["seed"] for r in csv.DictReader(src))
    all_seeds = [s for stream in streams.values() for s in stream]
    assert len(set(all_seeds)) == len(all_seeds) and not old.intersection(all_seeds)
    for k, v in streams.items():
        f = out / "splits" / (k + ".json")
        if f.exists():
            assert json.loads(f.read_text()) == v
        else:
            write(f, v)
    run = {
        "origin_streams": {
            k: {"count": len(v), "sha256": sha(out / "splits" / (k + ".json"))}
            for k, v in streams.items()
        },
        "protected_roots_checked": len(old),
        "weights_sha256": sha(WEIGHTS),
        "optimizer_seed": OPT_SEED,
        "training_decisions_per_arm": TOTAL,
        "gold": GOLD,
        "wall": WALL,
        "eval": "raw final.pt; 128+128 paired natural Gold, greedy and guard disabled",
    }
    assert run["weights_sha256"] == SHA
    write(out / "registration.json", run)


def probe(out):
    import numpy as np
    import torch
    from local_eval import IP_NTGT, IP_PTR, IP_SUB, IP_TGT, MAX_TGT, be, evalkit
    from policy import IP_TYPE
    from trajectory_audit import TrajectoryAudit

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(OPT_SEED)
    policy = evalkit.load_policy(str(WEIGHTS), torch.device("cpu"), 5)
    vec = be.BalatroVecEnv(N, {**GOLD, "wall_starts": WALL}, threads=1)
    arr = vec.buffers()
    d = out / "probe"
    d.mkdir()
    lineage = TrajectoryAudit(vec, arr, out / "splits/probe.json", d, N, PROBE)
    obs = evalkit.P.obs_dict(arr["obs_f"], arr["obs_i"])
    with torch.inference_mode():
        for _ in range(PROBE // N):
            lineage.before()
            ts = {
                k: torch.from_numpy(arr[k])
                for k in ("obs_f", "obs_i", "mask_b", "mask_i")
            }
            k = evalkit.pick_k(
                int(evalkit.token_counts_np(obs).max()), policy.k_buckets
            )
            with policy.with_ext(evalkit.pick_ext(evalkit.needy_count_np(obs), N)):
                ip, _ = policy.act_packed(
                    evalkit.P.obs_dict(ts["obs_f"], ts["obs_i"]),
                    evalkit.P.mask_dict(ts["mask_b"], ts["mask_i"]),
                    False,
                    k_tokens=k,
                )
            ip = ip.numpy()
            vec.step_arrays(
                *(
                    np.ascontiguousarray(a)
                    for a in (
                        ip[:, IP_TYPE],
                        ip[:, IP_SUB],
                        ip[:, IP_PTR],
                        ip[:, IP_TGT : IP_TGT + MAX_TGT],
                        ip[:, IP_NTGT],
                    )
                )
            )
            assert not arr["fallback"].any()
            lineage.after(obs)
    lineage.flush()


def eligibility(d):
    x = json.loads((d / "exposure.json").read_text())
    events = [json.loads(s) for s in (d / "lineage.jsonl").read_text().splitlines()]
    t = [e for e in events if e["type"] == "take"]
    r = [e for e in events if e["type"] == "restore"]
    used = set(e["entry"] for e in r)
    practice = sum(
        v for k, v in x["rows_by_source_ante"].items() if k.startswith("practice-")
    )
    hist = {str(a): sum(e["ante"] == a for e in r) for a in range(3, 7)}
    return {
        "restores": len(r),
        "restored_antes": hist,
        "restored_natural_roots": len({e["source_root"] for e in r}),
        "taken_origins": len({e["root"] for e in t}),
        "distinct_restored_entries": len(used),
        "public_joker_boards": len(
            {tuple(sorted(e["joker_ids"])) for e in t if e["entry"] in used}
        ),
        "nonstandard_size_restores": sum(
            e["deck_size"] != 52 for e in t if e["entry"] in used
        ),
        "practice_decisions": practice,
        "practice_fraction": practice / x["steps"],
        "effective_entries_by_rows": x["effective_entries_by_rows"],
    }


def training_cmd(out, arm, *, total=TOTAL, seed=OPT_SEED, origin_stream='train'):
    cfg = {**GOLD}
    if arm == "practice":
        cfg["wall_starts"] = WALL
    args = [
        "engine-py/python/train_v3.py",
        "--device",
        "cpu",
        "--obs-version",
        "5",
        "--descriptors",
        "--n-envs",
        "32",
        "--rollout-len",
        "128",
        "--threads",
        "1",
        "--torch-threads",
        "1",
        "--batch",
        "512",
        "--micro-batch",
        "64",
        "--n-epochs",
        "1",
        "--total-steps",
        str(total),
        "--seed",
        str(seed),
        "--lr",
        "0.00001",
        "--lr-warmup-steps",
        "0",
        "--lr-final-frac",
        "1",
        "--lr-horizon",
        str(total),
        "--gamma",
        "0.999",
        "--gae-lambda",
        "0.95",
        "--ent-coef",
        "0.003",
        "--clip-coef",
        "0.2",
        "--target-kl",
        "0",
        "--ema-decay",
        "0.999",
        "--stake",
        "8",
        "--deck",
        "red",
        "--curr-prob",
        "0",
        "--no-graph",
        "--amp",
        "off",
        "--priority",
        "normal",
        "--ckpt-minutes",
        "1",
        "--snap-every",
        str(total),
        "--external-evaluation",
        "--origin-stream",
        str((out / "splits" / (origin_stream + ".json")).relative_to(ROOT)),
        "--init-model",
        str(WEIGHTS.relative_to(ROOT)),
        "--run-dir",
        str((out / arm).relative_to(ROOT)),
        "--env-json",
        json.dumps(cfg),
        "--d-model",
        "256",
        "--n-layers",
        "4",
        "--n-heads",
        "8",
        "--d-ff",
        "1024",
        "--d-trunk",
        "1024",
        "--pv-prior",
        "64",
    ]
    return [sys.executable, *args]


def evaluate(out, actor):
    import numpy as np
    import torch
    from local_eval import Tape, evalkit, verify

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    path = WEIGHTS if actor == "frozen" else out / actor / "checkpoints/final.pt"
    model = evalkit.load_policy(str(path), device, 5)
    extra = evalkit.eval_env_extra("", model)
    assert extra == {"obs_version": 5, "auto_order": True}
    dest = out / "dev" / actor
    dest.mkdir(parents=True)

    class AuditTape(Tape):
        def __init__(self):
            super().__init__()
            self.clears = [[] for _ in range(N)]
            self.edit_count = np.zeros(N, int)
            self.use_count = np.zeros(N, int)
            self.use_opportunities = np.zeros(N, int)

        def pre(self, vec, arrays, types, ip, active, seeds, steps):
            from strategy_audit import deck

            super().pre(vec, arrays, types, ip, active, seeds, steps)
            self.obs = evalkit.P.obs_dict(arrays["obs_f"], arrays["obs_i"])
            self.blind = self.obs["global_ids"][:, 1].copy()
            self.ante = np.rint(self.obs["global"][:, 17] * 8).astype(int)
            self.deck_pre = deck(self.obs)
            self.item = np.isin(
                types,
                [
                    evalkit.ACTION_NAMES.index(v)
                    for v in ("buy", "buy_and_use", "pick_pack_card", "use_consumable")
                ],
            )
            use = evalkit.ACTION_NAMES.index("use_consumable")
            mask = evalkit.P.mask_dict(
                arrays["mask_b"], arrays["mask_i"], int_dtype=None
            )["action_type_mask"]
            self.use_count += (types == use) & active
            self.use_opportunities += mask[:, use] & active

        def post(self, arrays, active):
            from strategy_audit import deck

            super().post(arrays, active)
            for i in np.flatnonzero(active & arrays["blind_cleared"].astype(bool)):
                if evalkit.BLIND_KEYS[self.blind[i] - 1] not in ("bl_small", "bl_big"):
                    self.clears[i].append(int(self.ante[i]))
            size, known, sig = self.deck_pre
            new, valid, after = deck(self.obs)
            terminal = arrays["terminated"].astype(bool) | arrays["truncated"].astype(
                bool
            )
            self.edit_count += (
                active
                & self.item
                & ~terminal
                & ((new != size) | (known & valid & np.any(sig != after, axis=1)))
            )

    for panel in ("dev_a", "dev_b"):
        behavior = []
        seeds = json.loads((out / "splits" / (panel + ".json")).read_text())
        rows = []
        for start in range(0, len(seeds), N):
            batch = seeds[start : start + N]
            tape = AuditTape()
            r, stats = evalkit.run_panel(
                model,
                batch,
                device=device,
                stake=8,
                deck="red",
                amp_dtype=None,
                guard_moves=-1,
                chunk=N,
                threads=1,
                env_extra=extra,
                trace=tape,
            )
            assert not stats.get("env_fallbacks", 0) and all(
                not q["truncated"] for q in r
            )
            f = dest / f"{panel}-{start}.npz"
            np.savez_compressed(
                f,
                seeds=batch,
                config=json.dumps(
                    {"unlock_mode": "random", "stake": 8, "deck": "red", **extra}
                ),
                commands=tape.commands,
                live=tape.live,
                sha256=tape.checks,
            )
            assert verify(f, threads=1) == sum(q["steps"] for q in r)
            rows.extend(r)
            for i, seed in enumerate(batch):
                behavior.append(
                    {
                        "seed": seed,
                        "boss_antes": tape.clears[i],
                        "edit_count": int(tape.edit_count[i]),
                        "uses": int(tape.use_count[i]),
                        "legal_use_decisions": int(tape.use_opportunities[i]),
                    }
                )
        write(dest / (panel + "-behavior.json"), behavior)
        assert len(rows) == len(seeds) and {q["seed"] for q in rows} == set(seeds)
        evalkit.write_rows(rows, dest / (panel + ".csv"))
    write(
        dest / "actor.json",
        {"checkpoint": str(path.relative_to(ROOT)), "sha256": sha(path)},
    )


def guard(command, out, label, deadline, env=None):
    import psutil
    from host_guard import host_state, physical_footprint

    def readings():
        pressure, thermal = host_state()
        return {
            "pressure": pressure,
            "thermal": thermal,
            "available_bytes": psutil.virtual_memory().available,
            "disk_free_bytes": shutil.disk_usage(out).free,
        }

    def ok(m):
        return (
            m["pressure"] == 1
            and m["thermal"] == 0
            and m["available_bytes"] >= 8 * 2**30
            and m["disk_free_bytes"] >= 15 * 2**30
        )

    m = readings()
    if not ok(m):
        raise RuntimeError(f"Host preflight blocked {label}: {m}")
    path = out / "guards" / (label + ".json")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    start = time.monotonic()
    peak = 0
    maxbusy = 0
    slow = 0
    runtime = {
        **os.environ,
        **(env or {}),
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
        "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1",
        "PYTHONUNBUFFERED": "1",
    }
    argv = ["/usr/sbin/taskpolicy", "-c", "utility", "/usr/bin/nice", "-n", "15", *command]
    status = "running"
    bad = None
    with (path.with_suffix(".log")).open("x") as log:
        child = subprocess.Popen(
            argv,
            cwd=ROOT,
            env=runtime,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        p = psutil.Process(child.pid)
        psutil.cpu_percent()
        try:
            while child.poll() is None:
                time.sleep(2)
                m = readings()
                busy = psutil.cpu_percent()
                try:
                    desc = [p, *p.children(recursive=True)]
                    foot = sum(physical_footprint(q.pid) or 0 for q in desc)
                    rss = sum(q.memory_info().rss for q in desc)
                except psutil.NoSuchProcess:
                    continue
                peak = max(peak, foot, rss)
                maxbusy = max(maxbusy, busy)
                slow = slow + 1 if busy >= 90 else 0
                if (
                    not ok(m)
                    or peak > 8 * 2**30
                    or slow >= 5
                    or time.monotonic() > deadline
                ):
                    bad = {
                        **m,
                        "busy": busy,
                        "footprint": foot,
                        "rss": rss,
                        "deadline": time.monotonic() > deadline,
                    }
                    raise RuntimeError(f"Host/time guard {label}: {bad}")
            if child.returncode:
                raise RuntimeError(
                    f"{label} exited {child.returncode}; see {path.with_suffix('.log')}"
                )
            status = "completed"
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            write(
                path,
                {
                    "status": status
                    if child.returncode == 0 and bad is None
                    else "stopped",
                    "wall_s": time.monotonic() - start,
                    "peak_bytes": peak,
                    "max_system_cpu_percent": maxbusy,
                    "last_host": m,
                    "guard_trigger": bad,
                    "returncode": child.returncode,
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["register", "probe", "evaluate", "evaluate-all"])
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--actor", choices=["frozen", "natural", "practice"])
    a = p.parse_args()
    if a.action == "register":
        register(a.out)
    elif a.action == "probe":
        probe(a.out)
    elif a.action == "evaluate-all":
        for actor in ("frozen", "natural", "practice"):
            evaluate(a.out, actor)
    else:
        evaluate(a.out, a.actor)
