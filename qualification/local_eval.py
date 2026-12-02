"""Evaluate the released policy on fresh reproducible roots and replay its commands."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine-py/python"))
import balatro_env as be
import evalkit
import expert_eval
from policy import IP_NTGT, IP_PTR, IP_SUB, IP_TGT, MAX_TGT

CHECKSUM = "21eca8a011500dc114d8085c2bfd73d108d9ec9891b042813926e28250f6c1f0"
FIELDS = (
    "obs_f",
    "obs_i",
    "mask_b",
    "mask_i",
    "terminated",
    "truncated",
    "blind_cleared",
    "fallback",
    "final_ante",
    "final_won",
)


def digest(arrays, active):
    h = hashlib.sha256()
    for name in FIELDS:
        h.update(np.ascontiguousarray(arrays[name][active]).tobytes())
    return h.digest()


class Tape:
    def __init__(self):
        self.commands = []
        self.live = []
        self.checks = []

    def pre(self, vec, arrays, types, ip, active, seeds, steps):
        self.commands.append(
            np.column_stack(
                (
                    types,
                    ip[:, IP_SUB],
                    ip[:, IP_PTR],
                    ip[:, IP_TGT : IP_TGT + MAX_TGT],
                    ip[:, IP_NTGT],
                )
            ).astype(np.int64)
        )
        self.live.append(active.copy())

    def post(self, arrays, active):
        self.checks.append(np.frombuffer(digest(arrays, active), dtype="u1"))


def verify(path, threads=2):
    with np.load(path, allow_pickle=False) as z:
        seeds = z["seeds"].tolist()
        engine = be.BalatroVecEnv(
            len(seeds), json.loads(str(z["config"])), threads=threads
        )
        arrays = engine.buffers()
        engine.reset_arrays(seeds)
        for t, (cmd, live, h) in enumerate(
            zip(z["commands"], z["live"], z["sha256"], strict=True)
        ):
            engine.step_arrays(
                *(
                    np.ascontiguousarray(x)
                    for x in (cmd[:, 0], cmd[:, 1], cmd[:, 2], cmd[:, 3:-1], cmd[:, -1])
                )
            )
            assert digest(arrays, live) == h.tobytes(), f"Replay diverged at step {t}"
        return int(z["live"].sum())


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--white", type=int, default=64)
    ap.add_argument("--gold", type=int, default=32)
    ap.add_argument("--seed-namespace", default="Forkei-transfer-dec02-v1")
    args = ap.parse_args()
    assert hashlib.sha256(args.weights.read_bytes()).hexdigest() == CHECKSUM
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    torch.set_num_threads(3)
    device = torch.device("cpu")
    trained = evalkit.load_policy(str(args.weights), device, 5)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for stake, n in [(1, args.white), (8, args.gold)]:
        seeds = [
            hashlib.sha256(f"{args.seed_namespace}/{i}".encode())
            .hexdigest()[:8]
            .upper()
            for i in range(n)
        ]
        assert len(set(seeds)) == n
        extra = evalkit.eval_env_extra("", trained)
        assert extra == {"obs_version": 5, "auto_order": True}
        cfg = {"unlock_mode": "random", "stake": stake, **extra}
        rows = []
        native = 0
        for start in range(0, n, 32):
            batch = seeds[start : start + 32]
            tape = Tape()
            result, stats = evalkit.run_panel(
                trained,
                batch,
                device=device,
                stake=stake,
                amp_dtype=None,
                guard_moves=-1,
                chunk=len(batch),
                threads=2,
                env_extra=extra,
                trace=tape,
            )
            path = args.out / f"tape-{stake}-{start}.npz"
            np.savez_compressed(
                path,
                seeds=batch,
                config=json.dumps(cfg),
                commands=tape.commands,
                live=tape.live,
                sha256=tape.checks,
            )
            native += verify(path)
            rows.extend(result)
            assert sum(q["steps"] for q in rows) == native
        paired, _, expert_stats = expert_eval.run_panel(
            seeds, stake=stake, threads=2, chunk=32, env_extra=extra
        )
        for label, data in [("released", rows), ("expert", paired)]:
            evalkit.write_rows(data, args.out / f"{label}-{stake}.csv")
        assert len(rows) == len(paired) == n
        assert {r["seed"] for r in rows} == {r["seed"] for r in paired} == set(seeds)
        rows.sort(key=lambda r: r["seed"])
        paired.sort(key=lambda r: r["seed"])
        wins = np.array([r["won"] for r in rows], int)
        control = np.array([r["won"] for r in paired], int)
        diff = wins - control
        ci = np.quantile(
            np.random.default_rng(1202).choice(diff, (20000, n)).mean(1), [0.025, 0.975]
        )
        report[str(stake)] = {
            "n": n,
            "net_wins": int(wins.sum()),
            "expert_wins": int(control.sum()),
            "net_only": int((diff > 0).sum()),
            "expert_only": int((diff < 0).sum()),
            "paired_delta": float(diff.mean()),
            "paired_ci": ci.tolist(),
            "net_native_exactly_replayed": native,
            "net_truncations": sum(int(q["truncated"]) for q in rows),
            "expert_truncations": sum(int(q["truncated"]) for q in paired),
            "expert_illegal": expert_stats["illegal"],
            "net_stats_last_batch": stats,
        }
        print(json.dumps(report[str(stake)], default=str), flush=True)
    report["parameters"] = sum(p.numel() for p in trained.parameters())
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )


if __name__ == "__main__":
    main()
