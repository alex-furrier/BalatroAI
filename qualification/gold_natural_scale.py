"""Registered two-seed natural Gold PPO learning-dose experiment."""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import gold_midgame as g
from gold_pilot_run import validate_model

OUT = g.ROOT / "runs/gold-natural-scale-v1"
FITS = {"fit_a": 2026120211, "fit_b": 2026120212}
TOTAL = 262144
PANELS = ("dev_a", "dev_b")
ACTORS = ("frozen", *FITS)
SPLITS = {
    "fit_a": ("J", 2026120201, TOTAL + g.N),
    "fit_b": ("K", 2026120202, TOTAL + g.N),
    "dev_a": ("L", 2026120203, 256),
    "dev_b": ("M", 2026120204, 256),
}
REVIEW = g.ROOT / "qualification/gold-natural-scale/PREFLIGHT.md"


def command(out, fit):
    return g.training_cmd(out, fit, total=TOTAL, seed=FITS[fit], origin_stream=fit)


def register(out):
    old = set()
    for f in (g.ROOT / "qualification/evidence").rglob("released-*.csv"):
        with f.open() as src:
            old.update(row["seed"] for row in csv.DictReader(src))
    # Reconstruct all prior planned streams even on a portable checkout.
    for spec in (("U", 1202305, 16416), ("T", 1202306, 65568),
                 ("V", 1202308, 128), ("W", 1202309, 128)):
        old.update(g.roots(*spec))
    for f in (g.ROOT / "qualification/gold-midgame/evidence").glob("*/lineage.jsonl"):
        old.update(e["world"] for e in map(json.loads, f.read_text().splitlines()) if "world" in e)
    streams = {name: g.roots(*spec) for name, spec in SPLITS.items()}
    all_roots = {root for roots in streams.values() for root in roots}
    assert len(all_roots) == sum(map(len, streams.values())) and not old.intersection(all_roots)
    hashes = {}
    for key, roots in streams.items():
        p = out / "splits" / (key + ".json")
        if p.exists():
            assert json.loads(p.read_text()) == roots
        else:
            g.write(p, roots)
        hashes[key] = {"count": len(roots), "sha256": g.sha(p), "prefix_and_generator": SPLITS[key][:2]}
    assert g.sha(g.WEIGHTS) == g.SHA
    assert g.sha(REVIEW) == "9289aa34a76e85f6c4162139cb7a4f20ea4651ac456b97d25e03f5f2c394fad7"
    config = {
        "roots": hashes, "old_unique_identifiers_excluded": len(old),
        "release_sha256": g.SHA, "review_sha256": g.sha(REVIEW),
        "train": {fit: command(out, fit)[1:] for fit in FITS}, "gold": g.GOLD,
        "eval": "512 natural Gold Red roots; v5 FP32 greedy, native ordering, guard -1, raw finals",
        "primary": "Joint root bootstrap mean of two fit wins minus release; independently stratify by panel",
        "advance_to_new_confirmation": "Both pooled win deltas positive, mean at least 3 pp, joint CI lower endpoint positive, mean named boss-six delta nonnegative",
        "guard_minutes": 55,
    }
    f = out / "registration.json"
    if f.exists():
        assert json.loads(f.read_text()) == json.loads(json.dumps(config))
    else:
        g.write(f, config)


def game_rows(out, actor, panel):
    d = out / "dev" / actor
    behavior = {r["seed"]: r for r in json.loads((d / (panel + "-behavior.json")).read_text())}
    seeds = json.loads((out / "splits" / (panel + ".json")).read_text())
    with (d / (panel + ".csv")).open() as f:
        rows = {r["seed"]: r for r in csv.DictReader(f)}
    assert len(seeds) == len(rows) == len(behavior) == 256 and set(seeds) == set(rows) == set(behavior)
    games = [dict(rows[s], **{k: v for k, v in behavior[s].items() if k != "seed"}) for s in seeds]
    assert all((8 in x["boss_antes"]) == bool(int(x["won"])) and not int(x["truncated"]) for x in games)
    return games


def summarize(games):
    return {
        "n": len(games), "wins": sum(int(r["won"]) for r in games),
        "boss_clears": [sum(b in r["boss_antes"] for r in games) for b in range(1, 9)],
        "truncated": sum(int(r["truncated"]) for r in games),
        "decisions_replayed": sum(int(r["steps"]) for r in games),
        "loss_ante": dict(Counter(r["final_ante"] for r in games if not int(r["won"]))),
        "loss_blind": dict(Counter(r["last_blind"] for r in games if not int(r["won"]))),
        "edit_roots": sum(r["edit_count"] > 0 for r in games),
        "deck_edits": sum(r["edit_count"] for r in games),
        "uses": sum(r["uses"] for r in games),
        "legal_use_decisions": sum(r["legal_use_decisions"] for r in games),
    }


def results(out):
    import numpy as np

    data = {a: {p: game_rows(out, a, p) for p in PANELS} for a in ACTORS}
    counts = {}
    for a, groups in data.items():
        pooled = groups["dev_a"] + groups["dev_b"]
        counts[a] = {p: summarize(games) for p, games in {**groups, "combined": pooled}.items()}
    arrays = {}
    for p in PANELS:
        endpoints = np.stack([np.asarray([[b in r["boss_antes"] for b in range(1, 9)]
                                           for r in data[a][p]], dtype=np.int8) for a in ACTORS], axis=1)
        deltas = endpoints[:, 1:] - endpoints[:, :1]
        arrays[p] = np.concatenate([deltas, deltas.mean(axis=1, keepdims=True)], axis=1)
    pooled = np.concatenate([arrays[p] for p in PANELS])
    rng = np.random.default_rng(1202301)
    draws = []
    for _ in range(200):
        per_panel = [arrays[p][rng.integers(256, size=(100, 256))].mean(axis=1) for p in PANELS]
        draws.append((per_panel[0] + per_panel[1]) / 2)
    ci = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    contrast = {}
    for k, arm in enumerate((*FITS, "mean")):
        contrast[arm] = [
            {"boss": b+1, "delta": pooled[:, k, b].mean(), "ci95": ci[:, k, b].tolist(),
             **({"fit_only": int((pooled[:, k, b] > 0).sum()), "release_only": int((pooled[:, k, b] < 0).sum())}
                if arm in FITS else {})} for b in range(8)
        ]
    win = contrast["mean"][7]
    passed = (all(contrast[k][7]["delta"] > 0 for k in FITS) and win["delta"] >= 0.03
              and win["ci95"][0] > 0 and contrast["mean"][5]["delta"] >= 0)
    g.write(out / "results.json", {"counts": counts, "paired_vs_release": contrast,
                                  "fund_fresh_confirmation": bool(passed)})


def run(out):
    register(out)
    start = time.time()
    deadline = time.monotonic() + 55 * 60
    with (out / "coordinator-start.json").open("x") as f:
        json.dump({"start_epoch": start, "budget_seconds": 3300}, f)
    fits = {}
    for fit in FITS:
        if fits:
            first_seconds = json.loads((out / "guards/fit_a.json").read_text())["wall_s"]
            prior_eval = g.ROOT / "qualification/gold-midgame/evidence/guards/evaluation.json"
            evaluation_reserve = 2 * json.loads(prior_eval.read_text())["wall_s"] + 60
            if deadline - time.monotonic() < first_seconds + evaluation_reserve:
                raise RuntimeError("Measured second-fit and evaluation time exceeds the remaining cap")
        g.guard(command(out, fit), out, fit, deadline, {"BALATRO_BENCH_RECEIPT": str(out / fit / "updates.jsonl")})
        fits[fit] = validate_model(out, fit, expected_decisions=TOTAL)
        g.write(out / "fits.json", fits)
    g.guard([sys.executable, __file__, "evaluate", "--out", str(out)], out, "evaluation", deadline)
    results(out)
    g.write(out / "complete.json", {"elapsed_s": time.time()-start, "result_sha256": g.sha(out / "results.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["register", "run", "evaluate", "results"])
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.action == "evaluate":
        for who in ACTORS:
            g.evaluate(args.out, who)
    else:
        {"register": register, "run": run, "results": results}[args.action](args.out)
