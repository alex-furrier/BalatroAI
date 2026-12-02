"""Summarize the recorded paired Gold experiment without rerunning the actors."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def wilson(wins, starts):
    z = 1.959963984540054
    p = wins / starts
    d = 1 + z**2 / starts
    center = (p + z**2 / (2 * starts)) / d
    radius = z * math.sqrt(p * (1 - p) / starts + z**2 / (4 * starts**2)) / d
    return [center - radius, center + radius]


def source_detail(run):
    events = [json.loads(line) for line in (run / "lineage.jsonl").read_text().splitlines()]
    taken = {e["entry"]: e for e in events if e["type"] == "take"}
    restored = {e["entry"] for e in events if e["type"] == "restore"}
    terminals = Counter()
    for e in events:
        if e["type"] in ("natural", "restore"):
            source = "practice" if e["completed_entry"] is not None else "natural"
            outcome = "truncated" if e["truncated"] else "won" if e["won"] else "lost"
            terminals[f"{source}_{outcome}"] += 1
    with (run / "progress.csv").open() as f:
        updates = list(csv.DictReader(f))
    guards = json.loads((run.parent / "guards" / (run.name + ".json")).read_text())
    return {
        "terminal_outcomes": dict(terminals),
        "mean_recorded_block_metrics": {
            k: sum(float(r[k]) for r in updates) / len(updates)
            for k in ("entropy", "approx_kl", "clipfrac", "explained_var")
        },
        "sampled_rows_per_second_including_worker_startup_and_checkpoints":
            int(updates[-1]["global_step"]) / guards["wall_s"],
        "distinct_restored_entries_with_enhancement": sum(any(taken[i]["enhancements"]) for i in restored),
        "unique_joker_ids_on_restored_entries": sorted({j for i in restored for j in taken[i]["joker_ids"]}),
        "sources": {f.name: digest(f) for f in (
            run / "lineage.jsonl", run / "exposure.json", run / "updates.jsonl",
            run / "progress.csv", run / "config.json", run / "checkpoints/final.pt",
        )},
    }


def summarize(run):
    result = json.loads((run / "results.json").read_text())
    fits = {name: source_detail(run / name) for name in ("natural", "practice")}
    win_intervals = {
        panel: {a: wilson(d["wins"], d["n"]) for a, d in actors.items()}
        for panel, actors in result["counts"].items()
    }
    p = result["comparisons"]["combined"]["practice-natural"]["8"]
    m = p["left_only"] + p["right_only"]
    tail = sum(math.comb(m, k) for k in range(min(p["left_only"], p["right_only"]) + 1))
    return {
        "fits": fits, "wilson_win_intervals": win_intervals,
        "primary_exact_two_sided_paired_sign_p": min(1, 2 * tail / 2**m),
        "tapes": {str(f.relative_to(run)): digest(f) for f in sorted((run / "dev").glob("*/*.npz"))},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.run), indent=2, sort_keys=True))
