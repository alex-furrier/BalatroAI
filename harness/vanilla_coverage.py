"""Summarize a vanilla_fuzz.py output directory (one campaign per directory)."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def summarize(cases):
    commands = Counter()
    coverage = defaultdict(set)
    mismatches = {}
    starts = []
    stops = Counter()
    for case in cases:
        name = case["name"]
        actions = case["actions"]
        if not actions or actions[0]["cmd"] != "new_run":
            raise ValueError(f"{name}: missing initial state")
        commands.update(a["cmd"] for a in actions[1:])
        for kind, keys in case["coverage"].items():
            coverage[kind].update(keys)
        if "diff" in case:
            if len(actions) == 1:
                starts.append(name)
            else:
                mismatches[name] = [len(actions) - 1, sorted(case["diff"])]
        else:
            stops[case.get("stop", "script complete")] += 1
    compared = sum(commands.values())
    return {
        "cases": len(cases),
        "start_mismatches": starts,
        "stops": stops,
        "compared": compared,
        "matched": compared - len(mismatches),
        "mismatches": mismatches,
        "commands": commands,
        "distinct": {k: len(v) for k, v in coverage.items()},
        "coverage": {k: sorted(v) for k, v in coverage.items()},
        "case_seconds": sum(c["seconds"] for c in cases),
    }


if __name__ == "__main__":
    records = [
        json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))
    ]
    if not records:
        raise SystemExit("no case files")
    games = [r for r in records if r["name"].startswith("DF")]
    probes = [r for r in records if not r["name"].startswith("DF")]
    print(
        json.dumps(
            {"A": summarize(games), "B": summarize(probes), "all": summarize(records)},
            indent=2,
            sort_keys=True,
        )
    )
