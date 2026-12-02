"""Sequential, gated coordinator for the Gold midgame comparison."""

import csv
import json
import sys
import time
from collections import Counter

import gold_midgame as g


def phase(out, action, name, deadline, actor=None):
    cmd = [sys.executable, "qualification/gold_midgame.py", action, "--out", str(out)]
    if actor:
        cmd += ["--actor", actor]
    g.guard(cmd, out, name, deadline)


def validate_model(out, arm, *, expected_decisions=g.TOTAL):
    import numpy as np
    import torch
    from bench import optimizer_steps, parameter_difference

    torch.set_num_threads(1)
    d = out / arm
    expected_blocks, remainder = divmod(expected_decisions, 4096)
    assert expected_blocks and not remainder
    expected_updates = expected_blocks * 8
    ck = torch.load(d / "checkpoints/final.pt", map_location="cpu", weights_only=True)
    old = torch.load(g.WEIGHTS, map_location="cpu", weights_only=True)
    diff = parameter_difference(ck["model"], old["model"])
    assert diff > 0 and all(torch.isfinite(v).all() for v in ck["model"].values())
    assert (
        optimizer_steps(ck) == [expected_updates]
        and ck["ema_n"] == expected_updates
        and ck["global_step"] == expected_decisions
    )
    rows = [json.loads(s) for s in (d / "updates.jsonl").read_text().splitlines()]
    assert len(rows) == expected_blocks and all(
        q["decisions"] == 4096
        and q["fallback"] == 0
        and all(np.isfinite(q[k]) for k in ("loss_pi", "loss_v", "elapsed_s"))
        for q in rows
    )
    cfg = ck["config"]
    assert (
        not cfg["endless"]
        and cfg["curr_prob"] == 0
        and cfg["n_epochs"] == 1
        and cfg["lr_warmup_steps"] == 0
        and cfg["lr_final_frac"] == 1
        and cfg["external_evaluation"]
    )
    exp = g.eligibility(d)
    events = [json.loads(l) for l in (d / "lineage.jsonl").read_text().splitlines()]
    takes = {e["entry"]: e for e in events if e["type"] == "take"}
    restores = [e for e in events if e["type"] == "restore"]
    exposure = json.loads((d / "exposure.json").read_text())
    mass = Counter()
    for e, n in exposure["rows_by_entry"].items():
        mass[takes[int(e)]["root"]] += n
    nresets = sum(e["type"] in ("natural", "restore") for e in events)
    forbidden = set()
    for p in (g.ROOT / "qualification/evidence").rglob("released-*.csv"):
        with p.open() as f:
            forbidden.update(r["seed"] for r in csv.DictReader(f))
    for panel in ("dev_a", "dev_b"):
        forbidden.update(json.loads((out / "splits" / (panel + ".json")).read_text()))
    identities = set(events[0]["roots"])
    identities.update(e["next_root"] for e in events if e["type"] == "natural")
    identities.update(e["world"] for e in restores)
    assert not forbidden.intersection(identities)
    bands = [
        len({e["source_root"] for e in restores if lo <= e["ante"] <= hi})
        for lo, hi in ((3, 4), (5, 6))
    ]
    max_share = max(mass.values(), default=0) / max(1, sum(mass.values()))
    assert bool(restores) == (arm == "practice")
    return {
        "fit": arm,
        "actual_decisions": sum(q["decisions"] for q in rows),
        "optimizer_steps": expected_updates,
        "max_parameter_change": diff,
        "checkpoint_sha256": g.sha(d / "checkpoints/final.pt"),
        "wall_compute_s": sum(q["elapsed_s"] for q in rows),
        "source": exp,
        "resets": nresets,
        "restored_root_bands_3_4_and_5_6": bands,
        "max_origin_row_share": max_share,
        "origin_effective_count_by_rows": (
            sum(mass.values()) ** 2 / sum(x * x for x in mass.values())
        )
        if mass
        else None,
        "positive_reward_rows": exposure["positive_reward_rows"],
        "eligible_resets": exposure["eligible_resets"],
        "source_gate": exp["restored_natural_roots"] >= 32
        and min(bands) >= 8
        and exp["practice_decisions"] >= 4096
        and max_share <= 0.15,
    }


def results(out):
    import numpy as np

    def aggregate(actor, panel):
        d = out / "dev" / actor
        with (d / (panel + ".csv")).open() as f:
            rows = {r["seed"]: r for r in csv.DictReader(f)}
        behavior = {
            r["seed"]: r
            for r in json.loads((d / (panel + "-behavior.json")).read_text())
        }
        seeds = json.loads((out / "splits" / (panel + ".json")).read_text())
        assert set(rows) == set(behavior) == set(seeds)
        for s in seeds:
            assert (8 in behavior[s]["boss_antes"]) == bool(int(rows[s]["won"]))
        return [
            dict(rows[s], **{k: v for k, v in behavior[s].items() if k != "seed"})
            for s in seeds
        ]

    actors = ("frozen", "natural", "practice")
    panels = ("dev_a", "dev_b", "combined")
    data = {actor: {p: aggregate(actor, p) for p in panels[:2]} for actor in actors}
    for a in actors:
        data[a]["combined"] = data[a]["dev_a"] + data[a]["dev_b"]
    bins = {}
    comparisons = {}
    for p in panels:
        bins[p] = {}
        comparisons[p] = {}
        for a in actors:
            rows = data[a][p]
            won = sum(int(r["won"]) for r in rows)
            loss = [r for r in rows if not int(r["won"])]
            bins[p][a] = {
                "n": len(rows),
                "wins": won,
                "boss_clears_at_ante": {
                    str(b): sum(b in r["boss_antes"] for r in rows) for b in range(1, 9)
                },
                "truncated": sum(int(r["truncated"]) for r in rows),
                "decisions_replayed": sum(int(r["steps"]) for r in rows),
                "failure_ante": dict(Counter(r["final_ante"] for r in loss)),
                "failure_blind": dict(Counter(r["last_blind"] for r in loss)),
                "deck_edits": sum(r["edit_count"] for r in rows),
                "roots_with_edit": sum(r["edit_count"] > 0 for r in rows),
                "uses": sum(r["uses"] for r in rows),
                "legal_use_decisions": sum(r["legal_use_decisions"] for r in rows),
            }
        for a, b in (
            ("practice", "natural"),
            ("practice", "frozen"),
            ("natural", "frozen"),
        ):
            left = data[a][p]
            right = data[b][p]
            assert [r["seed"] for r in left] == [r["seed"] for r in right]
            pair = {}
            for level in (2, 4, 6, 8):
                diff = np.array(
                    [
                        int(level in x["boss_antes"]) - int(level in y["boss_antes"])
                        for x, y in zip(left, right, strict=True)
                    ]
                )
                ci = np.quantile(
                    np.random.default_rng(1202301)
                    .choice(diff, (20000, len(diff)))
                    .mean(1),
                    [0.025, 0.975],
                )
                pair[str(level)] = {
                    "delta": float(diff.mean()),
                    "ci95": ci.tolist(),
                    "left_only": int((diff > 0).sum()),
                    "right_only": int((diff < 0).sum()),
                }
            comparisons[p][a + "-" + b] = pair
    pair = comparisons["combined"]["practice-natural"]
    fits = json.loads((out / "fits.json").read_text())
    gate = (
        fits["practice"]["source_gate"]
        and pair["8"]["delta"] >= 0.04
        and pair["8"]["ci95"][0] > 0
        and pair["6"]["delta"] >= 0
        and all(
            comparisons[p]["practice-natural"]["8"]["delta"] > 0 for p in panels[:2]
        )
        and comparisons["combined"]["practice-frozen"]["8"]["delta"] >= 0
    )
    g.write(
        out / "results.json",
        {
            "counts": bins,
            "comparisons": comparisons,
            "independent_seed_confirmation_gate": bool(gate),
        },
    )


def main():
    out = g.DEFAULT
    g.register(out)
    # Charge the build and all intervening work against a single 35-minute envelope.
    started = (out / "guards/build.log").stat().st_birthtime
    deadline = time.monotonic() + 35 * 60 - (time.time() - started)
    if not (out / "guards/build.json").exists():
        raise RuntimeError("Build guard receipt required")
    proof = g.ROOT / "qualification/gold-midgame/PREFLIGHT.md"
    assert (
        g.sha(proof)
        == "dcffadc66a1a39eae188a1d48832e3d38d1cba04d7aef57896e7bdb4ed4e2a5e"
    )
    receipts = [json.loads(f.read_text()) for f in (out / "guards").glob("build*.json")]
    assert any(r["status"] == "completed" for r in receipts)
    g.guard(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "engine-py/python/tests/test_wall_starts.py::test_config_key_and_outputs",
            "engine-py/python/tests/test_wall_starts.py::test_trainer_bookkeeping_keeps_restarts_apart",
        ],
        out,
        "wall-tests",
        deadline,
    )
    phase(out, "probe", "probe", deadline)
    proof = g.eligibility(out / "probe")
    g.write(out / "probe-gate.json", proof)
    if (
        proof["restored_natural_roots"] < 4
        or sum(v > 0 for v in proof["restored_antes"].values()) < 2
        or proof["public_joker_boards"] < 3
    ):
        raise RuntimeError("Frozen probe failed source feasibility; no fit")
    fits = {}
    for arm in ("natural", "practice"):
        g.guard(
            g.training_cmd(out, arm),
            out,
            arm,
            deadline,
            {"BALATRO_BENCH_RECEIPT": str(out / arm / "updates.jsonl")},
        )
        fits[arm] = validate_model(out, arm)
        g.write(out / "fits.json", fits)
        if (
            arm == "natural"
            and deadline - time.monotonic()
            < json.loads((out / "guards/natural.json").read_text())["wall_s"] + 240
        ):
            raise RuntimeError("Measured runtime would consume evaluation reserve")
    phase(out, "evaluate-all", "evaluation", deadline)
    results(out)


if __name__ == "__main__":
    main()
