"""Score registered natural and conditional endpoints, preserving root pairing."""

from collections import Counter

import numpy as np
from last_discard import OUT, PANELS, N, g, get, world


def contrast(groups, names):
    xs = [np.asarray(groups[p], float) for p in PANELS]
    sizes = [len(x) for x in xs]
    if not all(sizes):
        raise ValueError("An entire position panel lacks observations")
    rows = np.concatenate(xs, axis=0)
    diff = rows[:, 1] - rows[:, 0]
    rng = np.random.default_rng(1202301)
    draws = []
    for _ in range(200):
        sums = []
        for x in xs:
            paired = x[:, 1] - x[:, 0]
            idx = rng.integers(len(x), size=(100, len(x)))
            sums.append(paired[idx].sum(axis=1))
        draws.append((sums[0] + sums[1]) / len(rows))
    ci = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return {
        name: {
            "roots": len(rows),
            "release_mean": float(rows[:, 0, i].mean()),
            "hybrid_mean": float(rows[:, 1, i].mean()),
            "delta": float(diff[:, i].mean()),
            "ci95": ci[:, i].tolist(),
            "panel_deltas": [float((x[:, 1, i] - x[:, 0, i]).mean()) for x in xs],
        }
        for i, name in enumerate(names)
    }


def trace_parity(roots, choices):
    assigned = get(OUT / "registration.json")["roots"]
    changed = 0
    receipts = {}
    for panel in PANELS:
        for s in range(0, 192, N):
            files = [OUT / k / f"{panel}-{s}.npz" for k in ("release", "hybrid")]
            with (
                np.load(files[0], allow_pickle=False) as a,
                np.load(files[1], allow_pickle=False) as b,
            ):
                for z in (a, b):
                    assert z["seeds"].tolist() == assigned[panel][s : s + N]
                for i, key in enumerate(a["seeds"].tolist()):
                    c = a["commands"][:, i][a["live"][:, i]]
                    h = b["commands"][:, i][b["live"][:, i]]
                    x = roots.get(key)
                    if x is None or choices[x["view"]]["picked"] == x["offered"][0]:
                        assert np.array_equal(c, h), f"Untreated path differs: {key}"
                        continue
                    t = len(x["hist"])
                    assert np.array_equal(c[:t], h[:t]) and np.array_equal(
                        c[:t], x["hist"]
                    )
                    assert (
                        c[t, 1] == x["offered"][0]
                        and h[t, 1] == choices[x["view"]]["picked"]
                    )
                    assert np.array_equal(
                        c[t, [0, 2, 3, 4, 5, 6]], h[t, [0, 2, 3, 4, 5, 6]]
                    )
                    changed += 1
            for f in files:
                receipts[str(f.relative_to(OUT))] = g.sha(f)
    return changed, receipts


def main():
    reg = get(OUT / "registration.json")
    origins = get(OUT / "origins.json")
    choices = get(OUT / "choices.json")
    roots = {o["root"]: o for o in origins}
    select = get(OUT / "select-outcomes.json")
    score = get(OUT / "score-outcomes.json")
    keys = {s: set() for s in ("select", "score")}
    for name, table in (("select", select), ("score", score)):
        for r in table:
            view = roots[r["root"]]["view"]
            assert r["world"] == world(view, name, r["w"])
            keys[name].add(r["world"])
    assert not keys["select"].intersection(keys["score"])
    assert len(keys["select"]) == 16 * len(origins) and len(keys["score"]) == 8 * len(
        origins
    )
    sc = {(r["root"], r["w"], r["sub"]): r for r in score}
    sl = {(r["root"], r["w"], r["sub"]): r for r in select}
    assert len(sc) == len(score) and len(sl) == len(select)
    cond = {p: [] for p in PANELS}
    changes = Counter()
    counts = Counter()
    selected_counts = Counter()
    legal_counts = Counter()
    selection_gain = []
    by_ante = {}
    changed_cond = {p: [] for p in PANELS}
    discordances = {key: Counter() for key in ("clear", "won")}
    pooled_score = {"release": Counter(), "hybrid": Counter()}
    for o in origins:
        p = o["panel"]
        root = o["root"]
        c = choices[o["view"]]
        offered = o["offered"]
        votes = [sum(sl[root, w, k]["clear"] for w in range(16)) for k in offered]
        b = offered[0]
        h = offered[int(np.argmax(votes))]
        assert c == {"offered": offered, "clear_votes": votes, "picked": h}
        selection_gain.append((max(votes) - votes[0]) / 16)
        selected_counts[offered.index(h) + 1] += 1
        legal_counts[len(offered)] += 1
        counts[p] += 1
        changes[p] += int(b != h)
        a = by_ante.setdefault(str(o["ante"]), Counter())
        a["admitted"] += 1
        a["changed"] += int(b != h)
        pair = []
        for name, k in (("release", b), ("hybrid", h)):
            totals = [
                sum(sc[root, w, k][metric] for w in range(8))
                for metric in ("clear", "won")
            ]
            pair.append([n / 8 for n in totals])
            pooled_score[name].update(dict(zip(("clear", "win"), totals, strict=True)))
        cond[p].append(pair)
        if b != h:
            changed_cond[p].append(pair)
        for w in range(8):
            for key, counts_by_result in discordances.items():
                delta = sc[root, w, h][key] - sc[root, w, b][key]
                label = {1: "hybrid_only", -1: "release_only", 0: "same"}[delta]
                counts_by_result[label] += 1
    conditional = contrast(cond, ("blind_clear", "full_win"))
    changed, tapes = trace_parity(roots, choices)
    assert changed == sum(changes.values())
    natural = {p: [] for p in PANELS}
    games = {
        name: {r["seed"]: r for r in get(OUT / name / "outcomes.json")}
        for name in ("release", "hybrid")
    }
    focal = {name: get(OUT / name / "focal.json") for name in games}
    assert all(set(rows) == set(choices) for rows in focal.values())
    panels = {}
    wins = set()
    winning_executions = 0
    for p in PANELS:
        assigned = reg["roots"][p]
        panel = {}
        for name, rows in games.items():
            selected = [rows[key] for key in assigned]
            w = {r["seed"] for r in selected if r["won"]}
            wins.update(w)
            winning_executions += len(w)
            panel[name] = {
                "wins": len(w),
                "n": len(selected),
                "replayed": sum(r["steps"] for r in selected),
                "boss_clears": [
                    sum(b in r["boss_clears"] for r in selected) for b in range(1, 9)
                ],
            }
        for key in assigned:
            pair = [
                [
                    who[key]["won"],
                    *(int(b in who[key]["boss_clears"]) for b in (4, 6, 7)),
                ]
                for who in games.values()
            ]
            natural[p].append(pair)
        d = np.asarray(natural[p])[:, 1, 0] - np.asarray(natural[p])[:, 0, 0]
        panel["hybrid_only"] = int((d > 0).sum())
        panel["release_only"] = int((d < 0).sum())
        panel["admitted"] = counts[p]
        panel["changed"] = changes[p]
        panels[p] = panel
    nat = contrast(natural, ("full_win", "boss4", "boss6", "boss7"))
    nf = contrast(
        {
            p: [
                [[focal[a][o["view"]]] for a in games]
                for o in origins
                if o["panel"] == p
            ]
            for p in PANELS
        },
        ("blind_clear",),
    )
    coverage = (
        len(origins) >= 64
        and min(counts.values()) >= 24
        and changed >= 24
        and min(changes.values()) >= 8
    )
    blind = conditional["blind_clear"]
    tactical = (
        coverage
        and blind["delta"] >= 0.02
        and blind["ci95"][0] > 0
        and min(blind["panel_deltas"]) >= 0
        and min(conditional["full_win"]["ci95"][1], nat["full_win"]["ci95"][1]) >= 0
    )
    strength = (
        nat["full_win"]["ci95"][0] > 0 and min(nat["full_win"]["panel_deltas"]) > 0
    )
    g.write(
        OUT / "results.json",
        {
            "panels": panels,
            "conditional": conditional,
            "natural": nat,
            "natural_focal": nf,
            "total_admitted": len(origins),
            "actual_overrides": changed,
            "admitted_by_ante": by_ante,
            "independent_worlds": {k: len(v) for k, v in keys.items()},
            "score_counts": pooled_score,
            "selected_policy_ranks": selected_counts,
            "candidate_menu_sizes": legal_counts,
            "select_world_gain_optimistic": float(np.mean(selection_gain)),
            "pooled_winning_roots": len(wins),
            "changed_only": (
                contrast(changed_cond, ("blind_clear", "full_win"))
                if all(changed_cond.values())
                else None
            ),
            "scorer_discordances": discordances,
            "winning_executions": winning_executions,
            "coverage_gate": coverage,
            "tactical_gate": tactical,
            "natural_strength_gate": strength,
            "tape_sha256": tapes,
        },
    )


if __name__ == "__main__":
    main()
