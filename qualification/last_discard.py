"""One-shot public last-discard planning with independently scored native futures."""

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter

import gold_midgame as g
import numpy as np
import torch
from local_eval import Tape, be, verify
from local_eval import evalkit as E

# local_eval adds the checkout-relative upstream module directory to sys.path.
# isort: split
import shop_oracle as O
from policy import IP_SUB
from strategy_audit import SPEC, R, X
from trajectory_audit import public_hash

OUT = g.ROOT / "runs/gold-last-discard-v1"
PANELS = ("panel_a", "panel_b")
CFG = {
    "obs_version": 5,
    "auto_order": True,
    "stake": 8,
    "deck": "red",
    "unlock_mode": "random",
}
TABLE = be.subsets_table()
N = 32
DISCARD = E.ACTION_NAMES.index("discard")
DOMAINS = {"select": 0, "score": 1, "twin": 2}


def world(view, domain, number):
    payload = f"forkei-public-discard-v1/{view}/{domain}/{number}".encode()
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return (value >> 2) | DOMAINS[domain] << 62


def get(p):
    return json.loads(p.read_text())


def register():
    from gold_natural_scale import SPLITS

    old = set()
    for spec in (
        *SPLITS.values(),
        ("U", 1202305, 16416),
        ("T", 1202306, 65568),
        ("V", 1202308, 128),
        ("W", 1202309, 128),
    ):
        old.update(g.roots(*spec))
    for path in (g.ROOT / "qualification/evidence").rglob("released-*.csv"):
        with path.open() as f:
            old.update(row["seed"] for row in csv.DictReader(f))
    for path in (g.ROOT / "qualification/gold-midgame/evidence").glob(
        "*/lineage.jsonl"
    ):
        old.update(
            x["world"]
            for x in map(json.loads, path.read_text().splitlines())
            if "world" in x
        )
    seeds = dict(
        zip(
            PANELS,
            [g.roots("N", 2026120231, 192), g.roots("P", 2026120232, 192)],
            strict=True,
        )
    )
    merged = seeds["panel_a"] + seeds["panel_b"]
    assert (
        len(set(merged)) == 384
        and not old.intersection(merged)
        and g.sha(g.WEIGHTS) == g.SHA
    )
    reg = {
        "roots": seeds,
        "source_sha": g.SHA,
        "config": CFG,
        "candidates": 4,
        "selection_worlds": 16,
        "score_worlds": 8,
        "prior_identifiers_excluded": len(old),
        "max_minutes": 40,
        "method": "First release discard with one discard left in antes 3-6 and >=2 legal subsets. "
        "Reject incompletely visible current-blind history. Maximize selection blind clears; "
        "policy rank breaks ties. Natural original RNG and scorer never used for selection.",
    }
    assert g.sha(g.WEIGHTS) == g.SHA
    review = g.ROOT / "qualification/gold-last-discard/PREFLIGHT.md"
    reg["review_sha256"] = g.sha(review)
    assert (
        reg["review_sha256"]
        == "e490456e7a1874c97dd97aa3649d218e0cb9a43137e614791ed7ea3fcbfa2b8a"
    )
    p = OUT / "registration.json"
    if p.exists():
        assert get(p) == reg
    else:
        g.write(p, reg)


def native_legal(masks, lane):
    cards = masks["card_mask"][lane].astype(bool)
    forced = set(np.flatnonzero(masks["card_forced_mask"][lane]))
    minimum, maximum = masks["select_bounds"][lane, 1]
    return [
        i
        for i, slots in enumerate(TABLE)
        if minimum <= len(slots) <= maximum
        and forced.issubset(slots)
        and all(cards[j] for j in slots)
    ]


class NaturalTape(Tape):
    def __init__(self, panel, offset, choices):
        super().__init__()
        self.panel, self.offset, self.choices = panel, offset, choices
        self.seen = np.zeros(N, bool)
        self.current_round = np.full(N, -1.0)
        self.uncertain = np.zeros(N, bool)
        self.origins = []
        self.refusals = Counter()
        self.excluded = []
        self.events = Counter()
        self.applied = {}
        self.blind_outcomes = {}
        self.bosses = [[] for _ in range(N)]

    def observe(self, logits, legal):
        self.logits, self.legal = logits.numpy(), legal.numpy()

    def pre(self, vec, arrays, types, ip, active, seeds, steps):
        obs = E.P.obs_dict(arrays["obs_f"], arrays["obs_i"])
        gl = obs["global"]
        ante = np.rint(gl[:, 17] * 8).astype(int)
        self.ante = ante
        self.blind = obs["global_ids"][:, 1].copy()
        selecting = active & (gl[:, 1] > 0.5)
        extended = obs["x5"][:, X["HAND"] : X["JOKERS"]].reshape(N, -1, SPEC["F_CARD"])
        visible = sum(
            ((hand[:, :, 20] > 0.5) & (hand[:, :, 22] < 0.5)).sum(1)
            for hand in (obs["hand"], extended)
        )
        unknown = (visible != obs["deck_aux"][:, 1]) | (
            np.rint(52 * obs["g_r5"][:, R["DISCARD_AUX"]]) != obs["deck_aux"][:, 2]
        )
        self.uncertain[selecting & (gl[:, 19] != self.current_round)] = False
        self.current_round[selecting] = gl[selecting, 19]
        self.uncertain |= selecting & unknown
        last = selecting & (gl[:, 27] == 1) & (ante >= 3) & (ante <= 6)
        self.events["one_left_rows"] += int(last.sum())
        self.events["one_left_discard_rows"] += int((last & (types == DISCARD)).sum())
        for i in np.flatnonzero(last & (types == DISCARD) & ~self.seen):
            masks = E.P.mask_dict(arrays["mask_b"], arrays["mask_i"], int_dtype=None)
            legal = native_legal(masks, i)
            assert set(legal) == set(np.flatnonzero(self.legal[i]))
            if len(legal) < 2:
                continue
            self.seen[i] = True
            blind = E.BLIND_KEYS[obs["global_ids"][i, 1] - 1]
            if self.uncertain[i] or blind == "bl_final_acorn":
                reason = (
                    "incomplete_public_blind_history"
                    if self.uncertain[i]
                    else "amber_acorn"
                )
                self.refusals[reason] += 1
                self.excluded.append(
                    {
                        "seed": seeds[i],
                        "ante": int(ante[i]),
                        "blind": blind,
                        "reason": reason,
                    }
                )
                continue
            view = public_hash(arrays, i)
            offered = sorted(legal, key=lambda s: (-float(self.logits[i, s]), s))[:4]
            assert ip[i, IP_SUB] == offered[0]
            key = seeds[i]
            if self.choices is None:
                self.origins.append(
                    {
                        "root": key,
                        "seed": key,
                        "panel": self.panel,
                        "slot": self.offset + int(i),
                        "obs_hash": O.row_hash(arrays, i),
                        "view": view,
                        "hist": [c[i].tolist() for c in self.commands],
                        "ante": int(ante[i]),
                        "hands_left": int(gl[i, 26]),
                        "blind": E.BLIND_KEYS[obs["global_ids"][i, 1] - 1],
                        "legal_count": len(legal),
                        "offered": offered,
                    }
                )
            else:
                choice = self.choices[view]
                assert offered == choice["offered"] and choice["picked"] in legal
                ip[i, IP_SUB] = choice["picked"]
            self.applied[int(i)] = view
        super().pre(vec, arrays, types, ip, active, seeds, steps)

    def post(self, arrays, active):
        super().post(arrays, active)
        for i in np.flatnonzero(active & arrays["blind_cleared"].astype(bool)):
            if E.BLIND_KEYS[self.blind[i] - 1] not in ("bl_small", "bl_big"):
                self.bosses[i].append(int(self.ante[i]))
        for i, view in self.applied.items():
            if view not in self.blind_outcomes and (
                arrays["blind_cleared"][i]
                or arrays["terminated"][i]
                or arrays["truncated"][i]
            ):
                self.blind_outcomes[view] = int(arrays["blind_cleared"][i])


def model():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return E.load_policy(str(g.WEIGHTS), torch.device("cpu"), 5)


def natural(hybrid=False):
    policy = model()
    label = "hybrid" if hybrid else "release"
    d = OUT / label
    d.mkdir()
    choices = get(OUT / "choices.json") if hybrid else None
    reg = get(OUT / "registration.json")
    origins, ledger, focal, excluded = [], [], {}, []
    counts = Counter()
    for panel in PANELS:
        for s in range(0, 192, N):
            seeds = reg["roots"][panel][s : s + N]
            tape = NaturalTape(panel, s, choices)
            policy._observe_subset_logits = tape.observe
            rows, stats = E.run_panel(
                policy,
                seeds,
                device=torch.device("cpu"),
                stake=8,
                deck="red",
                amp_dtype=None,
                guard_moves=-1,
                chunk=N,
                threads=1,
                env_extra={"obs_version": 5, "auto_order": True},
                trace=tape,
            )
            assert not stats.get("env_fallbacks", 0) and not any(
                r["truncated"] for r in rows
            )
            path = d / f"{panel}-{s}.npz"
            np.savez_compressed(
                path,
                seeds=seeds,
                config=json.dumps(CFG),
                commands=tape.commands,
                live=tape.live,
                sha256=tape.checks,
            )
            assert verify(path, threads=1) == sum(r["steps"] for r in rows)
            assert len(tape.applied) == len(tape.blind_outcomes)
            origins.extend(tape.origins)
            excluded.extend(tape.excluded)
            by_seed = {r["seed"]: r for r in rows}
            assert set(by_seed) == set(seeds)
            for i, seed in enumerate(seeds):
                r = by_seed[seed]
                assert (8 in tape.bosses[i]) == bool(r["won"])
                ledger.append(dict(panel=panel, boss_clears=tape.bosses[i], **r))
            focal.update(tape.blind_outcomes)
            counts.update(tape.refusals)
            counts.update(tape.events)
            counts["mechanically_eligible_roots"] += int(tape.seen.sum())
            print(label, panel, s, "verified", flush=True)
    g.write(d / "outcomes.json", ledger)
    g.write(d / "opportunities.json", dict(counts))
    g.write(d / "focal.json", focal)
    g.write(d / "excluded.json", excluded)
    if not hybrid:
        assert len(focal) == len(origins) == len({x["view"] for x in origins})
        g.write(OUT / "origins.json", origins)
    else:
        assert choices.keys() == focal.keys()


def pack_action(sub):
    return [DISCARD, sub, -1, -1, -1, -1, 0]


def act(policy, arr):
    obs = E.P.obs_dict(arr["obs_f"], arr["obs_i"])
    k = E.pick_k(int(E.token_counts_np(obs).max()), policy.k_buckets)
    t = {
        key: torch.from_numpy(arr[key])
        for key in ("obs_f", "obs_i", "mask_b", "mask_i")
    }
    with policy.with_ext(E.pick_ext(E.needy_count_np(obs), len(arr["obs_i"]))):
        ip, _ = policy.act_packed(
            E.P.obs_dict(t["obs_f"], t["obs_i"]),
            E.P.mask_dict(t["mask_b"], t["mask_i"]),
            True,
            k_tokens=k,
        )
    return O.ipack_rows(ip.numpy())


def twins(vec, arr, origins, handles, policy):
    # A second hidden deck permutation must yield the same public decision and first
    # transition after re-determinizing to a common third world.
    variation = 0
    for j in range(0, len(origins), N // 2):
        roots = origins[j : j + N // 2]
        lanes = list(range(len(roots)))
        hs = [handles[x["root"]] for x in roots]
        vec.restore(lanes, hs, [world(x["view"], "twin", 0) for x in roots])
        assert all(public_hash(arr, i) == x["view"] for i, x in enumerate(roots))
        variants = [vec.snapshot(i) for i in lanes]
        n = len(lanes)
        both = list(range(n * 2))
        ws = [world(x["view"], "twin", 1) for x in roots]
        vec.restore(both, hs + variants, ws + ws)
        assert all(
            public_hash(arr, i) == public_hash(arr, i + n) == x["view"]
            for i, x in enumerate(roots)
        )
        captured = []
        policy._observe_subset_logits = lambda logits, legal, sink=captured: (
            sink.append((logits.numpy(), legal.numpy()))
        )
        predicted = act(policy, arr)
        del policy._observe_subset_logits
        scores, legal = captured[0]
        for i, x in enumerate(roots):
            for lane in (i, i + n):
                ordered = sorted(
                    np.flatnonzero(legal[lane]),
                    key=lambda s: (-float(scores[lane, s]), s),
                )[:4]
                assert ordered == x["offered"] and predicted[lane, 0] == DISCARD
        commands = predicted.copy()
        for i, x in enumerate(roots):
            commands[i] = commands[i + n] = pack_action(x["offered"][0])
        O.step_rows(vec, commands)
        assert not arr["fallback"][both].any()
        for i in lanes:
            assert public_hash(arr, i) == public_hash(arr, i + n)
            assert all(
                arr[k][i] == arr[k][i + n]
                for k in (
                    "reward",
                    "blind_cleared",
                    "terminated",
                    "truncated",
                    "final_won",
                )
            )
        vec.restore(both, hs + hs, ws + [world(x["view"], "twin", 2) for x in roots])
        positive = act(policy, arr)
        positive[both] = commands[both]
        O.step_rows(vec, positive)
        assert not arr["fallback"][both].any()
        variation += sum(public_hash(arr, i) != public_hash(arr, i + n) for i in lanes)
        vec.free_snapshots(variants)
    assert variation > 0
    return variation


@torch.inference_mode()
def branch(scoring=False):
    # Only prefix histories enter reconstruction. Job policies receive packed public tensors.
    # Prefix reconstruction discards padded lane transitions after snapshotting.
    # Selection never reads natural outcomes or those discarded transitions.
    policy = model()
    origins = get(OUT / "origins.json")
    choices = get(OUT / "choices.json") if scoring else None
    table = {x["root"]: x for x in origins}
    vec = be.BalatroVecEnv(N, CFG, threads=1)
    arr = vec.buffers()
    handles = O.rebuild_roots(vec, arr, origins, N)
    vec.set_hold(list(range(N)), True)
    variation = 0
    if not scoring:
        variation = twins(vec, arr, origins, handles, policy)
    domain = "score" if scoring else "select"
    jobs = []
    seeds_used = set()
    for x in origins:
        options = (
            list(dict.fromkeys([x["offered"][0], choices[x["view"]]["picked"]]))
            if scoring
            else x["offered"]
        )
        for w in range(8 if scoring else 16):
            ws = world(x["view"], domain, w)
            assert ws not in seeds_used
            seeds_used.add(ws)
            jobs.extend((x["root"], w, ws, sub) for sub in options)
    # Repeat the entire planning choice on an outcome-blind fixture after changing
    # its hidden starting state. Share exactly the original planning draws.
    if not scoring:
        for panel in PANELS:
            for x in [o for o in origins if o["panel"] == panel][:4]:
                twin = "twin/" + x["root"]
                vec.restore([0], [handles[x["root"]]], [world(x["view"], "twin", 3)])
                handles[twin] = vec.snapshot(0)
                table[twin] = x
                jobs.extend(
                    (twin, w, world(x["view"], domain, w), s)
                    for w in range(16)
                    for s in x["offered"]
                )
    live = [None] * N
    first = np.zeros(N, bool)
    cleared = np.zeros(N, bool)
    steps = np.zeros(N, int)
    record = []
    cursor = 0

    def fill(lanes):
        nonlocal cursor
        accepted, hs, ws = [], [], []
        for i in lanes:
            if cursor == len(jobs):
                live[i] = None
                continue
            job = jobs[cursor]
            cursor += 1
            live[i] = job
            first[i] = True
            cleared[i] = False
            steps[i] = 0
            accepted.append(i)
            hs.append(handles[job[0]])
            ws.append(job[2])
        if accepted:
            vec.restore(accepted, hs, ws)
            for i in accepted:
                assert public_hash(arr, i) == table[live[i][0]]["view"]

    start = time.monotonic()
    fill(range(N))
    while any(x is not None for x in live):
        valid = np.array([x is not None for x in live])
        actions = (
            np.tile(pack_action(0), (N, 1))
            if valid.all() and first.all()
            else act(policy, arr)
        )
        for i in np.flatnonzero(valid & first):
            actions[i] = pack_action(live[i][3])
        first[:] = False
        O.step_rows(vec, actions)
        assert not arr["fallback"][valid].any() and not arr["truncated"][valid].any()
        steps[valid] += 1
        assert not (steps[valid] >= 4000).any()
        cleared |= valid & arr["blind_cleared"].astype(bool)
        done = arr["terminated"].astype(bool)
        finished = np.flatnonzero(valid & (done if scoring else done | cleared))
        for i in finished:
            root, w, ws, sub = live[i]
            record.append(
                {
                    "root": root,
                    "w": w,
                    "world": ws,
                    "sub": sub,
                    "steps": int(steps[i]),
                    "clear": int(cleared[i]),
                    "won": int(arr["final_won"][i]) if scoring else None,
                }
            )
        fill(finished.tolist())
    assert len(record) == len(jobs)
    checks = [r for r in record if r["root"].startswith("twin/")]
    check_steps = sum(r["steps"] for r in checks)
    if checks:
        record = [r for r in record if not r["root"].startswith("twin/")]
        normal = {(r["root"], r["w"], r["sub"]): r for r in record}
        for r in checks:
            normal_row = normal[r["root"].split("/")[1], r["w"], r["sub"]]
            assert (r["world"], r["clear"], r["steps"]) == (
                normal_row["world"],
                normal_row["clear"],
                normal_row["steps"],
            )
    g.write(OUT / (domain + "-outcomes.json"), record)
    g.write(
        OUT / (domain + "-cost.json"),
        {
            "jobs": len(record),
            "decisions": sum(x["steps"] for x in record),
            "rollout_wall_s": time.monotonic() - start,
            "hidden_twin_origins": len(origins) if not scoring else 0,
            "twin_choice_comparisons": len(checks),
            "twin_choice_decisions": check_steps,
            "distinct_key_post_discard_variations": variation,
        },
    )
    if not scoring:
        votes = Counter()
        for row in record:
            votes[row["root"], row["sub"]] += row["clear"]
        chosen = {}
        for x in origins:
            v = [votes[x["root"], c] for c in x["offered"]]
            chosen[x["view"]] = {
                "offered": x["offered"],
                "clear_votes": v,
                "picked": x["offered"][int(np.argmax(v))],
            }
        g.write(OUT / "choices.json", chosen)


def run(resume=False):
    register()
    if not resume:
        with (OUT / "start.json").open("x") as f:
            json.dump(
                {"start_epoch": time.time(), "cap_s": 2400, "bootstrap_seed": 1202301},
                f,
            )
    start = get(OUT / "start.json")["start_epoch"]
    deadline = time.monotonic() + 40 * 60 - (time.time() - start)
    if not resume:
        g.guard(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "engine-py/python/tests/test_whatif.py",
            ],
            OUT,
            "native-tests",
            deadline,
        )
    assert get(OUT / "guards/native-tests.json")["status"] == "completed"
    for phase in ("release", "select", "hybrid", "score"):
        receipt = OUT / "guards" / (phase + ".json")
        if resume and receipt.exists():
            if get(receipt)["status"] != "completed":
                raise RuntimeError(
                    f"Inspect and archive incomplete {phase} before resuming"
                )
            continue
        g.guard([sys.executable, __file__, phase], OUT, phase, deadline)
    g.guard(
        [sys.executable, str(g.ROOT / "qualification/last_discard_results.py")],
        OUT,
        "analysis",
        deadline,
    )
    g.write(
        OUT / "complete.json",
        {
            "elapsed_s": time.time() - start,
            "result_sha256": g.sha(OUT / "results.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase",
        choices=("register", "run", "resume", "release", "select", "hybrid", "score"),
    )
    a = p.parse_args()
    if a.phase in ("run", "resume"):
        run(a.phase == "resume")
    elif a.phase == "register":
        register()
    elif a.phase in ("release", "hybrid"):
        natural(a.phase == "hybrid")
    else:
        branch(a.phase == "score")
