"""Outcome-blind source qualification for a possible native Gold shop teacher."""

import argparse
import json
import sys
import time
from collections import Counter

import gold_midgame as g
import numpy as np
import torch
from last_discard import CFG, E, N, O, Tape, get, model, verify
from strategy_audit import X
from trajectory_audit import public_hash

OUT = g.ROOT / "runs/gold-shop-economy-v1"
DOC = g.ROOT / "qualification/gold-shop-economy"
REVIEW = "05243fed79b4ba1f6fc301e0501d1787b30c4acd81c1a352581b87564b7c26d8"
PLANETS = {
    "c_mercury",
    "c_venus",
    "c_earth",
    "c_mars",
    "c_jupiter",
    "c_saturn",
    "c_uranus",
    "c_neptune",
    "c_pluto",
    "c_planet_x",
    "c_ceres",
    "c_eris",
}


def register():
    import csv

    from gold_natural_scale import SPLITS

    old = set()
    for spec in [
        *SPLITS.values(),
        ("U", 1202305, 16416),
        ("T", 1202306, 65568),
        ("V", 1202308, 128),
        ("W", 1202309, 128),
    ]:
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
    for roots in get(
        g.ROOT / "qualification/gold-last-discard/evidence/registration.json"
    )["roots"].values():
        old.update(roots)
    source = g.roots("R", 2026120241, 96)
    confirm = [g.roots("X", 2026120242, 96), g.roots("Y", 2026120243, 96)]
    all_roots = source + confirm[0] + confirm[1]
    assert len(set(all_roots)) == 288 and not old.intersection(all_roots)
    assert g.sha(g.WEIGHTS) == g.SHA and g.sha(DOC / "PREFLIGHT.md") == REVIEW
    reg = {
        "source": source,
        "confirm": confirm,
        "assigned_ante": [3 + (i % 4) for i in range(len(source))],
        "config": CFG,
        "actor_sha256": g.SHA,
        "review_sha256": REVIEW,
        "excluded_ids": len(old),
        "cap_s": 2400,
        "base_revision": "750157a075522428ca78f78fc36c92a28b8ee591",
        "admit": "First fresh cash-out shop in assigned ante 3-6 after a blind with 0-1 spare hands, positive-cost affordable Joker/Planet/Voucher, exit and positive-cost legal reroll.",
    }
    if (OUT / "registration.json").exists():
        assert get(OUT / "registration.json") == reg
    else:
        g.write(OUT / "registration.json", reg)
    return reg


def dollars(x):
    return round(np.sign(x) * np.expm1(abs(float(x)) * np.log(2)))


class Census(Tape):
    def __init__(self, assignment):
        super().__init__()
        self.assignment = np.asarray(assignment)
        self.cashout = np.zeros(N, bool)
        self.spare = np.full(N, -1)
        self.reached = np.zeros(N, bool)
        self.visited = np.zeros(N, bool)
        self.known = {}
        self.counts = [Counter() for _ in range(N)]
        self.shops = []
        self.events = [[] for _ in range(N)]

    def pre(self, vec, arr, types, ip, active, seeds, steps):
        obs = E.P.obs_dict(arr["obs_f"], arr["obs_i"])
        gl = obs["global"]
        ante = np.rint(gl[:, 17] * 8).astype(int)
        self.reached |= active & (ante == self.assignment)
        masks = E.P.mask_dict(arr["mask_b"], arr["mask_i"], int_dtype=None)
        cmds = O.ipack_rows(ip)
        # Track actual downstream shop actions by shop and step; the selected
        # opportunity is frozen from fields available before its first decision.
        for i in np.flatnonzero(active & (gl[:, 3] > 0.5)):
            i = int(i)
            typ = int(types[i])
            if i in self.known:
                _, kinds = O.shop_context(arr, i)
                pos = int(cmds[i, 2])
                self.events[i].append(
                    {
                        "step": int(steps[i]),
                        "ante": int(ante[i]),
                        "verb": E.ACTION_NAMES[typ],
                        "target": pos,
                        "id": kinds[pos]
                        if typ in (O.A_BUY, O.A_BUY_USE) and 0 <= pos < len(kinds)
                        else None,
                    }
                )
            if not self.cashout[i] or ante[i] != self.assignment[i] or i in self.known:
                continue
            self.visited[i] = True
            kinds, keys = O.shop_context(arr, i)
            ext = obs["x5"][i]
            complete = bool(ext[X["G"] + X["G_CLIP_VOUCHERS"]] == 0)
            items = []
            for row, (kind, key) in enumerate(zip(kinds, keys, strict=True)):
                if not kind:
                    continue
                attrs = obs["shop"][i, row]
                price = dollars(attrs[6])
                st = obs["shop_x"][i, row]
                is_buy = row < 7 and bool(
                    masks["action_type_mask"][i, O.A_BUY] and masks["shop_mask"][i, row]
                )
                items.append(
                    {
                        "row": row,
                        "kind": kind,
                        "id": key,
                        "price": price,
                        "edition": int(attrs[7]),
                        "eternal": bool(st[0]),
                        "perishable": bool(st[1]),
                        "rental": bool(st[2]),
                        "native_buy": is_buy,
                    }
                )
            n = X["VOUCH_X5"]
            extension = ext[X["SHOP"] : X["SHOP"] + n * obs["shop"].shape[-1]].reshape(
                n, -1
            )
            for extra, attrs in enumerate(extension):
                if attrs[0] <= 0.5:
                    continue
                idx = int(obs["x5_id"][i, X["ID_SHOP"] + extra])
                items.append(
                    {
                        "row": len(kinds) + extra,
                        "kind": "voucher",
                        "id": O.CATALOG[idx],
                        "price": dollars(attrs[6]),
                        "edition": int(attrs[7]),
                        "eternal": False,
                        "perishable": False,
                        "rental": False,
                        "native_buy": bool(
                            masks["action_type_mask"][i, O.A_BUY]
                            and masks["mask_x5"][i, X["M_SHOP_BUY"] + extra]
                        ),
                    }
                )
            upgrades = [
                x
                for x in items
                if x["price"] > 0
                and (x["kind"] in ("joker", "voucher") or x["id"] in PLANETS)
            ]
            legal = [x for x in upgrades if x["native_buy"]]
            cash = dollars(gl[i, 21])
            debt = dollars(gl[i, 22])
            roll = dollars(gl[i, 37])
            can_roll = bool(masks["action_type_mask"][i, O.A_REROLL])
            leave = bool(masks["action_type_mask"][i, O.A_END_SHOP])
            reasons = []
            if not complete:
                reasons.append("unrepresented_extension")
            if self.spare[i] not in (0, 1):
                reasons.append("more_than_one_spare_hand")
            if not legal:
                reasons.append("no_affordable_positive_buy")
            if not can_roll:
                reasons.append("reroll_masked")
            if roll <= 0:
                reasons.append("free_reroll")
            if not leave:
                reasons.append("exit_masked")
            capacity = sum(
                x["kind"] == "joker"
                and x["price"] <= cash - debt
                and not x["native_buy"]
                and gl[i, 32] <= 0
                and x["edition"] != 4
                for x in upgrades
            )
            obj = {
                "seed": seeds[i],
                "ante": int(ante[i]),
                "step": int(steps[i]),
                "public_sha256": public_hash(arr, i),
                "spare_hands": int(self.spare[i]),
                "cash": cash,
                "bankruptcy_threshold": debt,
                "reroll_price": roll,
                "can_reroll": can_roll,
                "can_exit": leave,
                "offers": items,
                "capacity_blocked_affordable_jokers": capacity,
                "stock_action": cmds[i].tolist(),
                "stock_verb": E.ACTION_NAMES[typ],
                "reasons": reasons,
                "buy_plus_reroll_unaffordable": bool(
                    legal and min(x["price"] for x in legal) + roll > cash - debt
                ),
            }
            self.shops.append(obj)
            self.counts[i].update(reasons)
            if not reasons:
                self.known[i] = obj
                self.events[i].append(
                    {
                        "step": int(steps[i]),
                        "ante": int(ante[i]),
                        "verb": E.ACTION_NAMES[typ],
                        "target": int(cmds[i, 2]),
                    }
                )
        self.cashout = active & (types == O.A_CASH_OUT)
        self.spare[self.cashout] = gl[self.cashout, 26].astype(int)
        super().pre(vec, arr, types, ip, active, seeds, steps)


def census():
    reg = get(OUT / "registration.json")
    actor = model()
    records = []
    shops = []
    for start in range(0, 96, N):
        seeds = reg["source"][start : start + N]
        aa = reg["assigned_ante"][start : start + N]
        tape = Census(aa)
        rows, stats = E.run_panel(
            actor,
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
        assert (
            len(rows) == N
            and not stats.get("env_fallbacks", 0)
            and not any(x["truncated"] for x in rows)
        )
        path = OUT / f"source-{start:03d}.npz"
        np.savez_compressed(
            path,
            seeds=seeds,
            config=json.dumps(CFG),
            commands=tape.commands,
            live=tape.live,
            sha256=tape.checks,
        )
        assert verify(path, threads=1) == sum(x["steps"] for x in rows)
        shops.extend(tape.shops)
        for i, seed in enumerate(seeds):
            records.append(
                {
                    "seed": seed,
                    "assigned_ante": aa[i],
                    "reached_assigned_ante": bool(tape.reached[i]),
                    "reached_assigned_shop": bool(tape.visited[i]),
                    "admitted": i in tape.known,
                    "failures": dict(tape.counts[i]),
                    "observed_shop_actions_after_admission": tape.events[i],
                }
            )
        print("verified", start, len(tape.known), flush=True)
    g.write(OUT / "census.json", {"roots": records, "considered_shops": shops})


def run(resume=False):
    register()
    if not resume:
        with (OUT / "start.json").open("x") as f:
            json.dump({"start_epoch": time.time(), "cap_s": 2400}, f)
    start = get(OUT / "start.json")["start_epoch"]
    deadline = time.monotonic() + 2400 - (time.time() - start)
    env = {
        "PYO3_PYTHON": sys.executable,
        "SHOP_FIXTURE_OUTPUT": str(OUT),
        "CARGO_NET_OFFLINE": "true",
        "RUST_TEST_THREADS": "1",
    }
    phases = [
        (
            "fixtures",
            [
                "cargo",
                "test",
                "--offline",
                "--locked",
                "--jobs",
                "1",
                "--manifest-path",
                "engine-py/Cargo.toml",
                "--test",
                "shop_belief",
                "--",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ],
        ),
        ("source-census", [sys.executable, __file__, "census"]),
        ("frozen-forward", [sys.executable, __file__, "encoder"]),
        (
            "source-audit",
            [sys.executable, str(g.ROOT / "qualification/shop_economy_receipt.py")],
        ),
    ]
    for label, cmd in phases:
        receipt = OUT / "guards" / (label + ".json")
        if resume and receipt.exists():
            if get(receipt)["status"] != "completed":
                raise RuntimeError(
                    f"Inspect the incomplete {label} receipt before resuming"
                )
            continue
        g.guard(cmd, OUT, label, deadline, env)
    g.write(
        OUT / "complete.json",
        {
            "elapsed_s": time.time() - start,
            "confirmation_starts": 0,
            "ppo_steps": 0,
            "teacher_labels": 0,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=["run", "resume", "census", "encoder", "register"]
    )
    phase = parser.parse_args().phase
    if phase == "census":
        census()
    elif phase == "encoder":
        check_encoder()
    elif phase == "register":
        register()
    else:
        run(resume=phase == "resume")


def check_encoder():
    actor = model()
    result = {}
    controls = {}
    for kind in ("marble", "offer"):
        f = torch.from_numpy(
            np.stack([np.fromfile(OUT / f"{kind}-{v}.f32", dtype="<f4") for v in "ab"])
        )
        ids = torch.from_numpy(
            np.stack([np.fromfile(OUT / f"{kind}-{v}.i64", dtype="<i8") for v in "ab"])
        )
        obs = E.P.obs_dict(f, ids)
        mb = torch.from_numpy(
            np.stack([np.fromfile(OUT / f"{kind}-{v}.u8", dtype="u1") for v in "ab"])
        )
        mi = torch.from_numpy(
            np.stack([np.fromfile(OUT / f"{kind}-{v}.i32", dtype="<i4") for v in "ab"])
        )
        assert (
            torch.equal(mb[0], mb[1])
            and torch.equal(mi[0], mi[1])
            and torch.equal(ids[0], ids[1])
        )
        masks = E.P.mask_dict(mb, mi)
        host = E.P.obs_dict(f.numpy(), ids.numpy())
        k = E.pick_k(int(E.token_counts_np(host).max()), actor.k_buckets)
        activations = []
        hook = actor.trunk.register_forward_hook(
            lambda module, args, output, sink=activations: sink.append(output.detach())
        )
        with (
            torch.inference_mode(),
            actor.with_ext(E.pick_ext(E.needy_count_np(host), 2)),
        ):
            commands, fpack = actor.act_packed(obs, masks, True, k_tokens=k)
            for order in ([1, 0], [0, 0]):
                # Both rows have identical native masks. Exchange or duplicate
                # the observation only to measure lane-specific numerical error.
                actor.act_packed(
                    {name: value[order] for name, value in obs.items()},
                    masks,
                    True,
                    k_tokens=k,
                )
        hook.remove()
        trunk, swapped, duplicate = activations
        controls[kind] = {
            "swapped_max_abs_error": float((trunk - swapped.flip((0,))).abs().max()),
            "duplicate_max_abs_error": float((duplicate[0] - duplicate[1]).abs().max()),
        }
        assert max(controls[kind].values()) < 0.0001
        delta = (trunk[0] - trunk[1]).abs()
        result[kind] = {
            "trunk_units_changed": int((delta > 0).sum()),
            "max_abs_delta": float(delta.max()),
            "identical_masks_and_ids": True,
            "action_pair": O.ipack_rows(commands.numpy()).tolist(),
            "value_pair": fpack[:, 2].tolist(),
            "logp_pair": fpack[:, 0].tolist(),
        }
        assert torch.isfinite(trunk).all() and delta.max() > 0
    g.write(OUT / "encoder.json", result)
    g.write(OUT / "encoder-controls.json", controls)


if __name__ == "__main__":
    main()
