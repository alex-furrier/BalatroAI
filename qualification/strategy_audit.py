"""Reconstruct public deck changes and legal item exposures from saved native commands."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from local_eval import ROOT, be, digest, evalkit

SPEC = be.env_spec()
X = SPEC["X5"]
R = SPEC["R5"]
KEYS = be.catalog_keys()
VERBS = evalkit.ACTION_NAMES
SETS = dict(
    re.findall(
        r'CenterProto \{ key: "([^"]+)",[^\n]+?set: "([^"]+)"',
        (ROOT / "engine/src/content.rs").read_text(),
    )
)
ITEM_ACTIONS = (
    "buy",
    "buy_and_use",
    "open_pack",
    "pick_pack_card",
    "use_consumable",
    "sell_consumable",
    "sell_joker",
)
EDIT_ACTIONS = {"buy", "buy_and_use", "pick_pack_card", "use_consumable"}


def deck(obs):
    """Unordered rank/suit and enhancement/seal/edition marginals wherever all discarded cards are known."""
    zones = obs["deck_aux"]
    size = zones[:, :3].sum(1).astype(int)
    discard = obs["g_r5"][:, R["DISCARD_AUX"] : R["DISCARD_AUX"] + 19]
    known = np.rint(discard[:, 0] * 52) == zones[:, 2]
    hand = np.concatenate(
        [
            obs["hand"],
            obs["x5"][:, X["HAND"] : X["JOKERS"]].reshape(
                len(size), -1, SPEC["F_CARD"]
            ),
        ],
        axis=1,
    )
    known &= hand[:, :, 20].sum(1) == zones[:, 1]
    sig = np.concatenate(
        (
            obs["deck_remaining"]
            + obs["g_r5"][:, R["DISCARD_REMAINING"] : R["DISCARD_AUX"]],
            zones[:, 3:19] + discard[:, 3:19],
        ),
        axis=1,
    ).astype(int)
    lanes, slots = np.nonzero((hand[:, :, 20] > 0) & (hand[:, :, 22] == 0))
    cards = hand[lanes, slots]
    ranked = cards[:, :13].sum(1) > 0
    idx = cards[:, 13:17].argmax(1) * 13 + cards[:, :13].argmax(1)
    np.add.at(sig, (lanes[ranked], idx[ranked]), 1)
    for col, first in ((17, 52), (19, 60), (18, 64)):
        ids = cards[:, col].astype(int)
        has = ids > 0
        np.add.at(sig, (lanes[has], first + ids[has] - 1), 1)
    return size, known, sig


def fields(obs, mask):
    extra = obs["x5_id"]
    extra_m = mask["mask_x5"]
    jok = np.concatenate((obs["jokers_id"], extra[:, : X["ID_CONS"]]), axis=1)
    cons = np.concatenate(
        (obs["consumables_id"], extra[:, X["ID_CONS"] : X["ID_SHOP"]]), axis=1
    )
    shop = np.concatenate((obs["shop_id"], extra[:, X["ID_SHOP"] :]), axis=1)

    def both(base, a, b):
        return np.concatenate(
            (mask[base], extra_m[:, X[a] : X[b] if b else None]), axis=1
        )

    row = SPEC["SHOP_PACK_ROW0"]
    return jok, {
        "sell_joker": (jok, both("joker_mask", "M_JOKER_SELL", "M_JOKER_MOVE")),
        "use_consumable": (
            cons,
            both("consumable_use_mask", "M_CONS_USE", "M_SHOP_BUY"),
        ),
        "sell_consumable": (
            cons,
            both("consumable_sell_mask", "M_CONS_SELL", "M_CONS_USE"),
        ),
        "buy": (shop, both("shop_mask", "M_SHOP_BUY", None)),
        "buy_and_use": (
            shop[:, : mask["shop_buy_and_use_mask"].shape[1]],
            mask["shop_buy_and_use_mask"],
        ),
        "open_pack": (shop[:, row : row + SPEC["N_PACKS"]], mask["pack_open_mask"]),
        "pick_pack_card": (obs["pack_id"], mask["pack_mask"]),
    }


def audit(folder):
    games = []
    items = defaultdict(Counter)
    conservation = defaultdict(Counter)
    for stake in (1, 8):
        with (folder / f"released-{stake}.csv").open() as src:
            terminal = {r["seed"]: r for r in csv.DictReader(src)}
        seen = set()
        for tape in sorted(folder.glob(f"tape-{stake}-*.npz")):
            with np.load(tape, allow_pickle=False) as z:
                seeds = z["seeds"].tolist()
                assert len(set(seeds)) == len(seeds) and not seen.intersection(seeds)
                seen.update(seeds)
                env = be.BalatroVecEnv(
                    len(seeds), json.loads(str(z["config"])), threads=2
                )
                arrays = env.buffers()
                env.reset_arrays(seeds)
                obs = evalkit.P.obs_dict(arrays["obs_f"], arrays["obs_i"])
                records = [
                    {
                        "seed": s,
                        "stake": stake,
                        "won": int(terminal[s]["won"]),
                        "final_ante": int(terminal[s]["final_ante"]),
                        "last_blind": terminal[s]["last_blind"],
                        "native_steps": 0,
                        "any_net_size_change": False,
                        "size_increases": 0,
                        "size_decreases": 0,
                        "edit_actions": 0,
                        "unknown_composition_actions": 0,
                        "boss_clear_antes": [],
                        "last_complete_modified_marginals": None,
                        "edit_items": Counter(),
                    }
                    for s in seeds
                ]
                size, known, sig = deck(obs)
                assert np.all(size == 52)
                for cmd, live, checksum in zip(
                    z["commands"], z["live"], z["sha256"], strict=True
                ):
                    lanes = np.flatnonzero(live)
                    mask = evalkit.P.mask_dict(
                        arrays["mask_b"], arrays["mask_i"], int_dtype=None
                    )
                    jokers, options = fields(obs, mask)
                    ante = np.rint(obs["global"][:, 17] * 8).astype(int)
                    blind_id = obs["global_ids"][:, 1].copy()
                    selections = {}
                    for verb, (ids, legal) in options.items():
                        ai = VERBS.index(verb)
                        for i, k in zip(
                            *np.nonzero(
                                live[:, None]
                                & mask["action_type_mask"][:, ai, None]
                                & legal
                            ),
                            strict=True,
                        ):
                            item = KEYS[ids[i, k]] or "(unidentified)"
                            key = (
                                stake,
                                records[i]["won"],
                                verb,
                                SETS.get(item, "other"),
                                item,
                            )
                            stats = items[key]
                            stats["eligible_slots"] += 1
                            if cmd[i, 0] == ai and cmd[i, 2] == k:
                                selections[i] = (verb, item, key)
                                stats["selected"] += 1
                                stats["targeted"] += int(cmd[i, -1] > 0)
                    for i in lanes:
                        rec = records[i]
                        rec["native_steps"] += 1
                        if VERBS[cmd[i, 0]] in ITEM_ACTIONS:
                            assert i in selections, (VERBS[cmd[i, 0]], cmd[i, 2])
                        rec["last_size"] = int(size[i])
                        rec["any_net_size_change"] |= bool(size[i] != 52)
                        rec["last_jokers"] = [KEYS[j] for j in jokers[i] if j]
                        if known[i]:
                            rec["last_complete_modified_marginals"] = sig[
                                i, 52:
                            ].tolist()
                    env.step_arrays(
                        *(
                            np.ascontiguousarray(x)
                            for x in (
                                cmd[:, 0],
                                cmd[:, 1],
                                cmd[:, 2],
                                cmd[:, 3:-1],
                                cmd[:, -1],
                            )
                        )
                    )
                    assert (
                        digest(arrays, live) == checksum.tobytes()
                        and not arrays["fallback"][live].any()
                    )
                    new_size, new_known, new_sig = deck(obs)
                    done = arrays["terminated"].astype(bool) | arrays[
                        "truncated"
                    ].astype(bool)
                    for i in lanes:
                        rec = records[i]
                        if arrays["blind_cleared"][i]:
                            assert blind_id[i] > 0
                            if evalkit.BLIND_KEYS[blind_id[i] - 1] not in (
                                "bl_small",
                                "bl_big",
                            ):
                                rec["boss_clear_antes"].append(int(ante[i]))
                        raw_verb = VERBS[cmd[i, 0]]
                        if (
                            not done[i]
                            and raw_verb in {"open_pack", "reroll"}
                            and known[i]
                            and new_known[i]
                        ):
                            c = conservation[stake, raw_verb]
                            c["complete_transitions"] += 1
                            c["deck_changed"] += int(
                                new_size[i] != size[i] or np.any(new_sig[i] != sig[i])
                            )
                        if i not in selections:
                            continue
                        verb, item, key = selections[i]
                        if verb not in EDIT_ACTIONS or done[i]:
                            continue
                        stats = items[key]
                        d = int(new_size[i] - size[i])
                        comparable = bool(known[i] and new_known[i])
                        stats["full_composition_comparable"] += int(comparable)
                        rec["unknown_composition_actions"] += int(not comparable)
                        expected_enhancement = {
                            "c_justice": 4,
                            "c_chariot": 5,
                            "c_devil": 7,
                        }.get(item)
                        if expected_enhancement and comparable and cmd[i, -1] > 0:
                            stats["checked_enhancement_use"] += 1
                            pos = 52 + expected_enhancement - 1
                            stats["expected_enhancement_increased"] += int(
                                new_sig[i, pos] > sig[i, pos]
                            )
                        if d > 0:
                            rec["size_increases"] += 1
                            stats["size_increase"] += 1
                        if d < 0:
                            rec["size_decreases"] += 1
                            stats["size_decrease"] += 1
                        if d or (comparable and np.any(new_sig[i] != sig[i])):
                            stats["observable_edit"] += 1
                            rec["edit_actions"] += 1
                            rec["edit_items"][item] += 1
                    size, known, sig = new_size, new_known, new_sig
                for rec in records:
                    t = terminal[rec["seed"]]
                    assert rec["native_steps"] == int(t["steps"])
                    assert bool(rec["won"]) == (8 in rec["boss_clear_antes"]), rec
                games.extend(records)
        assert seen == set(terminal)
    return {
        "games": games,
        "conservation_controls": [
            {"stake": k[0], "action": k[1], **v}
            for k, v in sorted(conservation.items())
        ],
        "items": [
            dict(stake=k[0], won=k[1], action=k[2], family=k[3], item=k[4], **c)
            for k, c in sorted(items.items())
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(
        json.dumps(audit(a.folder), separators=(",", ":"), sort_keys=True) + "\n"
    )
