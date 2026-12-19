"""CPU-only Mac differential replay. Build engine's release replay_cli example first.
Set BALATRO_SRC to a temporary extraction of Balatro.love's *.lua files.
Run: python3 harness/vanilla_fuzz.py OUT [--games 90]
Summarize: python3 harness/vanilla_coverage.py OUT
Replay: python3 harness/vanilla_fuzz.py OTHER --replay OUT/CASE.json
Also accepts a full-profile oracle_lockstep.py .cmds.tsv trace. Diffs are
[Rust, Lua], stopping at the first unequal view. Only use trusted local traces.
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTENT = (ROOT / "engine/src/content.rs").read_text()
SETS = dict(
    re.findall(r'CenterProto \{ key: "(\w+)", order: \d+, set: "(\w+)"', CONTENT)
)
BOSSES = re.findall(r'BlindProto \{ key: "(bl_\w+)"', CONTENT)[2:]
DECKS = [k for k, v in SETS.items() if v == "Back" and k != "b_challenge"]
TAGS = {
    name: key
    for key, name in re.findall(r'TagProto \{ key: "(\w+)", name: "([^"]+)"', CONTENT)
}
TARGETS = dict.fromkeys(
    [
        "c_magician",
        "c_empress",
        "c_heirophant",
        "c_strength",
        "c_hanged_man",
        "c_death",
    ],
    2,
)
TARGETS.update(
    dict.fromkeys(
        [
            "c_lovers",
            "c_chariot",
            "c_justice",
            "c_devil",
            "c_tower",
            "c_talisman",
            "c_aura",
            "c_deja_vu",
            "c_trance",
            "c_medium",
            "c_cryptid",
        ],
        1,
    )
)
TARGETS.update(dict.fromkeys(["c_star", "c_moon", "c_sun", "c_world"], 3))
NEED_JOKER = {"c_ankh", "c_hex", "c_ectoplasm", "c_wheel_of_fortune"}


def card(c, kind):
    ed = (c.get("edition") or "").lower().replace("holographic", "holo")
    row = [c["key"], ed]
    if kind == "joker":
        row += [
            c["sell"],
            bool(c.get("eternal")),
            c.get("perishable") or None,
            bool(c.get("rental")),
            bool(c.get("debuff")),
        ]
    if kind in ("hand", "pack"):
        row += [
            (c.get("enhancement") or "").lower().removeprefix("m_"),
            (c.get("seal") or "").lower(),
        ]
    if kind == "hand":
        row.append(bool(c.get("debuff")))
    return row


def view(s, lua):
    d = {
        k: s[k]
        for k in [
            "state",
            "round",
            "ante",
            "chips",
            "dollars",
            "hands_left",
            "discards_left",
            "hand_size",
            "joker_slots",
            "consumable_slots",
            "boss_key",
            "tags",
            "deck",
            "deck_count",
            "hand_levels",
            "used_vouchers",
        ]
    }
    d["won"] = s["won" if lua else "retail_won"]
    d["blinds"] = (
        {k.lower(): v.upper() for k, v in s["blind_states"].items()}
        if lua
        else {k: v["status"] for k, v in s["blinds"].items()}
    )
    for k, kind in [("hand", "hand"), ("jokers", "joker"), ("consumables", "item")]:
        d[k] = [card(c, kind) for c in s[k]]
    if s["state"] == "SELECTING_HAND":
        d["target"] = s["blind"]["chips"]
    if s.get("pack"):
        d["pack"] = [
            s["pack"]["choices_left"],
            [card(c, "pack") for c in s["pack"]["cards"]],
        ]
    if s["state"] == "SHOP":
        d["shop"] = [
            [card(c, "item") + [c["cost"]] for c in s["shop"][k]]
            for k in ("cards", "vouchers", "packs")
        ]
        for p in d["shop"][2]:
            p[0] = re.sub(r"_\d+$", "", p[0])
        d["reroll_cost"] = s["reroll_cost"]
    return d


def exchange(proc, line):
    proc.stdin.write(line + "\n")
    proc.stdin.flush()
    result = proc.stdout.readline()
    if not result:
        raise RuntimeError(f"process exited: {proc.args}")
    return json.loads(result)


def tsv(step, a):
    args = [step, a["cmd"]]
    if a["cmd"] == "new_run":
        args.extend([a["seed"], a["stake"], a["deck_key"], "full"])
    for k in ("key", "from", "to", "index", "positions", "targets", "order"):
        if k in a:
            args.append(",".join(map(str, a[k])) if isinstance(a[k], list) else a[k])
    return "\t".join(map(str, args))


def read_trace(path):
    """Also accept full-profile Recorder traces from oracle_lockstep.py.

    Count hand/Joker permutations as separate comparisons, not hidden macros.
    """
    if path.suffix != ".tsv":
        return json.loads(path.read_text())["actions"]
    lines = path.read_text().splitlines()
    _, cmd, seed, stake, deck, profile = lines[0].split("\t")
    if cmd != "new_run" or profile != "full":
        raise ValueError("expected full-profile new_run")
    actions = [{"cmd": cmd, "seed": seed, "stake": int(stake), "deck_key": deck}]
    for line in lines[1:]:
        step, cmd, *args = line.split("\t")
        if step == "0" and cmd == "noop":
            continue
        a = {"cmd": cmd}
        if cmd in ("play", "discard", "rearrange_hand", "rearrange_jokers"):
            a["order" if cmd.startswith("rearrange") else "positions"] = list(
                map(int, args[0].split(","))
            )
        elif cmd == "move_joker":
            a["from"], a["to"] = map(int, args)
        elif args:
            a["index"] = int(args[0])
            if len(args) > 1:
                a["targets"] = [int(i) for i in args[1].split(",") if i]
        actions.append(a)
    return actions


def hand_action(s, rng):
    ranks = defaultdict(list)
    suits = defaultdict(list)
    for i, c in enumerate(s["hand"]):
        suit, rank = c["key"].split("_")
        ranks[rank].append(i)
        suits[suit].append(i)
    groups = sorted(ranks.values(), key=len, reverse=True)
    flush = max(suits.values(), key=len)
    run = max(
        (
            [ranks[r][0] for r in "A23456789TJQKA"[i : i + 5] if r in ranks]
            for i in range(10)
        ),
        key=len,
    )
    pairs = sum(len(g) >= 2 for g in groups)
    if len(groups[0]) >= 4:
        p = groups[0][:5]
    elif len(groups[0]) == 3 and pairs > 1:
        p = groups[0] + groups[1][:2]
    elif len(flush) >= 5:
        p = flush[:5]
    elif len(run) == 5:
        p = run
    elif len(groups[0]) == 3:
        p = groups[0]
    elif pairs >= 2:
        p = groups[0] + groups[1]
    elif s["discards_left"] and s["boss_key"] != "bl_needle":
        keep = (
            max([flush, run, groups[0] * 2], key=len)
            if pairs
            else max(flush, run, key=len)
        )
        toss = [i for i in reversed(range(len(s["hand"]))) if i not in keep][:5]
        if toss:
            return {"cmd": "discard", "positions": sorted(toss)}
        p = groups[0]
    else:
        p = groups[0]
    if s["boss_key"] == "bl_psychic" or rng.random() < 0.25:
        p = (p + [i for i in range(len(s["hand"])) if i not in p])[:5]
    return {"cmd": "play", "positions": sorted(p)}


def use(cmd, i, key, s):
    n = TARGETS.get(key, 0)
    if n > len(s["hand"]) or (key in NEED_JOKER and not s["jokers"]):
        return None
    return {"cmd": cmd, "index": i, "targets": list(range(n))}


def choices(s, seen, rng, history):
    state = s["state"]
    cash = s["dollars"]
    if state == "BLIND_SELECT":
        tag = next(b["tag"] for b in s["blinds"].values() if b["status"] == "SELECT")
        if tag and rng.random() < (0.72 if TAGS[tag] not in seen["Tag"] else 0.17):
            yield {"cmd": "skip_blind"}
        yield {"cmd": "select_blind"}
    elif state == "SELECTING_HAND":
        for i, c in enumerate(s["consumables"]):
            if a := use("use_consumable", i, c["key"], s):
                yield a
        yield hand_action(s, rng)
    elif state == "ROUND_EVAL":
        yield {"cmd": "cash_out"}
    elif state == "SHOP":
        sh = s["shop"]
        options = []
        if (
            len(s["jokers"]) > 1
            and history[-1]["cmd"] != "move_joker"
            and rng.random() < 0.35
        ):
            yield {"cmd": "move_joker", "from": 0, "to": 1}
        for group in ("cards", "packs", "vouchers"):
            for i, c in enumerate(sh[group]):
                if c["cost"] > cash:
                    continue
                key = c["key"]
                kind = SETS.get(key)
                cmd = {
                    "packs": "buy_pack",
                    "vouchers": "buy_voucher_at",
                    "cards": {
                        "Joker": "buy_joker",
                        "Planet": "buy_consumable",
                        "Tarot": "buy_consumable",
                        "Spectral": "buy_consumable",
                    }.get(kind, "buy_playing_card"),
                }[group]
                weight = (
                    2
                    if group == "packs"
                    else 3
                    if group == "vouchers"
                    else 1.5
                    if key not in seen[kind]
                    else 0
                )
                options.append((weight + rng.random() * 2, {"cmd": cmd, "index": i}))
        if cash >= s["reroll_cost"] and rng.random() < 0.2:
            yield {"cmd": "reroll"}
        if s["jokers"] and (
            len(s["jokers"]) >= s["joker_slots"] or rng.random() < 0.12
        ):
            for i, j in enumerate(s["jokers"]):
                if not j["eternal"]:
                    yield {"cmd": "sell_joker", "index": i}
        for _, a in sorted(options, key=lambda x: -x[0]):
            yield a
        yield {"cmd": "end_shop"}
    elif s.get("pack"):
        options = list(enumerate(s["pack"]["cards"]))
        rng.shuffle(options)
        for i, c in sorted(
            options, key=lambda x: x[1]["key"] in seen[SETS.get(x[1]["key"])]
        ):
            if a := use("pack_pick", i, c["key"], s):
                yield a
        yield {"cmd": "pack_skip"}


HANDS = {
    "hand_high": "S_A",
    "hand_pair": "S_A H_A",
    "hand_two_pair": "S_A H_A S_K H_K",
    "hand_three": "S_A H_A C_A",
    "hand_straight": "S_A H_K C_Q D_J S_T",
    "hand_flush": "S_A S_K S_Q S_J S_2",
    "hand_house": "S_A H_A C_A D_K S_K",
    "hand_four": "S_A H_A C_A D_A",
    "hand_straight_flush": "S_A S_K S_Q S_J S_T",
    "hand_five": "S_A H_A C_A D_A S_A",
    "hand_flush_house": "S_A S_A S_A S_K S_K",
    "hand_flush_five": "S_A S_A S_A S_A S_A",
}


def probe(key):
    if key in HANDS:
        fronts = HANDS[key].split()
        return [
            {"cmd": "select_blind"},
            *[{"cmd": "set_front", "key": k, "index": i} for i, k in enumerate(fronts)],
            {"cmd": "play", "positions": list(range(len(fronts)))},
        ]
    if key in TAGS.values():
        return [{"cmd": "force_tag", "key": key}, {"cmd": "skip_blind"}]
    if key in BOSSES:
        return [
            {"cmd": "force_boss", "key": key},
            {"cmd": "skip_blind"},
            {"cmd": "skip_blind"},
            {"cmd": "select_blind"},
            {"cmd": "play", "positions": [0, 1, 2, 3, 4]},
        ]
    if SETS[key] == "Voucher":
        return [{"cmd": "redeem_voucher", "key": key}, {"cmd": "select_blind"}]
    if SETS[key] == "Joker":
        return [
            {"cmd": "add_joker", "key": key},
            {"cmd": "select_blind"},
            {"cmd": "play", "positions": [0, 1, 2, 3, 4]},
        ]
    actions = [{"cmd": "add_joker", "key": "j_joker"}, {"cmd": "select_blind"}]
    if key == "c_fool":
        actions.extend(
            [
                {"cmd": "add_consumable", "key": "c_pluto"},
                {"cmd": "use_consumable", "index": 0, "targets": []},
            ]
        )
    return actions + [
        {"cmd": "add_consumable", "key": key},
        {
            "cmd": "use_consumable",
            "index": 0,
            "targets": list(range(TARGETS.get(key, 0))),
        },
    ]


def cover(before, a, s, seen):
    cmd = a["cmd"]
    if cmd == "new_run":
        seen["Back"].add(a["deck_key"])
    if cmd == "skip_blind":
        seen["Tag"].add(
            next(
                TAGS[b["tag"]]
                for b in before["blinds"].values()
                if b["status"] == "SELECT"
            )
        )
    if cmd == "select_blind" and before["blinds"]["boss"]["status"] == "SELECT":
        seen["Boss"].add(before["boss_key"])
    if cmd == "play":
        seen["Joker"].update(j["key"] for j in before["jokers"])
        seen["Hand"].update(
            k
            for k, v in s["hand_levels"].items()
            if v["played"] > before["hand_levels"][k]["played"]
        )
    if cmd in ("use_consumable", "pack_pick"):
        c = (
            before["consumables"]
            if cmd == "use_consumable"
            else before["pack"]["cards"]
        )[a["index"]]
        k = c["key"]
        if SETS.get(k) in ("Tarot", "Spectral", "Planet"):
            seen[SETS[k]].add(k)
    if cmd in ("redeem_voucher", "buy_voucher_at"):
        seen["Voucher"].update(set(s["used_vouchers"]) - set(before["used_vouchers"]))
    if cmd == "buy_pack":
        seen["Pack"].add(s["pack"]["kind"])


def run(out, name, start, seen, script=None):
    rng = random.Random(start["seed"])
    history = []
    s = None
    local = defaultdict(set)
    record = {"name": name, "actions": history}
    begin = time.monotonic()
    with ExitStack() as stack:
        rust, lua = [
            stack.enter_context(
                subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
                )
            )
            for cmd in (
                [ROOT / "engine/target/release/examples/replay_cli"],
                [sys.executable, ROOT / "tools/headless_oracle/bundled.py"],
            )
        ]
        for step in range(201 if script is None else len(script) + 2):
            if step == 0:
                candidates = [start]
            elif script is None:
                candidates = choices(s, seen, rng, history)
            elif step > len(script):
                break
            else:
                candidates = [script[step - 1]]
            for a in candidates:
                request = a
                if step == 0:
                    request = dict(a, unlocked=list(SETS), discovered=list(SETS))
                e = exchange(rust, json.dumps(request))
                if e["ok"]:
                    break
            else:
                record["stop"] = "refused"
                record["attempt"] = a
                break
            o = exchange(lua, tsv(step, a))
            if o["step"] != step or o["cmd"] != a["cmd"]:
                raise RuntimeError(
                    f"{name}: oracle response out of sync at step {step}"
                )
            if not o["ok"]:
                record["stop"] = o["err"]
                record["attempt"] = a
                break
            history.append(a)
            cover(s, a, e, local)
            s = e
            left, right = view(e, False), view(o, True)
            delta = {
                k: [left.get(k), right.get(k)]
                for k in sorted(left.keys() | right.keys())
                if left.get(k) != right.get(k)
            }
            if delta:
                record["diff"] = delta
                break
            if e["state"] == "GAME_OVER" or e["retail_won"]:
                record["stop"] = "loss" if e["state"] == "GAME_OVER" else "win"
                break
        else:
            record["stop"] = "cap"
    for k, v in local.items():
        seen[k].update(v)
    record["coverage"] = {k: sorted(v) for k, v in local.items()}
    record["seconds"] = time.monotonic() - begin
    (out / (name + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    print(
        name,
        len(history) - 1,
        record.get("stop", ""),
        ",".join(record.get("diff", {})),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--games", type=int, default=90)
    parser.add_argument("--replay", type=Path)
    keys = (
        list(HANDS)
        + list(TAGS.values())
        + BOSSES
        + [
            k
            for k, v in SETS.items()
            if v in ("Joker", "Tarot", "Spectral", "Voucher", "Planet")
        ]
    )
    parser.add_argument("--only", choices=keys, metavar="PROBE")
    args = parser.parse_args()
    if args.only and args.replay:
        parser.error("select either --only or --replay")
    if not args.only and not args.replay and any(args.out.glob("*.json")):
        parser.error("use a fresh output directory for each campaign")
    args.out.mkdir(parents=True, exist_ok=True)
    if "1.0.1o" not in (Path(os.environ["BALATRO_SRC"]) / "globals.lua").read_text():
        parser.error("requires 1.0.1o")
    seen = defaultdict(set)
    begin = time.monotonic()
    if args.replay:
        start, *actions = read_trace(args.replay)
        run(args.out, args.replay.stem, start, seen, actions)
        return
    if not args.only:
        for i in range(args.games):
            seed = f"DF{i:06d}"
            run(
                args.out,
                seed,
                {
                    "cmd": "new_run",
                    "seed": seed,
                    "deck_key": DECKS[i % len(DECKS)],
                    "stake": [1, 8][i // len(DECKS) % 2],
                },
                seen,
            )
    for key in keys:
        if not args.only or args.only == key:
            run(
                args.out,
                key,
                {"cmd": "new_run", "seed": "FUZZ0001", "deck_key": "b_red", "stake": 1},
                seen,
                probe(key),
            )
    print("seconds", time.monotonic() - begin)


if __name__ == "__main__":
    main()
