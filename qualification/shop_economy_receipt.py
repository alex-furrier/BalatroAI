"""Replay the frozen source tapes to count financial and hidden-feature exposure."""

import json
from collections import Counter

import numpy as np
from gold_shop_census import OUT, PLANETS, E, O, dollars, g, get
from local_eval import be, digest
from strategy_audit import R


def main():
    source = get(OUT / "census.json")
    shops = {
        (s["seed"], s["step"]): s
        for s in source["considered_shops"]
        if not s["reasons"]
    }
    opportunities = []
    exposure = {r["seed"]: set() for r in source["roots"]}
    steps = 0
    for path in sorted(OUT.glob("source-*.npz")):
        with np.load(path, allow_pickle=False) as tape:
            seeds = tape["seeds"].tolist()
            env = be.BalatroVecEnv(
                len(seeds), json.loads(str(tape["config"])), threads=1
            )
            env.reset_arrays(seeds)
            arr = env.buffers()
            commands = tape["commands"]
            lives = tape["live"]
            hashes = tape["sha256"]
            for t, (cmd, live, expect) in enumerate(
                zip(commands, lives, hashes, strict=True), start=1
            ):
                obs = E.P.obs_dict(arr["obs_f"], arr["obs_i"])
                pre = []
                for i in np.flatnonzero(live):
                    seed = seeds[i]
                    labels = exposure[seed]
                    if obs["global"][i, 3] > 0.5:
                        mods = obs["deck_mods"][i]
                        if ((mods[:, 20] > 0.5) & (mods[:, 17] == 6)).any():
                            labels.add("shop_with_stone_in_base_deck_tokens")
                        o = obs["tok_r5"][
                            i, R["TOK_SHOP0"] : R["TOK_SHOP0"] + obs["shop"].shape[1]
                        ]
                        if ((o[:, 20] > 0.5) & (o[:, 17] == 6)).any():
                            labels.add("fresh_shop_stone_offer")
                        if cmd[i, 0] == O.A_BUY:
                            _, keys = O.shop_context(arr, i)
                            j = int(cmd[i, 2])
                            if 0 <= j < len(keys) and keys[j] in (
                                "v_hieroglyph",
                                "v_petroglyph",
                            ):
                                labels.add("ante_decreasing_purchase")
                    pack = obs["pack"][i]
                    if (
                        (pack[:, 20] > 0.5)
                        & (pack[:, 17] == 6)
                        & (pack[:, :13].sum(axis=1) > 0)
                    ).any():
                        labels.add("revealed_pack_stone_with_rank")
                    if (seed, t) not in shops:
                        continue
                    s = shops[seed, t]
                    legal = [
                        x
                        for x in s["offers"]
                        if x["native_buy"]
                        and x["price"] > 0
                        and (x["kind"] in ("joker", "voucher") or x["id"] in PLANETS)
                    ]
                    assert (
                        len(legal)
                        and not s["reasons"]
                        and cmd[i].tolist() == s["stock_action"]
                    )
                    chosen = (
                        next((x for x in legal if x["row"] == int(cmd[i, 2])), None)
                        if cmd[i, 0] == O.A_BUY
                        else None
                    )
                    member = bool(chosen or cmd[i, 0] in (O.A_REROLL, O.A_END_SHOP))
                    pre.append(
                        (
                            i,
                            {
                                "root": seed,
                                "step": t,
                                "assigned_ante": s["ante"],
                                "stock_verb": s["stock_verb"],
                                "selected_offer": chosen,
                                "proposal_in_three_families": member,
                                "cash_before": s["cash"],
                                "credit_adjusted_funds": s["cash"]
                                - s["bankruptcy_threshold"],
                                "reroll": s["reroll_price"],
                                "cheapest_eligible_buy": min(x["price"] for x in legal),
                            },
                        )
                    )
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
                assert digest(arr, live) == expect.tobytes()
                gl = E.P.obs_dict(arr["obs_f"], arr["obs_i"])["global"]
                for i, record in pre:
                    record["cash_after_native_action"] = dollars(gl[i, 21])
                    opportunities.append(record)
                steps += int(live.sum())
    assert len(opportunities) == len(shops) and len(exposure) == 96
    g.write(
        OUT / "source-audit.json",
        {
            "replayed_decisions": steps,
            "opportunities": opportunities,
            "exposure_by_root": {k: sorted(v) for k, v in exposure.items()},
            "exposure_roots": dict(
                Counter(label for v in exposure.values() for label in v)
            ),
            "interpretation": "A Stone in deck tokens can have a known prior front. Fresh revealed Stone offers are tracked separately. Ante-decreasing purchase alone does not demonstrate an Orbital disclosure.",
        },
    )


if __name__ == "__main__":
    main()
