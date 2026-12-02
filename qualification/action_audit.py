"""Count observed choices against public action availability on the recorded trajectories."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from local_eval import be, digest, evalkit


def audit(folder):
    report = {}
    for stake in (1, 8):
        with (folder / f"released-{stake}.csv").open() as src:
            outcomes = {r["seed"]: int(r["won"]) for r in csv.DictReader(src)}
        groups = {"win": {}, "loss": {}}
        for tape in sorted(folder.glob(f"tape-{stake}-*.npz")):
            with np.load(tape, allow_pickle=False) as z:
                seeds = z["seeds"].tolist()
                outcome = np.array([outcomes[s] for s in seeds])
                env = be.BalatroVecEnv(
                    len(seeds), json.loads(str(z["config"])), threads=2
                )
                arrays = env.buffers()
                env.reset_arrays(seeds)
                for cmd, live, expected in zip(
                    z["commands"], z["live"], z["sha256"], strict=True
                ):
                    for action, name in enumerate(evalkit.ACTION_NAMES):
                        offered = arrays["mask_b"][
                            :, evalkit._TYPE_OFF + action
                        ].astype(bool)
                        selected = cmd[:, 0] == action
                        assert not np.any(live & selected & ~offered)
                        for group, w in (("win", 1), ("loss", 0)):
                            active = live & (outcome == w)
                            row = groups[group].setdefault(
                                name,
                                {
                                    "eligible_decisions": 0,
                                    "chosen": 0,
                                    "chosen_with_target": 0,
                                },
                            )
                            row["eligible_decisions"] += int(np.sum(active & offered))
                            row["chosen"] += int(np.sum(active & selected))
                            row["chosen_with_target"] += int(
                                np.sum(active & selected & (cmd[:, -1] > 0))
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
                    assert not np.any(arrays["fallback"][live])
                    assert digest(arrays, live) == expected.tobytes()
        report[str(stake)] = groups
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(json.dumps(audit(a.folder), indent=2) + "\n")
