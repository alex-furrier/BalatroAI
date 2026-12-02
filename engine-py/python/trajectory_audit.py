"""Optional root lineage and sample accounting for controlled wall-start PPO comparisons."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def public_hash(arrays, lane):
    h = hashlib.sha256()
    for key in ("obs_f", "obs_i", "mask_b", "mask_i"):
        h.update(arrays[key][lane].tobytes())
    return h.hexdigest()


class TrajectoryAudit:
    def __init__(self, vec, arrays, seeds_path, run_dir, n, total):
        seeds = json.loads(Path(seeds_path).read_text())
        if len(seeds) != n + total or len(set(seeds)) != len(seeds):
            raise ValueError(
                "Explicit origins must be distinct and cover initial lanes and every planned reset"
            )
        self.pool = seeds[n:]
        self.vec = vec
        self.arrays = arrays
        self.out = run_dir
        self.events = (run_dir / "lineage.jsonl").open("x", buffering=1)
        self.lanes = list(seeds[:n])
        self.entry_by_lane = [None] * n
        self.entries = {}
        self.entry_views = {}
        self.rows = Counter()
        self.rows_per_entry = Counter()
        self.natural_roots = set(self.lanes)
        self.worlds = set()
        self.seen_steps = 0
        self.n = n
        self.restores = 0
        self.eligible_resets = 0
        self.reward_rows = Counter()
        vec.reset_arrays(self.lanes)
        # VecCore.plan_step consumes one sequential candidate per lane at every tick,
        # even if the lane continues. No adaptive or outcome-selected origins.
        vec.set_curriculum(self.pool, 1.0)
        assert list(vec.current_seeds()) == self.lanes
        self.event("initial", roots=self.lanes)

    def event(self, kind, **fields):
        self.events.write(
            json.dumps({"type": kind, "decisions": self.seen_steps, **fields}) + "\n"
        )

    def before(self):
        p = self.vec.lane_progress()
        assert np.all(p["stake"] == 8)
        for lane, (ante, origin) in enumerate(
            zip(p["ante"], p["restart"], strict=True)
        ):
            entry = self.entry_by_lane[lane]
            assert (entry is None) == (origin == 0)
            self.rows["natural" if entry is None else "practice", int(ante)] += 1
            if entry is not None:
                self.rows_per_entry[entry] += 1

    def after(self, obs):
        reward = self.arrays["reward"]
        assert np.all((reward == 0) | (reward == 1))
        assert np.array_equal(reward != 0, (self.arrays["terminated"] != 0) & (self.arrays["final_won"] != 0))
        for lane in np.flatnonzero(reward):
            src = "natural" if self.entry_by_lane[lane] is None else "practice"
            self.reward_rows[src] += 1
        ring_before = bool(self.entries)
        taken, restored = self.vec.wall_events()
        restored = dict(restored)
        done = np.flatnonzero(self.arrays["terminated"] | self.arrays["truncated"])
        post = list(self.vec.current_seeds()) if taken or len(done) else None
        lp = self.vec.lane_progress() if taken or restored else None
        for lane, entry in taken:
            assert entry not in self.entries and self.entry_by_lane[lane] is None
            root = self.lanes[lane]
            assert (
                post[lane] == root
                and lp["restart"][lane] == 0
                and 3 <= lp["ante"][lane] <= 6
            )
            ante = int(lp["ante"][lane])
            view = public_hash(self.arrays, lane)
            self.entries[entry] = (root, ante, view)
            self.entry_views[entry] = {
                k: self.arrays[k][lane].copy()
                for k in ("obs_f", "obs_i", "mask_b", "mask_i")
            }
            self.event(
                "take",
                lane=lane,
                entry=entry,
                root=root,
                ante=ante,
                view=view,
                deck_size=int(obs["deck_aux"][lane, :3].sum()),
                joker_ids=[int(j) for j in obs["jokers_id"][lane] if j],
                enhancements=obs["deck_aux"][lane, 3:11].astype(int).tolist(),
            )
        if ring_before:
            self.eligible_resets += len(done)
        assert set(restored).issubset(set(done))
        for lane0 in done:
            lane = int(lane0)
            outcome = dict(
                lane=lane,
                completed_root=self.lanes[lane],
                completed_entry=self.entry_by_lane[lane],
                final_ante=int(self.arrays["final_ante"][lane]),
                won=int(self.arrays["final_won"][lane]),
                truncated=int(self.arrays["truncated"][lane]),
            )
            self.lanes[lane] = post[lane]
            self.entry_by_lane[lane] = restored.get(lane)
            if lane in restored:
                entry = restored[lane]
                root, ante, view = self.entries[entry]
                if (
                    lp["restart"][lane] != ante
                    or public_hash(self.arrays, lane) != view
                ):
                    before = self.entry_views[entry]
                    np.savez_compressed(
                        self.out / "public-restore-mismatch.npz",
                        **{"original_" + k: v for k, v in before.items()},
                        **{
                            "restored_" + k: self.arrays[k][lane].copy() for k in before
                        },
                    )
                    raise ValueError(
                        f"Source public observation or mask changed restoring entry {entry}, ante {ante}, origin {root}"
                    )
                assert (
                    post[lane] != root
                    and post[lane] not in self.worlds
                    and post[lane] not in self.natural_roots
                )
                self.worlds.add(post[lane])
                self.restores += 1
                self.event(
                    "restore",
                    entry=entry,
                    source_root=root,
                    world=post[lane],
                    ante=ante,
                    view=view,
                    **outcome,
                )
            else:
                assert post[lane] == self.pool[self.seen_steps + lane]
                assert (
                    post[lane] not in self.worlds
                    and post[lane] not in self.natural_roots
                )
                self.natural_roots.add(post[lane])
                self.event("natural", next_root=post[lane], **outcome)
        self.seen_steps += self.n

    def flush(self):
        nums = np.array(list(self.rows_per_entry.values()), float)
        data = {
            "steps": self.seen_steps,
            "positive_reward_rows": dict(self.reward_rows),
            "eligible_resets": self.eligible_resets,
            "frontiers": [
                {"seed": seed, "entry": e}
                for seed, e in zip(self.lanes, self.entry_by_lane, strict=True)
            ],
            "natural_origins": len(self.natural_roots),
            "sampled_worlds": len(self.worlds),
            "takes": len(self.entries),
            "restores": self.restores,
            "distinct_restored_entries": len(nums),
            "effective_entries_by_rows": float(nums.sum() ** 2 / (nums @ nums))
            if len(nums)
            else 0.0,
            "rows_by_source_ante": {
                f"{source}-{ante}": v for (source, ante), v in sorted(self.rows.items())
            },
            "rows_by_entry": dict(self.rows_per_entry),
            "ring": self.vec.wall_stats(),
        }
        assert sum(self.rows.values()) == self.seen_steps
        tmp = self.out / "exposure.tmp"
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(self.out / "exposure.json")
