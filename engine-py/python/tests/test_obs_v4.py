"""Python-side checks of observation v4 (config keys, packed layout, v3 identity,
clone/restore of the move counter). The heavy fidelity / fairness tests live in
Rust (`engine-py/tests/obs_v4.rs`); array-API == dict-API equivalence for the new
fields is in `test_array_equivalence.py` / `test_death_pack.py`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import balatro_env as be  # noqa: E402
import packed  # noqa: E402
from randpol import random_actions  # noqa: E402

SPEC = be.env_spec()
P = SPEC["PACKED"]
V4_KEYS = ("sub_play", "g_pv", "shop_x", "pack_x", "jokers_x", "g_x")
V4_SHAPES = {
    "sub_play": (637, 12), "g_pv": (24,), "shop_x": (9, 4), "pack_x": (5, 4),
    "jokers_x": (10, 8), "g_x": (40,),
}
N = 16


def test_layout_appends_v4_after_v3():
    f = P["obs_f"]
    names = list(f)
    if "F_TRANSITION" in SPEC:
        assert SPEC["TIER_C_ABI"] == 3 and "transition" not in names
        assert len(SPEC["BOSS_POOL_KEYS"]) == 28
        assert len(SPEC["BOSS_TEMPO_FIELDS"]) == 32
    assert names[-10:-4] == list(V4_KEYS)         # the revision-5 arrays follow
    assert names[-4:] == ["g_r5", "tok_r5", "x5", "g_build"]   # then the build goal (docs/BUILD_GOALS.md)
    for k, shp in V4_SHAPES.items():
        assert tuple(f[k]["shape"]) == shp and f[k]["len"] == int(np.prod(shp))
    # v3 fields keep their exact layout: the first OBS_F_V3 columns are untouched.
    assert P["OBS_F_V3"] == 2368
    assert f["global"]["offset"] + f["global"]["len"] == P["OBS_F_V3"]
    assert f["sub_play"]["offset"] == P["OBS_F_V3"]
    assert f["g_r5"]["offset"] == P["OBS_F_V3"] + 637 * 12 + 24 + 36 + 20 + 80 + 40
    assert f["tok_r5"]["offset"] == f["g_r5"]["offset"] + f["g_r5"]["len"]
    assert f["g_build"]["offset"] == f["x5"]["offset"] + f["x5"]["len"]
    last = f["g_build"]
    assert P["OBS_F"] == last["offset"] + last["len"]
    assert SPEC["MODELED_SKIP_TAGS"] and len(SPEC["MODELED_SKIP_TAGS"]) == 24


@pytest.mark.skipif("F_TRANSITION" not in SPEC, reason="requires tier-c wheel")
@pytest.mark.parametrize("version", [4, 5])
def test_transition_vector_matches_packed_after_deal(version):
    cfg = {"obs_version": version, "auto_card_order": True}
    seeds = [171, 172]
    ref = be.BalatroVecEnv(len(seeds), cfg)
    lean = be.BalatroVecEnv(len(seeds), cfg)
    ref.reset(seeds)
    lean.reset_arrays(seeds)
    obs, *_ = ref.step([{"type": 0} for _ in seeds])  # SelectBlind
    zeros = np.zeros(len(seeds), dtype=np.int64)
    lean.step_arrays(zeros, zeros, zeros, np.zeros((len(seeds), 3), dtype=np.int64), zeros)
    views = lean.transition_arrays()
    offsets = views["transition_offsets"]
    assert offsets.dtype == np.uint32 and len(offsets) == len(seeds) + 1
    assert offsets[0] == 0 and offsets[-1] == views["transition"].nbytes
    assert np.all(offsets[1:] > offsets[:-1])
    for offset in offsets[:-1]:
        lane = views["transition"][int(offset):]
        assert lane[0] == 0x83 and lane[65] == 0x93
        tempo = np.frombuffer(lane, dtype="<f4", count=32, offset=66)
        assert np.isfinite(tempo).all() and tempo[3] > 0 and tempo[6] > 0
        odds = np.frombuffer(lane, dtype="<f4", count=16, offset=1)
        assert odds[SPEC["COMPLETION_FIELDS"].index("High Card")] == 1
        assert SPEC["COMPLETION_FIELDS"][-4:] == ["Spades", "Hearts", "Clubs", "Diamonds"]
        assert np.all((0 <= odds) & (odds <= 1))
    for key in ("transition", "transition_offsets"):
        np.testing.assert_array_equal(obs[key], views[key])


@pytest.mark.skipif('TIER_C_ABI' not in SPEC, reason='requires tier-c wheel')
@pytest.mark.parametrize('ordered', [False, True])
def test_facts_only_keeps_prefix_and_caller_tail(ordered):
    cfg = dict(obs_version=5, auto_card_order=ordered)
    full = be.BalatroVecEnv(2, cfg)
    fast = be.BalatroVecEnv(2, dict(cfg, facts_only=True))
    slab = np.full((2, P['OBS_F'] + 7), -11, np.float32)
    with pytest.raises(ValueError):
        fast.bind_buffers({'obs_f': slab}, obs_tail=6)
    fast.bind_buffers({'obs_f': slab}, obs_tail=7)
    z = np.zeros(2, np.int64)
    for vec in (full, fast):
        vec.reset_arrays([171, 172])
        vec.step_arrays(z, z, z, np.zeros((2, 3), np.int64), z)
    assert slab[:, :-7].tobytes() == full.buffers()['obs_f'].tobytes()
    assert (slab[:, -7:] == -11).all()
    for i in range(2):
        lanes = []
        for vec in (full, fast):
            wire = vec.transition_arrays()
            lo, hi = wire['transition_offsets'][i:i+2]
            lanes.append(wire['transition'][lo:hi].tobytes())
        original, facts = lanes
        assert facts[-2:] == b'\0\0' and len(facts) < len(original)
        assert original.startswith(facts[:-2])


def test_config_keys():
    for bad in ({"obs_version": 6}, {"obs_version": 2}):
        with pytest.raises(ValueError):
            be.BalatroVecEnv(2, bad)
    be.BalatroEnv({"obs_version": 4, "move_budget": 0, "mask_unmodeled_skips": False, "preview": False})
    with pytest.raises(KeyError):
        be.BalatroEnv({"obs_versionn": 4})


def test_v3_default_is_legacy_and_new_fields_zero():
    seeds = list(range(N))
    a = be.BalatroVecEnv(N, {"unlock_mode": "random"})
    b = be.BalatroVecEnv(N, {"unlock_mode": "random", "obs_version": 3})
    oa, ma, _ = a.reset(seeds)
    ob, mb, _ = b.reset(seeds)
    rng = np.random.default_rng(0)
    for step in range(60):
        for k in oa:
            assert np.array_equal(np.asarray(oa[k]), np.asarray(ob[k])), k
        for k in V4_KEYS:
            assert not np.asarray(oa[k]).any(), f"v3 obs has non-zero {k}"
            assert np.asarray(oa[k]).shape == (N,) + V4_SHAPES[k]
        acts = random_actions(ma, rng)
        d = _dicts(a, oa, acts)
        oa, _, _, _, ma, _ = a.step(d)
        ob, _, _, _, mb, _ = b.step(_dicts(b, ob, acts))


def _dicts(vec, obs, acts):
    from policy import actions_to_dicts
    dicts = actions_to_dicts(*acts, np.asarray(obs["consumables_id"]), np.asarray(obs["pack_id"]))
    for i, d in enumerate(dicts):
        if d is None:
            dicts[i] = vec.legal_actions(i)[0]
    return dicts


def test_v4_reset_obs_extends_v3_unchanged():
    seeds = list(range(100, 100 + N))
    a = be.BalatroVecEnv(N, {"unlock_mode": "random", "stake": 8})
    b = be.BalatroVecEnv(N, {"unlock_mode": "random", "stake": 8, "obs_version": 4})
    oa, _, _ = a.reset(seeds)
    ob, _, _ = b.reset(seeds)
    for k in oa:
        if k in ("transition", "transition_offsets"):
            assert not np.asarray(oa[k]).any() and np.asarray(ob[k]).any()
            continue
        if k in V4_KEYS:
            continue
        va, vb = np.asarray(oa[k]), np.asarray(ob[k])
        if k == "global_ids":
            # the one intended difference at BlindSelect: the shop voucher id is
            # hidden until the shop (leak closure iii)
            assert (va[:, 2] > 0).all() and (vb[:, 2] == 0).all()
            va, vb = va[:, [0, 1, 3]], vb[:, [0, 1, 3]]
        assert np.array_equal(va, vb), f"v3 field {k} changed at reset"
    gx = np.asarray(ob["g_x"])
    assert (gx[:, 7] == 1).all() and gx[:, 8:11].all()  # stake 8 one-hot; eternal/perishable/rental on
    gp = np.asarray(ob["g_pv"])
    assert (gp[:, 0] == 0).all()  # BlindSelect: no preview
    assert (gp[:, 7] > 0).all() and (gp[:, 8] > gp[:, 7]).all()  # Small < Big requirement


def test_packed_views_expose_v4_and_match_dict_api():
    v = be.BalatroVecEnv(N, {"unlock_mode": "random", "obs_version": 4})
    ref = be.BalatroVecEnv(N, {"unlock_mode": "random", "obs_version": 4})
    seeds = list(range(N))
    v.reset_arrays(seeds)
    obs, _ = packed.unpack(v.buffers())
    ref_obs, _, _ = ref.reset(seeds)
    for k in V4_KEYS:
        assert obs[k].shape == (N,) + V4_SHAPES[k]
        assert np.array_equal(np.asarray(obs[k]), np.asarray(ref_obs[k])), k


def _build_env(cfg):
    env = be.BalatroEnv(cfg)
    env.reset(seed=7)
    env.step({"type": 0})  # select blind -> SelectingHand
    env.debug_build(["j_joker", "j_greedy_joker", "j_lusty_joker"], [])
    return env


def test_move_counter_clone_restore_and_budget():
    env = _build_env({"obs_version": 4, "move_budget": 3})
    snap0 = env.clone_state()
    for k in range(3):
        _, _, _, _, mask, _ = env.step({"type": 7, "index": 0, "to": 2})
        assert env.obs()["g_pv"][17] == pytest.approx((k + 1) / 4)
    mask = env.masks()
    assert not mask["action_type_mask"][7] and not mask["joker_move_mask"].any()
    with pytest.raises(be.IllegalActionError):
        env.step({"type": 7, "index": 0, "to": 1})
    snap3 = env.clone_state()
    # restore the earlier state: counter back to 0, moves legal again
    env.restore_state(snap0)
    assert env.obs()["g_pv"][17] == 0.0 and env.masks()["action_type_mask"][7]
    # restore the exhausted one: counter and mask follow
    env.restore_state(snap3)
    assert env.obs()["g_pv"][17] == pytest.approx(0.75) and not env.masks()["action_type_mask"][7]
    # any other action resets the counter
    env.step({"type": 3, "cards": [0]}) if env.masks()["action_type_mask"][3] else None
    assert env.obs()["g_pv"][17] == 0.0 and env.masks()["action_type_mask"][7]


def test_move_budget_zero_and_unlimited():
    env = _build_env({"obs_version": 4, "move_budget": 0})
    assert not env.masks()["action_type_mask"][7]
    env = _build_env({"obs_version": 3})  # legacy: unlimited
    for _ in range(8):
        env.step({"type": 7, "index": 0, "to": 2})
    assert env.masks()["action_type_mask"][7]
    env = _build_env({"obs_version": 3, "move_budget": 2})  # explicit key applies in v3 too
    env.step({"type": 7, "index": 0, "to": 2})
    env.step({"type": 7, "index": 0, "to": 2})
    assert not env.masks()["action_type_mask"][7]


def test_preview_flag_and_preview_columns():
    on = _build_env({"obs_version": 4})
    off = _build_env({"obs_version": 4, "preview": False})
    o1, o2 = on.obs(), off.obs()
    assert o1["g_pv"][0] == 1.0 and o1["sub_play"].any()
    assert o2["g_pv"][0] == 0.0 and not o2["sub_play"].any()
    # pace columns are identical in both arms
    for c in (3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
        assert o1["g_pv"][c] == o2["g_pv"][c]
    # best row of the preview equals the max over valid rows
    sp = o1["sub_play"]
    ok = sp[:, 0] == 1
    assert ok.any() and o1["g_pv"][1] == pytest.approx(sp[ok, 2].max())
