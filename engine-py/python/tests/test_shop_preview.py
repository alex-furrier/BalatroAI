"""Run directly with the shop-preview extension on PYTHONPATH."""
import struct
import sys
import unittest
from pathlib import Path

import numpy as np
import balatro_env as be

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_shop_preview import CONFIG, actions, start, view


@unittest.skipUnless(hasattr(be.BalatroEnv, 'shop_preview'), 'requires shop-preview')
def test_hidden_twins():
    e = be.BalatroEnv(CONFIG)
    e.reset('PUBLIC')
    e.debug_build_shop(['j_hanging_chad', 'j_blueprint'], [], ['j_photograph', 'j_joker'], 1, 20.)
    expected = e.shop_preview()
    assert expected.shape == (2, 12) and expected[0, 9] > expected[0, 8]
    for seed in range(24):
        e.determinize(seed)
        np.testing.assert_array_equal(expected, e.shop_preview())
    e.reset('LATER')
    e.debug_build_shop([], [], ['j_constellation', 'j_hologram', 'j_green_joker', 'j_mail'], 1, 30.)
    later = e.shop_preview()
    np.testing.assert_array_equal(later[:, 2], np.arange(4))
    assert (later[:, 4] == 1).all()
    assert not later[[0, 1, 3], 8:].any()  # zero response is still a valid option
    for reverse in (False, True):
        v, b = start([100, 100], 1)
        v.n_fixture_v1('swap', reverse)
        v.step_arrays(*actions(b))
        assert view(b, 'obs_f', 'global')[:, 1].all()
        assert v.shop_preview().shape == (0, 12)


@unittest.skipUnless(hasattr(be.BalatroVecEnv, 'preview_v32'), 'requires shop-preview')
def test_all_previews_v32_owned_in_lane_order():
    v = be.BalatroVecEnv(8, {'obs_version': 5}, threads=2)
    v.set_rung_curriculum([
        dict(kind='hand', jokers=['j_baron', 'j_mime'], ante=3),
        dict(kind='shop', shop_jokers=['j_joker'], ante=3, dollars=20.),
    ], [.5, .5])
    seeds = [f'P{i:07d}' for i in range(8)]
    v.reset_arrays(seeds)
    separate = v.refill_preview_v32(), v.move_preview_v32(), v.preview_v32()
    fused = v.all_previews_v32()
    assert isinstance(fused, tuple) and len(fused) == 3
    for got, expected in zip(fused, separate):
        assert got.dtype == np.float32 and got.flags.c_contiguous and got.flags.owndata
        assert np.any(expected != expected[0])
        np.testing.assert_array_equal(got, expected)
    v.reset_arrays(seeds[::-1])
    for fresh, old, expected in zip(v.all_previews_v32(), fused, separate):
        fresh.fill(np.nan)
        np.testing.assert_array_equal(old, expected)


@unittest.skipUnless(hasattr(be.BalatroVecEnv, 'shop_preview'), 'requires shop-preview')
def test_real_episodes():
    seeds = list(range(600000, 600016))
    v, b = start(seeds, 2)
    control, ref = start(seeds, 2)
    seen = set()
    live = np.ones(len(seeds), bool)
    prefixes = 0
    while live.any():
        records = v.shop_preview_v21()
        assert len(records) == len(seeds)
        for lane, record in enumerate(records):
            if not record:
                continue
            assert isinstance(record, bytes) and (len(record) - 80) % 144 == 0
            for pos in range(80, len(record), 144):
                verb, slot = record[pos:pos + 2]
                mask = {8: 'shop_mask', 12: 'pack_mask'}[verb]
                assert view(b, 'mask_b', mask)[lane, slot]
                assert np.isfinite(struct.unpack_from('<16f', record, pos + 80)).all()
            prefixes += 1
        rows = v.shop_preview()
        assert rows.dtype == np.float64 and rows.shape[1] == 12 and np.isfinite(rows).all()
        np.testing.assert_array_equal(rows, v.shop_preview())
        for key in b:
            np.testing.assert_array_equal(b[key], ref[key], err_msg=key)
        if 'TIER_C_ABI' in be.env_spec():
            for key, value in v.transition_arrays().items():
                np.testing.assert_array_equal(value, control.transition_arrays()[key])
        for verb, mask in ((8, 'shop_mask'), (12, 'pack_mask')):
            legal = view(b, 'mask_b', mask)
            direct = rows[(rows[:, 1] == verb) & (rows[:, 3] < 0)]
            if len(direct):
                seen.add(verb)
            assert sorted(map(tuple, direct[:, [0, 2]])) == list(zip(*np.nonzero(legal & live[:, None])))
        act = actions(b)
        old = rows.copy()
        v.step_arrays(*act)
        control.step_arrays(*act)
        np.testing.assert_array_equal(rows, old)
        np.testing.assert_array_equal(b['terminated'], ref['terminated'])
        assert not b['truncated'].any()
        live &= ~b['terminated'].astype(bool)
    assert seen == {8, 12} and prefixes > 0


@unittest.skipUnless(hasattr(be.BalatroEnv, 'shop_preview_v21'), 'requires shop-preview')
def test_capability_wire():
    e = be.BalatroEnv(CONFIG)
    for keys, responses in [
        (['j_green_joker', 'j_mail', 'j_constellation', 'j_hologram'], [(4, 1), (5, 5), (6, .1), (8, .25)]),
        (['j_fortune_teller', 'j_madness', 'j_perkeo', 'j_red_card'], [(7, 1), (9, .5), (10, 1), (11, 3)]),
        (['j_campfire'], [(12, .25)]),
    ]:
        e.reset('EVENTS')
        e.debug_build_shop([], [], keys, 1, 30.)
        data = e.shop_preview_v21()
        assert len(data) == 80 + 144 * len(keys)
        for slot, (channel, expected) in enumerate(responses):
            start = 80 + 144 * slot
            for probe in range(5):
                verb, pointer, ident, flags, *values = struct.unpack_from('<BBBBfff', data, start + 16 * probe)
                assert (verb, pointer, ident) == (8, slot, probe) and flags & 1
                assert np.max(np.abs(values)) <= 1
                assert bool(flags & 16) == (not any(values))
            cap = struct.unpack_from('<16f', data, start + 80)
            assert np.isclose(cap[channel], expected), (keys[slot], cap)
        for seed in range(32):
            e.determinize(seed)
            assert data == e.shop_preview_v21()


@unittest.skipUnless(hasattr(be.BalatroVecEnv, 'shop_preview_v21'), 'requires shop-preview')
def test_market_hidden_prefixes():
    v, buf = start(list(range(700000, 700064)), 2)
    checked = 0
    while checked < 32 and not all(v.held_done()):
        records = v.shop_preview_v21()
        lanes = [i for i, data in enumerate(records) if data][:32-checked]
        if lanes:
            handles = [v.snapshot(i) for i in lanes]
            v.restore(lanes, handles, [900000 + checked + i for i in lanes])
            assert v.shop_preview_v21() == records
            v.restore(lanes, handles)
            v.free_snapshots(handles)
            checked += len(lanes)
        v.step_arrays(*actions(buf))
    assert checked == 32


@unittest.skipUnless(hasattr(be.BalatroVecEnv, 'shop_preview_v21'), 'requires shop-preview')
def test_boss_pulse_alongside_market():
    # PULSE000 loses the boss on the same tick that lane 1 has a Joker offer.
    seeds = ['PULSE000', 700000]
    for mode in ('held', 'auto', 'restore', 'reset'):
        v, buf = start(seeds, 1)
        if mode == 'auto':
            v.set_hold([0], False)
        snap = v.snapshot(0)
        for verb in (1, 1, 0, 2, 2, 2, 2):
            assert v.boss_results() == [None, None]
            act = actions(buf)
            act[0][0] = verb
            act[1][0] = view(buf, 'mask_b', 'play_sub_mask')[0].argmax()
            v.step_arrays(*act)
            assert not buf['fallback'].any()
        assert buf['terminated'][0]
        assert v.boss_results() == [(61., 600.), None]
        boss, market = v.shop_preview_v21()
        assert not boss and market and market[80] == 8
        assert v.boss_results() == [(61., 600.), None]
        if mode == 'restore':
            v.restore([0], [snap])
        elif mode == 'reset':
            v.reset_arrays(seeds)
        else:
            v.step_arrays(*actions(buf))
        assert v.boss_results() == [None, None]


if __name__ == '__main__':
    test_hidden_twins()
    test_real_episodes()
    test_capability_wire()
    test_market_hidden_prefixes()
    test_boss_pulse_alongside_market()
    print('PASS: hidden worlds, Acorn, 16 packed episodes and all nine event channels')
