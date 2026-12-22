"""Run directly with the shop-preview extension on PYTHONPATH."""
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


@unittest.skipUnless(hasattr(be.BalatroVecEnv, 'shop_preview'), 'requires shop-preview')
def test_real_episodes():
    seeds = list(range(600000, 600016))
    v, b = start(seeds, 2)
    control, ref = start(seeds, 2)
    seen = set()
    live = np.ones(len(seeds), bool)
    while live.any():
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
    assert seen == {8, 12}


if __name__ == '__main__':
    test_hidden_twins()
    test_real_episodes()
    print('PASS: 24 hidden worlds, both Acorn orders, 16 complete packed episodes')
