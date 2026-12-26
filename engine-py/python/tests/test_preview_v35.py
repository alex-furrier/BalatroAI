"""v3.5 producer semantics on the existing preview layouts."""
import numpy as np
import pytest

import balatro_env as be

pytestmark = pytest.mark.skipif(
    not hasattr(be.BalatroEnv, 'shop_preview'), reason='requires shop-preview'
)

CONFIG = {'obs_version': 5}
SEEDS = ['P0000000', 'P0000001']
SHOP = dict(jokers=['j_blueprint', 'j_green_joker', 'j_ramen'], deck=[],
            shop_jokers=['j_joker'], ante=3, dollars=20.)
HAND = dict(jokers=[], hand=[(12, 'none', 'clubs'), (2, 'gold', 'clubs')],
            consumables=['c_death', 'c_deja_vu'], ante=3)


def test_producer_version():
    assert type(be.PREVIEW_SEMANTICS_VERSION) is int
    assert be.PREVIEW_SEMANTICS_VERSION == 35


def test_shop_copier_and_partner_drag():
    env = be.BalatroEnv(CONFIG)
    env.reset(SEEDS[0])
    env.debug_build_shop(**SHOP)
    moves = np.asarray(env.move_preview_v32()).reshape(24, 24, 4)
    np.testing.assert_array_equal(moves.diagonal(), 0)
    np.testing.assert_array_equal(moves[0, 1], moves[1, 0])
    measured, delta, targets, side = moves[0, 1]
    assert measured == 1 and delta > 0
    assert targets == 25 * 2 + 3 and side == 0  # Green Joker -> Ramen


def test_death_overwrite_and_red_seal():
    env = be.BalatroEnv(CONFIG)
    env.reset(SEEDS[0])
    env.step({'type': 0})
    env.debug_build(**HAND)
    edits = np.asarray(env.edit_preview_v33()).reshape(21, 32, 15)
    np.testing.assert_array_equal(edits[0, :2, 10], [2, 1])
    np.testing.assert_array_equal(edits[0, :2, 3], [1, -1])
    np.testing.assert_array_equal(edits[1, :2, 4], [1.25, 1.25])


def check(vec, obs, shops):
    scalar = be.BalatroEnv(CONFIG)
    moves, edits = [], []
    for seed, shop in zip(SEEDS, shops):
        scalar.reset(seed)
        if shop:
            scalar.debug_build_shop(**SHOP)
        else:
            scalar.step({'type': 0})
            scalar.debug_build(**HAND)
        moves.append(scalar.move_preview_v32())
        edits.append(scalar.edit_preview_v33())
    np.testing.assert_array_equal(vec.move_preview_v32(), moves)
    np.testing.assert_array_equal(vec.all_previews_v32()[1], moves)
    np.testing.assert_array_equal(vec.edit_preview_v33(), edits)
    for all_previews, fill, fill_strided, width, slab in (
        (vec.all_previews_v33, vec.fill_previews_v33_into, vec.fill_previews_v33_strided_into,
         38050, np.empty((2, 52326), np.float32)),
        (vec.all_previews_v34, vec.fill_previews_v34_into, vec.fill_previews_v34_strided_into,
         40209, obs),
    ):
        rows = all_previews()
        np.testing.assert_array_equal(rows[1], moves)
        np.testing.assert_array_equal(rows[3], edits)
        out = np.full((2, width), np.nan, np.float32)
        fill(out)
        slab[:, 14019:-257] = np.nan
        fill_strided(slab)
        expected = np.concatenate(rows, axis=1)
        np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(slab[:, 14019:-257], expected)


def test_bindings_across_reset_and_partial_restore():
    vec = be.BalatroVecEnv(2, CONFIG)
    obs = np.empty((2, 54485), np.float32)
    vec.bind_buffers({'obs_f': obs}, obs_tail=41068)

    vec.set_rung_curriculum([dict(kind='shop', **SHOP)], [1.])
    vec.reset_arrays(SEEDS)
    check(vec, obs, [True, True])
    handle = vec.snapshot(0)
    vec.set_rung_curriculum([dict(kind='hand', **HAND)], [1.])
    vec.reset_arrays(SEEDS)
    check(vec, obs, [False, False])
    vec.restore([0], [handle])
    vec.free_snapshots([handle])
    check(vec, obs, [True, False])
