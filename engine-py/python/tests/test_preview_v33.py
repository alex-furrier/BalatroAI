"""v3.3 preview bindings: lane order, scalar parity and snapshot ownership."""
import numpy as np
import pytest

import balatro_env as be

pytestmark = pytest.mark.skipif(
    not hasattr(be.BalatroEnv, 'shop_preview'), reason='requires shop-preview'
)

SURFACES = (
    ('refill_preview_v33', 9555),
    ('move_preview_v32', 2304),
    ('preview_v33', 16101),
    ('edit_preview_v33', 10080),
    ('forecast_panel_v33', 10),
)


@pytest.fixture
def mixed_lanes():
    config = {'obs_version': 5}
    hand = dict(jokers=['j_baron', 'j_mime'], hand=[], ante=3, consumables=['c_chariot'])
    shop = dict(jokers=[], deck=[], shop_jokers=['j_joker'], ante=3, dollars=20.)
    seeds = [f'P{i:07d}' for i in range(8)]
    vec = be.BalatroVecEnv(len(seeds), config, threads=2)
    vec.set_rung_curriculum([dict(kind='hand', **hand), dict(kind='shop', **shop)], [.5, .5])
    _, _, infos = vec.reset(seeds)
    assert {info['rung'] for info in infos} == {0, 1}

    return vec, seeds, infos, config, hand, shop


def test_all_previews_v33_owned_in_lane_order(mixed_lanes):
    vec, seeds, infos, config, hand, shop = mixed_lanes
    fused = vec.all_previews_v33()
    assert isinstance(fused, tuple) and len(fused) == len(SURFACES)
    separate = [getattr(vec, name)() for name, _ in SURFACES]
    for batch, single, (_, width) in zip(fused, separate, SURFACES):
        for rows in (batch, single):
            assert rows.shape == (len(seeds), width) and rows.dtype == np.float32
            assert rows.flags.c_contiguous and rows.flags.owndata
            assert np.isfinite(rows).all()
        np.testing.assert_array_equal(batch, single)

    scalar = be.BalatroEnv(config)
    for lane, (seed, info) in enumerate(zip(seeds, infos)):
        scalar.reset(seed)
        if info['rung'] == 0:
            scalar.step({'type': 0})  # Select blind before constructing the hand.
            scalar.debug_build(**hand)
        else:
            scalar.debug_build_shop(**shop)
        for rows, (name, width) in zip(fused, SURFACES):
            row = getattr(scalar, name)()
            assert isinstance(row, list) and len(row) == width
            np.testing.assert_array_equal(rows[lane], row, err_msg=f'{name} lane {lane}')

    for batch in fused:
        batch[0].fill(np.nan)
    for batch, single, fresh in zip(fused, separate, vec.all_previews_v33()):
        np.testing.assert_array_equal(batch[1:], single[1:])
        np.testing.assert_array_equal(fresh, single)

    vec.reset_arrays(seeds[::-1])
    for batch, single, fresh in zip(fused, separate, vec.all_previews_v33()):
        fresh.fill(np.nan)
        assert np.isnan(batch[0]).all()
        np.testing.assert_array_equal(batch[1:], single[1:])


def test_fill_previews_v33_into_reuses_poisoned_rows(mixed_lanes):
    vec, seeds, *_ = mixed_lanes
    out = np.empty((len(seeds), 38050), dtype=np.float32)
    for reset in (False, True):
        if reset:
            vec.reset_arrays(seeds[::-1])
        expected = np.concatenate(vec.all_previews_v33(), axis=1)
        out.fill(np.nan)
        assert vec.fill_previews_v33_into(out) is None
        np.testing.assert_array_equal(out, expected)


def test_fill_previews_v33_into_rejects_invalid_outputs_without_writes():
    vec = be.BalatroVecEnv(2, {'obs_version': 5})
    vec.reset(['P0000000', 'P0000001'])
    shape = (2, 38050)
    readonly = np.ones(shape, np.float32)
    readonly.flags.writeable = False
    misaligned = np.ndarray(shape, np.float32, buffer=bytearray(readonly.nbytes + 1), offset=1)
    overlap = np.ones(shape, np.float32)
    vec.bind_buffers({'reward': overlap[1, :2]})
    for out in (
        np.ones(shape, np.float64), np.ones(shape, np.int32),
        np.ones((1, 38050), np.float32), np.ones((2, 38049), np.float32),
        np.ones(shape, np.float32).ravel(), np.ones(shape, np.float32, order='F'),
        np.ones((2, 76100), np.float32)[:, ::2], readonly, misaligned, overlap,
    ):
        before = out.copy()
        with pytest.raises((TypeError, ValueError)):
            vec.fill_previews_v33_into(out)
        np.testing.assert_array_equal(out, before)
    with pytest.raises(TypeError):
        vec.fill_previews_v33_into(None)
