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


@pytest.fixture(params=[4, 8])
def mixed_lanes(request):
    config = {'obs_version': 5}
    hand = dict(jokers=['j_baron', 'j_mime'], hand=[], ante=3, consumables=['c_chariot'])
    shop = dict(jokers=[], deck=[], shop_jokers=['j_joker'], ante=3, dollars=20.)
    seeds = [f'P{i:07d}' for i in range(8)]
    vec = be.BalatroVecEnv(len(seeds), config, threads=request.param)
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


OBS_WIDTH = 52326
OBS_TAIL = OBS_WIDTH - 13417
PREVIEW = slice(14019, 52069)


def check_strided(vec, obs_f):
    expected = np.concatenate(vec.all_previews_v33(), axis=1)
    assert np.isfinite(expected).all()
    obs_f[:, PREVIEW] = np.nan
    before = obs_f.view(np.uint32).copy()
    assert vec.fill_previews_v33_strided_into(obs_f) is None
    bits = obs_f.view(np.uint32)
    np.testing.assert_array_equal(bits[:, :14019], before[:, :14019])
    np.testing.assert_array_equal(bits[:, -257:], before[:, -257:])
    np.testing.assert_array_equal(bits[:, PREVIEW], expected.view(np.uint32))
    return expected


def test_strided_mixed_lanes_reset_and_disjoint_output(mixed_lanes):
    vec, seeds, *_ = mixed_lanes
    obs_f = np.arange(len(seeds) * OBS_WIDTH, dtype=np.float32).reshape(len(seeds), OBS_WIDTH)
    vec.bind_buffers({'obs_f': obs_f}, obs_tail=OBS_TAIL)
    separate = np.full_like(obs_f, -0.0)
    for order in (seeds, seeds[::-1]):
        vec.reset_arrays(order)
        expected = check_strided(vec, obs_f)
        bound = obs_f.copy()
        check_strided(vec, separate)
        np.testing.assert_array_equal(obs_f.view(np.uint32), bound.view(np.uint32))
        standalone = np.empty_like(expected, order='C')
        assert vec.fill_previews_v33_into(standalone) is None
        np.testing.assert_array_equal(standalone, expected)


def step(vec, action):
    z = np.zeros(2, np.int64)
    return vec.step_arrays(z + action, z - 1, z - 1, np.full((2, 3), -1, np.int64), z)


def test_strided_replay_hold_and_auto_reset():
    vec = be.BalatroVecEnv(2, {'obs_version': 5, 'max_steps': 2})
    obs_f = np.full((2, OBS_WIDTH), -7., np.float32)
    vec.bind_buffers({'obs_f': obs_f}, obs_tail=OBS_TAIL)
    vec.reset_arrays(['P0000000', 'P0000001'])
    vec.set_hold([0])

    assert step(vec, 0) == 0  # Select blind, then save the live decision prefix.
    handle = vec.snapshot(0)
    live = check_strided(vec, obs_f)
    assert step(vec, -1) == 2  # First legal action reaches the step limit on both lanes.
    assert vec.held_done() == [True, False]
    assert [lane for lane, _, _ in vec.take_finished()] == [1]
    np.testing.assert_array_equal(obs_f[:, PREVIEW], live)  # Caller-owned tail is stale.
    ended = check_strided(vec, obs_f)
    assert not np.array_equal(ended[1], live[1])
    assert step(vec, 0) == 0  # No-op on held lane, select blind on the auto-reset lane.
    advanced = check_strided(vec, obs_f)
    np.testing.assert_array_equal(advanced[0], ended[0])
    assert not np.array_equal(advanced[1], ended[1])
    vec.restore([0], [handle])
    vec.free_snapshots([handle])
    restored = check_strided(vec, obs_f)
    np.testing.assert_array_equal(restored[0], live[0])
    np.testing.assert_array_equal(restored[1], advanced[1])


def test_strided_rejects_invalid_outputs_without_writes():
    vec = be.BalatroVecEnv(2, {'obs_version': 5})
    shape = (2, OBS_WIDTH)
    storage = np.ones(2 * OBS_WIDTH + 1, np.float32)
    bound = storage[:-1].reshape(shape)
    overlap = np.ones(shape, np.float32)
    vec.bind_buffers({'obs_f': bound, 'reward': overlap[1, -2:]}, obs_tail=OBS_TAIL)
    vec.reset_arrays(['P0000000', 'P0000001'])
    readonly = np.ones(shape, np.float32)
    readonly.flags.writeable = False
    misaligned = np.ndarray(shape, np.float32, buffer=bytearray(bound.nbytes + 1), offset=1)
    for out in (
        np.ones(shape, np.float64), np.ones(shape, np.int32), bound[:1], bound.ravel(),
        np.ones((2, OBS_WIDTH - 1), np.float32), bound[:, PREVIEW],
        np.ones(shape, np.float32, order='F'), np.ones((2, OBS_WIDTH * 2), np.float32)[:, ::2],
        bound[::-1], readonly, misaligned, storage[1:].reshape(shape), overlap,
    ):
        before = out.tobytes()
        with pytest.raises((TypeError, ValueError)):
            vec.fill_previews_v33_strided_into(out)
        assert out.tobytes() == before
    with pytest.raises(TypeError):
        vec.fill_previews_v33_strided_into(None)
    # Even a contiguous slice of the bound storage is forbidden to the standalone API.
    alias = bound.ravel()[:2 * 38050].reshape(2, 38050)
    with pytest.raises(ValueError):
        vec.fill_previews_v33_into(alias)


def test_strided_rejects_negative_singleton_row_stride():
    vec = be.BalatroVecEnv(1, {'obs_version': 5})
    vec.reset_arrays(['P0000000'])
    out = np.ones((1, OBS_WIDTH), np.float32)[::-1]
    assert out.flags.c_contiguous and out.strides[0] < 0
    with pytest.raises(ValueError):
        vec.fill_previews_v33_strided_into(out)
    assert (out == 1).all()
