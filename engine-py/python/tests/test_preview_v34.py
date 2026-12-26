"""v3.4 public preview ABI: owned snapshots and caller-owned row fills."""
import numpy as np
import pytest

import balatro_env as be

pytestmark = pytest.mark.skipif(
    not hasattr(be.BalatroEnv, 'shop_preview'), reason='requires shop-preview'
)

SURFACES = (
    ('refill_preview_v34', 11466), ('move_preview_v32', 2304),
    ('preview_v33', 16101), ('edit_preview_v33', 10080),
    ('forecast_panel_v34', 14), ('shop_tarot_facts', 48),
    ('tarot_pool_ev', 4), ('acorn_obs', 192),
)
WIDTH = 40209
OBS_WIDTH = 54485
PREVIEW = slice(14019, 54228)
SEEDS = ['P0000000', 'P0000001']


def check_fills(vec, obs_f):
    expected = np.concatenate(vec.all_previews_v34(), axis=1)
    assert np.isfinite(expected).all()
    out = np.full((len(obs_f), WIDTH), np.nan, np.float32)
    assert vec.fill_previews_v34_into(out) is None
    np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
    obs_f[:, PREVIEW] = np.nan
    before = obs_f.view(np.uint32).copy()
    assert vec.fill_previews_v34_strided_into(obs_f) is None
    bits = obs_f.view(np.uint32)
    np.testing.assert_array_equal(bits[:, :14019], before[:, :14019])
    np.testing.assert_array_equal(bits[:, -257:], before[:, -257:])
    np.testing.assert_array_equal(bits[:, PREVIEW], expected.view(np.uint32))
    return expected


@pytest.mark.parametrize('threads', [4, 8])
def test_mixed_lanes_owned_scalar_parity_and_v33_coexistence(threads):
    config = {'obs_version': 5}
    hand = dict(jokers=['j_baron', 'j_mime'], hand=[], ante=3, consumables=['c_chariot'])
    shop = dict(jokers=[], deck=[], shop_jokers=['j_joker'], ante=3, dollars=20.)
    seeds = [f'P{i:07d}' for i in range(8)]
    vec = be.BalatroVecEnv(len(seeds), config, threads=threads)
    vec.set_rung_curriculum([dict(kind='hand', **hand), dict(kind='shop', **shop)], [.5, .5])
    _, _, infos = vec.reset(seeds)
    assert {info['rung'] for info in infos} == {0, 1}
    legacy = np.concatenate(vec.all_previews_v33(), axis=1)
    fused = vec.all_previews_v34()
    assert isinstance(fused, tuple) and len(fused) == len(SURFACES)
    for batch, (name, width) in zip(fused, SURFACES):
        separate = getattr(vec, name)()
        for rows in (batch, separate):
            assert rows.shape == (len(seeds), width) and rows.dtype == np.float32
            assert rows.flags.c_contiguous and rows.flags.owndata
        np.testing.assert_array_equal(batch, separate)

    scalar = be.BalatroEnv(config)
    for lane, (seed, info) in enumerate(zip(seeds, infos)):
        scalar.reset(seed)
        if info['rung'] == 0:
            scalar.step({'type': 0})
            scalar.debug_build(**hand)
        else:
            scalar.debug_build_shop(**shop)
        for rows, (name, width) in zip(fused, SURFACES):
            row = getattr(scalar, name)()
            assert isinstance(row, list) and len(row) == width
            np.testing.assert_array_equal(rows[lane], row, err_msg=f'{name} lane {lane}')

    obs_f = np.full((len(seeds), OBS_WIDTH), -0., np.float32)
    expected = check_fills(vec, obs_f)
    old = np.full((len(seeds), 52326), np.nan, np.float32)
    vec.fill_previews_v33_strided_into(old)
    np.testing.assert_array_equal(old[:, 14019:52069], legacy)
    for rows in fused:
        rows[0].fill(np.nan)
    np.testing.assert_array_equal(check_fills(vec, obs_f), expected)
    vec.reset_arrays(seeds[::-1])
    check_fills(vec, obs_f)
    assert all(np.isnan(rows[0]).all() for rows in fused)


def test_bound_replay_hold_noop_auto_reset_and_disjoint_output():
    vec = be.BalatroVecEnv(2, {'obs_version': 5, 'max_steps': 2})
    obs_f = np.arange(2 * OBS_WIDTH, dtype=np.float32).reshape(2, OBS_WIDTH)
    vec.bind_buffers({'obs_f': obs_f}, obs_tail=41068)
    vec.reset_arrays(SEEDS)
    vec.set_hold([0])

    def step(action):
        z = np.zeros(2, np.int64)
        return vec.step_arrays(z + action, z - 1, z - 1, np.full((2, 3), -1, np.int64), z)

    assert step(0) == 0
    handle = vec.snapshot(0)
    live = check_fills(vec, obs_f.view())
    other = be.BalatroVecEnv(2, {'obs_version': 5})
    other.reset(SEEDS)
    other.step([{'type': 0}, {'type': 0}])
    np.testing.assert_array_equal(other.refill_preview_v34(), live[:, :11466])
    obs_f[:, :13417] = np.nan  # Previews must use the native decision, not writable input.
    before = obs_f.tobytes()
    np.testing.assert_array_equal(check_fills(vec, np.zeros_like(obs_f)), live)
    assert obs_f.tobytes() == before
    assert step(-1) == 2
    assert vec.held_done() == [True, False]
    assert [lane for lane, _, _ in vec.take_finished()] == [1]
    np.testing.assert_array_equal(obs_f[:, PREVIEW], live)  # Stale until explicitly filled.
    ended = check_fills(vec, obs_f)
    assert not np.array_equal(ended[1], live[1])
    assert step(0) == 0  # Held lane is a no-op; auto-reset lane selects blind.
    advanced = check_fills(vec, obs_f)
    np.testing.assert_array_equal(advanced[0], ended[0])
    assert not np.array_equal(advanced[1], ended[1])
    vec.restore([0], [handle])
    vec.free_snapshots([handle])
    restored = check_fills(vec, obs_f)
    np.testing.assert_array_equal(restored[0], live[0])
    np.testing.assert_array_equal(restored[1], advanced[1])


@pytest.mark.parametrize('width', [WIDTH, OBS_WIDTH])
def test_reject_invalid_and_overlapping_outputs_without_writes(width):
    vec = be.BalatroVecEnv(2, {'obs_version': 5})
    shape = (2, width)
    storage = np.ones(2 * OBS_WIDTH + 1, np.float32)
    bound = storage[:-1].reshape(2, OBS_WIDTH)
    overlap = np.ones(shape, np.float32)
    vec.bind_buffers({'obs_f': bound, 'reward': overlap[1, -2:]}, obs_tail=41068)
    vec.reset_arrays(SEEDS)
    fill = vec.fill_previews_v34_into if width == WIDTH else vec.fill_previews_v34_strided_into
    readonly = np.ones(shape, np.float32)
    readonly.flags.writeable = False
    misaligned = np.ndarray(shape, np.float32, buffer=bytearray(readonly.nbytes + 1), offset=1)
    for out in (
        np.ones(shape, np.float64), np.ones(shape, np.int32), overlap[:1], overlap.ravel(),
        np.ones((2, width - 1), np.float32), bound[:, PREVIEW], overlap[::-1],
        np.ones(shape, np.float32, order='F'), np.ones((2, width * 2), np.float32)[:, ::2],
        readonly, misaligned, storage[1:1 + 2 * width].reshape(shape), overlap,
    ):
        before = out.tobytes()
        with pytest.raises((TypeError, ValueError)):
            fill(out)
        assert out.tobytes() == before
    with pytest.raises(TypeError):
        fill(None)


def test_singleton_requires_exact_row_stride_even_for_bound_region():
    vec = be.BalatroVecEnv(1, {'obs_version': 5})
    obs_f = np.ones((1, OBS_WIDTH), np.float32)
    vec.bind_buffers({'obs_f': obs_f}, obs_tail=41068)
    vec.reset_arrays(SEEDS[:1])
    check_fills(vec, obs_f)
    before = obs_f.tobytes()
    assert obs_f[::-1].flags.c_contiguous
    with pytest.raises(ValueError):
        vec.fill_previews_v34_strided_into(obs_f[::-1])
    with pytest.raises(ValueError):
        vec.fill_previews_v34_into(obs_f.ravel()[:WIDTH].reshape(1, WIDTH))
    with pytest.raises(ValueError):
        vec.fill_previews_v34_into(np.ones((1, WIDTH), np.float32)[::-1])
    assert obs_f.tobytes() == before
