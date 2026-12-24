"""Run against the public-firewall + shop-preview wheel."""
import numpy as np
import pytest

from balatro_env import BalatroVecEnv


@pytest.mark.parametrize('size,count', [(8, 1), (28, 8), (32, 16)])
def test_edit_sidecar_is_fresh_zero_even_for_large_death_boards(size, count):
    env = BalatroVecEnv(2, dict(obs_version=5, ordered_targets=True), threads=1)
    env.set_rung_curriculum([dict(
        kind='hand', ante=3, boss='bl_wall', dollars=30.,
        hand=[(2 + i % 13, 'steel', 'spades') for i in range(size)],
        jokers=['j_baron', 'j_mime', 'j_perkeo'], consumables=['c_death'] * count,
    )], [1.])
    env.reset_arrays(['AX000001', 'AX000002'])
    previous = env.edit_preview_v31()
    assert previous.shape == (2, 4032) and previous.dtype == np.float32
    previous.fill(np.nan)
    current = env.edit_preview_v31()
    assert np.isnan(previous).all()
    assert current.shape == previous.shape and not current.any()
