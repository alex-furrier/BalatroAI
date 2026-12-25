"""A single-env snapshot keeps the highest blind paid before an ante rollback."""

import balatro_env as be


def test_restore_keeps_dense_reward_progress():
    env = be.BalatroEnv(dict(obs_version=5, endless=True, reward_blind_base=1.0))
    env.reset("LATCH001")
    env.step(dict(type=0))  # Select Small
    env.debug_build([], [], ante=6, wall=1.0)
    play = dict(type=2, cards=[0])
    assert env.step(play)[1] == 6 / 8
    for action in (14, 15, 0):  # Cash out, leave shop, select Big
        env.step(dict(type=action))
    env.debug_build([], [], ante=5, wall=1.0)
    snapshot = env.clone_state()
    env.reset("RESET001")
    env.restore_state(snapshot)
    _, reward, _, _, _, info = env.step(play)
    assert info["blind_cleared"] and reward == 0.0
