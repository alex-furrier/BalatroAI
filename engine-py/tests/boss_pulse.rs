use balatro_engine::game::{BlindKind, BlindState, State};
use balatro_env::core::{Action, EnvConfig, EnvCore};

#[test]
fn selection_loss_is_zero_only_for_the_actual_boss() {
    for boss in [false, true] {
        let mut env = EnvCore::new(EnvConfig::default().with_obs_version(5));
        env.reset("ZERODEAL");
        env.game.hand_size = if boss { 1 } else { 0 };
        if boss {
            env.game.blind_states = [BlindState::Defeated, BlindState::Defeated, BlindState::Select];
            env.game.blind_on_deck = BlindKind::Boss;
            env.game.boss = "bl_manacle".into();
        }
        let result = env.step(&Action::SelectBlind).unwrap();
        assert!(result.terminated && env.game.state == State::GameOver);
        let blind = env.game.blind.as_ref().unwrap();
        assert!(blind.chips > 0.0);
        assert_eq!(result.boss_result, boss.then_some((0.0, blind.chips)));
    }
}
