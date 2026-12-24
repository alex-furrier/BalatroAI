//! A manual drag chooses the next event's neighbours, not the macro's copy class.
use balatro_engine::hand_eval::HandType;
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::spec::A_MOVE_JOKER;

fn shop(keys: [&str; 3]) -> EnvCore {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.auto_order = true;
    cfg.auto_card_order = true;
    cfg.copier_phase_swap = true;
    let mut e = EnvCore::new(cfg);
    e.reset("AS000001");
    let deck = vec![(10, "none".into(), "s".into()); 30];
    e.build_shop_rung(&keys.map(String::from), &deck, &[], 2, 20., "bl_wall", 0)
        .unwrap();
    e
}

fn hand(keys: [&str; 3]) -> EnvCore {
    let mut e = shop(keys);
    e.step(&Action::EndShop).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    e.game.blind.as_mut().unwrap().chips = 1e12;
    e
}

fn play(e: &mut EnvCore, expected: f64) {
    let preview = 2f64.powf(16. * e.obs().sub_play[2] as f64) - 1.;
    assert!(
        (preview - expected).abs() < 0.001,
        "{preview} vs {expected}"
    );
    assert_eq!(
        e.step(&Action::Play(vec![0]))
            .unwrap()
            .last_play
            .unwrap()
            .score,
        expected
    );
}

#[test]
fn both_copiers_can_leave_a_trigger_and_recover_the_retail_score() {
    for trigger in ["j_mail", "j_burglar", "j_certificate"] {
        for (trapped, scoring, from, to) in [
            (
                ["j_blueprint", trigger, "j_cavendish"],
                ["j_blueprint", "j_cavendish", trigger],
                2,
                1,
            ),
            (
                [trigger, "j_cavendish", "j_brainstorm"],
                ["j_cavendish", trigger, "j_brainstorm"],
                1,
                0,
            ),
        ] {
            let mut e = hand(trapped);
            let mut control = hand(scoring);
            // Certificate can add a random card; compare the same ordinary Ten.
            for env in [&mut e, &mut control] {
                env.game.hand.retain(|c| c.id == 10 && c.seal.is_none());
            }
            play(&mut e.clone(), 45.);
            play(&mut control, 135.);
            let drag = Action::MoveJoker(from, to);
            assert!(e.legal_actions().contains(&drag), "{trapped:?}");
            let hands = e.game.hands_left;
            e.step(&drag).unwrap();
            assert_eq!(e.game.hands_left, hands);
            play(&mut e, 135.);
        }
    }
}

#[test]
fn manual_lower_score_stands_for_one_action_then_search_resumes() {
    let keys = ["j_blueprint", "j_cavendish", "j_joker"];
    let mut e = hand(keys);
    e.set_jokers(&keys.map(String::from)).unwrap();
    e.step(&Action::MoveJoker(2, 1)).unwrap();
    assert_eq!(e.game.jokers[1].kind.key(), "j_joker");
    assert!(e.game.best_joker_order_for_hand().unwrap().changed);
    play(&mut e, 405.);
    assert!(!e.game.best_joker_order_for_hand().unwrap().changed);
}

fn size(e: &EnvCore) -> usize {
    e.game.deck.cards.len() + e.game.hand.len() + e.game.discard_pile.len()
}

#[test]
fn first_discard_and_first_play_fire_only_on_the_selected_event() {
    let mut e = hand(["j_blueprint", "j_cavendish", "j_burnt"]);
    e.step(&Action::MoveJoker(2, 1)).unwrap();
    assert_eq!(e.game.levels.get(HandType::HighCard).level, 1);
    for _ in 0..2 {
        e.step(&Action::Discard(vec![0])).unwrap();
        assert_eq!(e.game.levels.get(HandType::HighCard).level, 3);
    }
    let mut e = hand(["j_cavendish", "j_dna", "j_brainstorm"]);
    let before = size(&e);
    e.step(&Action::MoveJoker(1, 0)).unwrap();
    assert_eq!(size(&e), before);
    for _ in 0..2 {
        e.step(&Action::Play(vec![0])).unwrap();
        assert_eq!(size(&e), before + 2);
    }
}

#[test]
fn explicit_blind_target_beats_phase_swap_without_replaying_burglar() {
    let mut e = shop(["j_blueprint", "j_burglar", "j_cavendish"]);
    e.step(&Action::EndShop).unwrap();
    let mut auto = e.clone();
    auto.step(&Action::SelectBlind).unwrap();
    e.step(&Action::MoveJoker(2, 1)).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(auto.game.hands_left, e.game.hands_left + 3);
}

#[test]
fn move_limits_pins_and_dagger_still_apply() {
    let mut e = hand(["j_blueprint", "j_mail", "j_cavendish"]);
    e.config.move_budget = 0;
    assert!(!e.masks().action_type[A_MOVE_JOKER]);
    e.config.move_budget = 1;
    e.step(&Action::MoveJoker(2, 1)).unwrap();
    assert!(!e.masks().action_type[A_MOVE_JOKER]);
    e.step(&Action::Discard(vec![0])).unwrap();
    e.config.move_budget = -1;
    for _ in 0..2 {
        e.step(&Action::MoveJoker(2, 1)).unwrap();
    }
    assert!(!e.masks().action_type[A_MOVE_JOKER]);
    let mut e = hand(["j_blueprint", "j_mail", "j_cavendish"]);
    e.game.jokers[0].pinned = true;
    assert!(!e.masks().joker_move[0]);
    assert!(e.validate(&Action::MoveJoker(0, 1)).is_err());
    assert!(!e.legal_actions().contains(&Action::MoveJoker(0, 1)));
    let mut e = shop(["j_ceremonial", "j_mail", "j_blueprint"]);
    e.step(&Action::EndShop).unwrap();
    e.step(&Action::MoveJoker(2, 1)).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    assert!(!e.game.has_joker("j_blueprint"));
    assert!(e.game.has_joker("j_mail"));
}
