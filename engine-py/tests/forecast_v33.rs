#![cfg(feature = "shop-preview")]
use balatro_engine::game::{
    BlindState::{Defeated, Upcoming},
    State,
};
use balatro_engine::item_gen::shop_voucher_card;
use balatro_env::{
    core::{Action, EnvConfig, EnvCore},
    preview_v3::forecast_panel_v33 as panel,
    spec::SHOP_VOUCHER_ROW,
    whatif,
};

fn shop(jokers: &[&str]) -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("AX000001");
    e.build_shop_rung(
        &jokers.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        &[],
        &[],
        8,
        50.,
        "bl_house",
        1,
    )
    .unwrap();
    e
}

fn checked(e: &EnvCore) -> [f32; 10] {
    let row = panel(e);
    assert!(row.iter().all(|v| v.is_finite()));
    assert_eq!(row, panel(e));
    assert_eq!(row, panel(&e.clone()));
    row
}

#[test]
fn shop_select_play_reset_and_restore() {
    let mut e = shop(&[]);
    let saved = e.game.clone();
    let shop = checked(&e);
    assert_eq!(shop[0], 1.);
    assert_eq!(shop[..3], shop[3..6]);
    e.step(&Action::EndShop).unwrap();
    assert_eq!(e.game.state, State::BlindSelect);
    assert_eq!(checked(&e), shop);
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(panel(&e), [0.; 10]);
    e.reset("AX000002");
    let fresh = checked(&e);
    assert_eq!((fresh[0], fresh[3]), (1., 1.));
    assert_ne!(fresh, shop);
    e.game = saved;
    assert_eq!(checked(&e), shop);
    e.done = true;
    assert_eq!(panel(&e), [0.; 10]);
}

#[test]
fn hidden_boss_and_order_are_not_inputs_even_in_packs() {
    let mut e = shop(&[]);
    e.game.blind_states = [Upcoming; 3];
    let row = checked(&e);
    assert_eq!(row[0], 1.);
    assert_eq!(row[3..6], [0.; 3]);
    for seed in 0..5 {
        let mut twin = whatif::world(&e, seed);
        twin.game.boss = "bl_final_vessel".into();
        twin.game.deck.cards.reverse();
        assert_eq!(checked(&twin), row);
        twin.game.state = State::PackOpen;
        twin.game.hand = twin.game.deck.cards.drain(..8).collect();
        assert_eq!(checked(&twin), row);
        twin.game.hand[0].face_down = true;
        assert_eq!(panel(&twin), [0.; 10]);
    }
}

#[test]
fn next_and_visible_boss_have_separate_goals_and_hand_limits() {
    let mut e = shop(&[]);
    e.game.blind_states = [Defeated, Upcoming, Upcoming];
    for c in &mut e.game.deck.cards {
        c.id = 13;
    }
    e.game.hand_size = 1;
    let control = checked(&e);
    assert_eq!(control[2], control[6]);
    assert_eq!(control[5], control[6]);
    let total = 15. * control[6] as f64; // high card: 5 + king
    for boss in [
        "bl_house",
        "bl_wall",
        "bl_final_vessel",
        "bl_needle",
        "bl_eye",
        "bl_plant",
    ] {
        e.game.boss = boss.into();
        let row = checked(&e);
        assert_eq!(row[..3], control[..3]);
        assert_eq!(row[3], 1.);
        let limited = matches!(boss, "bl_needle" | "bl_eye");
        assert_eq!(row[5], if limited { 1. } else { control[6] });
        let projected = if limited {
            15.
        } else if boss == "bl_plant" {
            5. * control[6] as f64
        } else {
            total
        };
        let expected = (1. + projected).log2() - (1. + e.game.blind_requirements().chips[2]).log2();
        assert!(
            (row[4] as f64 - expected).abs() < 1e-5,
            "{boss}: {row:?} expected {expected}"
        );
    }
}

#[test]
fn voucher_deltas_match_redemption_and_disappear_after_purchase() {
    for (key, delta) in [
        ("v_grabber", [1., 0.]),
        ("v_nacho_tong", [1., 0.]),
        ("v_wasteful", [0., 1.]),
        ("v_recyclomancy", [0., 1.]),
        ("v_hieroglyph", [-1., 0.]),
        ("v_petroglyph", [0., -1.]),
    ] {
        let mut e = shop(&[]);
        assert_eq!(checked(&e)[8..], [0., 0.]);
        let voucher = shop_voucher_card(&mut e.game.item_ctx, key);
        e.game.shop.as_mut().unwrap().voucher = Some(voucher);
        let before = checked(&e);
        assert_eq!(before[8..], delta);
        e.step(&Action::Buy(SHOP_VOUCHER_ROW)).unwrap();
        let after = checked(&e);
        assert_eq!(after[8..], [0., 0.]);
        assert_eq!(after[6..8], [before[6] + delta[0], before[7] + delta[1]]);
    }
}

#[test]
fn warm_board_reacts_to_modifiers_deck_levels_and_observatory() {
    let mut e = shop(&["j_joker"]);
    e.game.hand_size = 1;
    let base = checked(&e);
    e.game.jokers[0].mult += 10.;
    let joker = checked(&e);
    assert!(joker[1] > base[1]);
    for c in &mut e.game.deck.cards {
        c.perma_bonus = 50.;
    }
    let deck = checked(&e);
    assert!(deck[1] > joker[1]);
    e.set_hand_levels(&[("High Card".into(), 20)]).unwrap();
    let level = checked(&e);
    assert!(level[1] > deck[1]);
    e.set_consumables(&["c_pluto".into()]).unwrap();
    assert_eq!(checked(&e), level);
    e.game.debug_redeem_voucher("v_observatory");
    let planet = checked(&e);
    assert!(planet[1] > level[1]);
    e.set_consumables(&["c_mars".into()]).unwrap();
    assert_eq!(checked(&e), level);
}
