#![cfg(feature = "shop-preview")]
use balatro_engine::game::{BlindState::Upcoming, State};
use balatro_engine::item_gen::shop_voucher_card;
use balatro_env::{
    core::{Action, EnvConfig, EnvCore},
    preview_v3::{forecast_panel_v33 as legacy, forecast_panel_v34 as panel},
    whatif,
};

fn shop(boss: &str, jokers: &[&str]) -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("AX000001");
    e.build_shop_rung(
        &jokers.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        &[],
        &[],
        1,
        50.,
        boss,
        1,
    )
    .unwrap();
    e.game.hand_size = 1;
    for c in &mut e.game.deck.cards {
        c.id = 13;
    }
    e
}

fn checked(e: &EnvCore) -> [f32; 14] {
    let row = panel(e);
    assert!(row.iter().all(|v| v.is_finite()));
    assert_eq!(panel(e), row);
    assert_eq!(panel(&e.clone()), row);
    row
}

fn margin(score: f64, target: f64) -> f32 {
    ((1. + score).log2() - (1. + target).log2()) as f32
}

#[test]
fn paired_targets_and_clean_plant_control() {
    let mut e = shop("bl_plant", &[]);
    for c in &mut e.game.deck.cards {
        c.perma_bonus = 150.;
    }
    for (boss, goal, active, disabled_goal, flip) in [
        ("bl_plant", 600., 20., 600., 1.),
        ("bl_wall", 1200., 660., 600., 1.),
        ("bl_final_vessel", 1800., 660., 600., 1.),
        ("bl_needle", 300., 165., 300., 1.),
        ("bl_house", 600., 660., 600., 0.),
    ] {
        e.game.boss = boss.into();
        let row = checked(&e);
        assert_eq!(row[..10], legacy(&e));
        assert_eq!(checked(&e), row);
        assert_eq!(row[4], margin(active, goal), "{boss}");
        assert_eq!(row[10], margin(660., disabled_goal));
        assert_eq!(row[11], (row[10] - row[4]) / 8.);
        assert_eq!(row[12], flip);
        assert_eq!(row[13], f32::from(active >= goal / 4. && active < goal));
    }
    e.game.boss = "bl_plant".into();
    e.game.ante_scaling = 2;
    let deficit = checked(&e);
    assert!(deficit[10] < 0. && deficit[11] > 0.);
    assert_eq!(deficit[12], 0.);
}

#[test]
fn quarter_threshold_uses_unlogged_total() {
    let mut e = shop("bl_needle", &[]);
    e.game.deck.cards.truncate(2);
    for (c, id) in e.game.deck.cards.iter_mut().zip([9, 10]) {
        c.id = id;
        c.perma_bonus = 60.;
    }
    // Three 74s and two 75s. The logged margin passes -2, but 74.4 < 75.
    let row = checked(&e);
    assert_eq!(row[4], margin(74.4, 300.));
    assert!(row[4] > -2.);
    assert_eq!(row[13], 0.);
    e.game.deck.cards[0].id = 10;
    assert_eq!(checked(&e)[13], 1.);
}

#[test]
fn restored_resources_and_repeat_context() {
    let mut e = shop("bl_water", &["j_banner"]);
    for d in [4, 2, 0] {
        e.game.round_resets_discards = d;
        let row = checked(&e);
        assert_eq!(row[4], margin(60., 600.));
        assert_eq!(row[10], margin(60. + 120. * d as f64, 600.));
    }
    let e = shop("bl_water", &["j_burglar", "j_banner"]);
    let row = checked(&e);
    assert_eq!(row[4], margin(7. * 15., 600.));
    assert_eq!(row[10], margin(7. * (15. + 30. * row[7] as f64), 600.));
    let mut e = shop("bl_eye", &["j_card_sharp"]);
    for h in [4, 2, 1] {
        e.game.round_resets_hands = h;
        let row = checked(&e);
        assert_eq!(row[4], margin(15., 600.));
        assert_eq!(row[10], margin(15. + 45. * (h - 1) as f64, 600.));
    }
    let mut e = shop("bl_needle", &["j_burglar", "j_blueprint"]);
    e.config.auto_order = true;
    for (swap, added) in [(false, 3.), (true, 6.), (false, 3.)] {
        e.config.copier_phase_swap = swap;
        let row = checked(&e);
        assert_eq!(row[5], 1. + added);
        assert_eq!(row[10], margin(15. * (4. + added as f64), 300.));
    }
}

#[test]
fn manacle_shortens_only_the_active_v34_deal() {
    let mut e = shop("bl_manacle", &[]);
    assert_eq!(checked(&e)[3..6], [0.; 3]);
    e.game.hand_size = 2;
    let row = checked(&e);
    assert_eq!(row[4], margin(60., 600.));
    assert_eq!(row[10], margin(240., 600.));
    assert_eq!(legacy(&e)[4], row[10]);
    assert_eq!(checked(&e), row);
}

#[test]
fn cache_tracks_chicot_levels_vouchers_and_restore() {
    let mut e = shop("bl_wall", &["j_chicot", "j_joker"]);
    let saved = e.game.clone();
    let base = checked(&e);
    assert_eq!(base[4], base[10]);
    assert_eq!(base[11..13], [0.; 2]);
    e.game.jokers[0].debuff = true;
    let active = checked(&e);
    assert!(active[4] < base[4]);
    assert_eq!(active[10], base[10]);
    e.game.jokers[1].mult += 2.;
    let boosted = checked(&e);
    assert!(boosted[10] > active[10]);
    e.set_hand_levels(&[("High Card".into(), 3)]).unwrap();
    let level = checked(&e);
    assert!(level[10] > boosted[10]);
    e.game.shop.as_mut().unwrap().voucher =
        Some(shop_voucher_card(&mut e.game.item_ctx, "v_grabber"));
    let posted = checked(&e);
    assert_eq!(posted[8], 1.);
    e.game.boss_rerolled = true;
    assert_eq!(checked(&e), posted);
    e.game.boss = "bl_needle".into();
    assert_ne!(checked(&e)[10], posted[10]);
    e.reset("AX000002");
    assert_ne!(checked(&e), base);
    e.game = saved;
    assert_eq!(checked(&e), base);
}

#[test]
fn public_gates_and_shuffled_stock() {
    let mut e = shop("bl_plant", &["j_joker"]);
    e.game.hand_size = 8;
    for (i, c) in e.game.deck.cards.iter_mut().enumerate() {
        c.id = 2 + (i % 13) as i32;
    }
    let row = checked(&e);
    for seed in 0..64 {
        let mut twin = whatif::world(&e, seed);
        assert_eq!(panel(&twin), row);
        twin.game.state = State::PackOpen;
        twin.game.hand = twin.game.deck.cards.drain(..8).collect();
        assert_eq!(panel(&twin), row);
        twin.game.hand[0].face_down = true;
        assert_eq!(panel(&twin), [0.; 14]);
    }
    for key in ["bl_small", "unknown"] {
        e.game.boss = key.into();
        let invalid = checked(&e);
        assert_eq!(invalid[3..6], [0.; 3]);
        assert_eq!(invalid[10..], [0.; 4]);
    }
    e.game.boss = "bl_plant".into();
    e.game.blind_states = [Upcoming; 3];
    let hidden = checked(&e);
    assert_eq!(hidden[3..6], [0.; 3]);
    assert_eq!(hidden[10..], [0.; 4]);
    e.game.boss = "bl_final_vessel".into();
    assert_eq!(checked(&e), hidden);
    e.step(&Action::EndShop).unwrap();
    assert_eq!(checked(&e)[3], 1.);
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(panel(&e), [0.; 14]);
    e.reset("ACORN21A");
    e.set_jokers(&["j_blueprint".into(), "j_joker".into()])
        .unwrap();
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    for seed in 0..64 {
        let mut twin = whatif::world(&e, seed);
        if seed % 2 == 0 {
            twin.game.jokers.reverse();
            twin.game.joker_meta.reverse();
        }
        assert_eq!(panel(&twin), [0.; 14]);
    }
}
