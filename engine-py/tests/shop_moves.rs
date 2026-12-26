#![cfg(feature = "shop-preview")]
use balatro_engine::game::{PackItem, PackState, State};
use balatro_env::{
    core::{Action, EnvConfig, EnvCore},
    moves,
    preview_v3::forecast_panel_v34 as panel,
    spec::{A_MOVE_JOKER, MAX_JOKERS_R5 as N, N_SUB},
    whatif,
};

fn shop(stake: u8, jokers: &[&str]) -> EnvCore {
    let mut config = EnvConfig::default().with_obs_version(5);
    config.stake = stake;
    config.auto_order = false;
    let mut e = EnvCore::new(config);
    e.reset("AX000001");
    e.build_shop_rung(
        &jokers.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        &[],
        &["j_bull".into()],
        1,
        50.,
        "bl_house",
        1,
    )
    .unwrap();
    e
}

fn rows(e: &EnvCore) -> Vec<f32> {
    let m = e.masks();
    assert!(m.action_type[A_MOVE_JOKER]);
    let mut out = vec![f32::NAN; moves::WIDTH];
    moves::fill_masked(e, &[0; N_SUB], &m, &mut out);
    assert_eq!(out, moves::packed(e, &[0; N_SUB]));
    out
}

fn cell(rows: &[f32], from: usize, to: usize) -> &[f32] {
    let i = (from * N + to) * 4;
    &rows[i..i + 4]
}

#[test]
fn swashbuckler_refresh_is_shared_by_both_orders() {
    let mut e = shop(1, &["j_swashbuckler", "j_joker"]);
    e.game.jokers[0].mult = 99.; // Stale before the scorer's sell-value refresh.
    let r = rows(&e);
    assert_eq!(cell(&r, 0, 1), &[1., 0., 0., 0.]);
    assert_eq!(cell(&r, 1, 0), cell(&r, 0, 1));
}

#[test]
fn five_matched_log_deltas_and_active_debuff() {
    let mut e = shop(1, &["j_blueprint", "j_joker"]);
    e.game.hand_size = 1;
    e.game.deck.cards.truncate(2);
    for (c, rank) in e.game.deck.cards.iter_mut().zip([9, 10]) {
        c.id = rank;
    }
    // Forecast samples three 9s and two 10s. Losing a +4 copy takes 9x to 5x.
    let loss = |chips: f64| ((1. + 5. * chips) / (1. + 9. * chips)).log2();
    let expected = ((3. * loss(14.) + 2. * loss(15.)) / 5.) as f32;
    let cold = rows(&e);
    assert_eq!(cell(&cold, 0, 1), &[1., expected, 50., 0.]);
    assert_eq!(cell(&cold, 1, 0), cell(&cold, 0, 1));
    let control = e.clone();
    assert_eq!(panel(&e), panel(&control));
    assert_eq!(rows(&control), cold);
    e.game.boss = "bl_plant".into();
    for c in &mut e.game.deck.cards {
        c.id = 13;
    }
    assert_eq!(cell(&rows(&e), 0, 1)[1], loss(5.) as f32);
    e.game.jokers[1].debuff = true;
    assert_eq!(cell(&rows(&e), 0, 1), &[1., 0., 0., 0.]);
    e.game.jokers[1].debuff = false;
    e.game.boss = "bl_manacle".into();
    assert_eq!(cell(&rows(&e), 0, 1), &[0., 0., 50., 0.]);
}

#[test]
fn market_partner_drags_and_hidden_twins() {
    for stake in [1, 4, 5, 8] {
        let mut e = shop(stake, &["j_blueprint", "j_green_joker", "j_ramen"]);
        let base = rows(&e);
        let upgrade = cell(&base, 0, 1);
        assert!(upgrade[1] > 0.);
        assert_eq!(upgrade[2..], [53., 0.]);
        assert_eq!(upgrade, cell(&base, 1, 0));
        assert_eq!(cell(&base, 1, 1), &[0.; 4]);
        let mut pack = e.clone();
        pack.game.state = State::PackOpen;
        pack.game.hand = pack.game.deck.cards.drain(..8).collect();
        let mut card = pack.game.shop.as_mut().unwrap().jokers.remove(0);
        card.center_key = "c_death".into();
        pack.game.pack = Some(PackState {
            key: "p_arcana_normal_1".into(),
            kind: "Arcana",
            choices_left: 1,
            cards: vec![PackItem { card, seal: None }],
            hand_dealt: true,
            interrupt: State::Shop,
        });
        for seed in 0..64 {
            assert_eq!(rows(&whatif::world(&e, seed)), base);
            assert_eq!(rows(&whatif::world(&pack, seed)), base);
        }
        e.step(&Action::MoveJoker(0, 1)).unwrap();
        assert_eq!(cell(&rows(&e), 1, 0)[1], -upgrade[1]);
        e.config.move_budget = 1;
        assert!(moves::packed(&e, &[0; N_SUB]).iter().all(|&x| x == 0.));
    }
}

#[test]
fn disabled_water_restores_banner_discards_after_burglar_in_both_orders() {
    let mut e = shop(1, &["j_chicot", "j_burglar", "j_banner"]);
    e.game.boss = "bl_water".into();
    e.game.round_resets_discards = 3;
    e.game.hand_size = 1;
    for c in &mut e.game.deck.cards {
        c.id = 13;
    }
    // Seven hands, each with 15 base chips plus 90 from restored discards.
    let r = rows(&e);
    assert_eq!(panel(&e)[1], (736f64 / 601.).log2() as f32);
    assert_eq!(cell(&r, 0, 1), &[1., 0., 0., 0.]);
}

#[test]
fn temporary_burglar_swap_is_not_the_scoring_order() {
    let mut e = shop(1, &["j_blueprint", "j_burglar", "j_joker"]);
    e.config.auto_order = true;
    e.game.hand_size = 1;
    e.game.boss = "bl_needle".into();
    for c in &mut e.game.deck.cards {
        c.id = 13;
    }
    for swap in [false, true, false] {
        e.config.copier_phase_swap = swap;
        let r = rows(&e);
        let mut control = e.clone();
        control.game.move_joker(0, 1);
        assert_eq!(panel(&e)[2], 7.);
        assert_eq!(panel(&control)[2], if swap { 7. } else { 4. });
        assert_eq!(cell(&r, 0, 1)[1], (136f64 / 76.).log2() as f32);
        assert_eq!(r, rows(&e.clone()));
    }
}

#[test]
fn same_copier_even_when_dragging_partner_away() {
    let mut e = shop(
        8,
        &[
            "j_blueprint",
            "j_vagabond",
            "j_joker",
            "j_blueprint",
            "j_ramen",
        ],
    );
    let base = rows(&e);
    assert_eq!(cell(&base, 1, 4)[2..], [53., -1.]);
    assert_eq!(cell(&base, 2, 4)[2..], [52., 0.]);
    e.game.jokers[0].pinned = true;
    let pinned = rows(&e);
    assert_eq!(cell(&pinned, 0, 1), &[0.; 4]);
    assert_eq!(cell(&pinned, 1, 0), &[1., 0., 52., 0.]);
    assert_eq!(cell(&pinned, 2, 0), cell(&pinned, 2, 1));
    e.game.hand_size = 0;
    assert_eq!(cell(&rows(&e), 1, 4), &[0., 0., 53., -1.]);
}

#[test]
fn capped_distinct_orders_keep_duplicate_evidence_and_target_facts() {
    let e = shop(
        1,
        &[
            "j_blueprint",
            "j_joker",
            "j_ramen",
            "j_vagabond",
            "j_green_joker",
            "j_brainstorm",
        ],
    );
    let r = rows(&e);
    let mut measured = 0;
    for i in 0..6 {
        for j in 0..6 {
            if i == j || i == j + 1 {
                continue;
            }
            measured += cell(&r, i, j)[0] as usize;
        }
    }
    assert_eq!(measured, 16);
    assert_eq!(cell(&r, 5, 0)[..2], [0., 0.]);
    assert!(cell(&r, 5, 0)[2] > 0.);
    let mut repeated = ["j_joker"; 12];
    repeated[0] = "j_blueprint";
    let r = rows(&shop(8, &repeated));
    assert_eq!(cell(&r, 11, 0)[0], 1.);
    assert_eq!(cell(&r, 11, 1)[..2], [1., 0.]);
}
