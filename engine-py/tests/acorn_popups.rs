#![cfg(feature = "shop-preview")]
use balatro_engine::{game::Game, preview::PreviewMode};
use balatro_env::core::{EnvConfig, EnvCore};

fn acorn(keys: &[&str]) -> Game {
    let mut e = EnvCore::new(EnvConfig::default());
    e.reset("PUBFACTS");
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    let mut g = e.game;
    g.blind.as_mut().unwrap().chips = 1e100;
    for key in keys {
        g.debug_add_joker(key, None);
    }
    g
}

fn obs(g: &Game) -> [[f32; 8]; 24] {
    let mut out = [[f32::NAN; 8]; 24];
    g.fill_acorn_obs(out.as_flattened_mut());
    assert!(out.as_flattened().iter().all(|x| x.is_finite()));
    out
}

const ZERO: [[f32; 8]; 24] = [[0.; 8]; 24];
const SILENT: [f32; 8] = [0., 0.25, 0., 0., 0., 0., 0., 0.];

#[test]
fn retail_acorn_status_targets_and_event_boundaries() {
    // 1.0.1o-FULL, post-shuffle forced order. Baron X1.5 targets the held King.
    let mut g = acorn(&[
        "j_blueprint",
        "j_joker",
        "j_brainstorm",
        "j_ice_cream",
        "j_cavendish",
        "j_hanging_chad",
        "j_vagabond",
        "j_green_joker",
        "j_burnt",
        "j_trading",
        "j_baron",
        "j_blueprint",
    ]);
    g.hand[1].id = 13;
    g.dollars = 4.;
    g.preview_play(&[0], PreviewMode::Exact);
    assert_eq!(obs(&g), ZERO);
    g.play(vec![0]);
    let rows = obs(&g);
    for row in &rows[..3] {
        assert_eq!(*row, [1., 0., 1., 0., 4_f32.ln_1p() / 8., 0., 0., 0.]);
    }
    assert_eq!(rows[3][3], 95_f32.ln_1p() / 10.);
    assert_eq!(rows[4][5], 3_f32.log2() / 4.);
    assert_eq!(rows[5][7], 0.5);
    assert_eq!(rows[6][7], 1.);
    assert_eq!(rows[7][4], 2_f32.ln_1p() / 8.);
    assert_eq!(rows[8..12], [SILENT; 4]);
    assert_eq!(rows[12..], ZERO[12..]);
    g.discard(vec![0]);
    let rows = obs(&g);
    assert_eq!(rows[0], [1., 0., 0., 0., 0., 0., 0., 0.]);
    assert_eq!(rows[7][4], -1_f32.ln_1p() / 8.);
    assert_eq!(rows[8], [1., 0.25, 1., 0., 0., 0., 0., 1.]);
    assert_eq!(rows[9][6], 3_f32.ln_1p() / 5.);
    assert_eq!(rows[10..12], [SILENT; 2]);
}

#[test]
fn discard_counts_only_displayed_x_factors() {
    let mut g = acorn(&[
        "j_ramen",
        "j_yorick",
        "j_hit_the_road",
        "j_blueprint",
        "j_hit_the_road",
    ]);
    g.hand[0].id = 11;
    g.jokers[1].chips = 1.;
    g.discard(vec![0]);
    let rows = obs(&g);
    assert_eq!(rows[0], [1., 0., 1., 0., 0., 0., 0., 0.]);
    assert_eq!(rows[1][5], 0.25);
    assert_eq!(rows[2][5], 1.5_f32.log2() / 4.);
    assert_eq!(rows[2], rows[4]);
    assert_eq!(rows[3], ZERO[0]); // discard growth is not copied
}

#[test]
fn slot_moves_pinned_removal_spawn_and_prefix_replay() {
    let play = || {
        let mut g = acorn(&["j_baron", "j_gros_michel", "j_blueprint"]);
        g.play(vec![0]);
        let rows = obs(&g);
        assert_eq!(rows[2], SILENT);
        assert!(g.move_joker(2, 0));
        assert_eq!(obs(&g)[..3], [rows[2], rows[0], rows[1]]);
        g
    };
    let mut g = play();
    let mut replay = play();
    let mut restored = g.clone();
    for x in [&mut g, &mut replay, &mut restored] {
        x.play(vec![0]);
        let before = obs(x);
        x.jokers[2].pinned = true;
        x.repin();
        assert_eq!(obs(x)[0], before[2]);
        assert!(!x.move_joker(0, 2));
        assert_eq!(obs(x)[0], before[2]);
        assert!(x.sell_joker(1));
        x.debug_add_joker("j_joker", None);
        assert_eq!(obs(x)[..3], [before[2], before[1], ZERO[0]]);
    }
    assert_eq!(obs(&g), obs(&restored));
    assert_eq!(obs(&g), obs(&replay));
    g.disable_boss();
    assert_eq!(obs(&g), ZERO);
    replay.end_round();
    assert_eq!(obs(&replay), ZERO);
}

#[test]
fn shuffled_setting_events_and_equivalent_public_prefixes() {
    let mut e = EnvCore::new(EnvConfig::default());
    e.reset("PUBFACTS");
    for key in [
        "j_cartomancer",
        "j_smeared",
        "j_pareidolia",
        "j_shortcut",
        "j_four_fingers",
        "j_joker",
    ] {
        e.game.debug_add_joker(key, None);
    }
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    assert_eq!(e.game.consumables.len(), 1);
    assert_eq!(obs(&e.game), ZERO);
    let mut expected = ZERO;
    expected[..5].fill(SILENT);
    expected[5] = [1., 0., 1., 0., 4_f32.ln_1p() / 8., 0., 0., 0.];
    for world in 0..64 {
        let mut g = e.game.clone();
        g.determinize(world);
        let i = g
            .jokers
            .iter()
            .position(|j| j.kind.key() == "j_joker")
            .unwrap();
        g.move_joker(i, 5);
        // Unrank 64 distinct orders of the five silent seats.
        let mut rank = world as usize;
        for seat in 0..4 {
            g.move_joker(seat + rank % (5 - seat), seat);
            rank /= 5 - seat;
        }
        assert_eq!(obs(&g), ZERO);
        g.discard(vec![0]);
        assert_eq!(obs(&g), ZERO);
        g.play(vec![0]);
        assert_eq!(obs(&g), expected);
    }
    e.reset("PUBFACTS");
    e.game.debug_add_joker("j_joker", None);
    e.build_boss_round("bl_wall", 8).unwrap();
    e.game.play(vec![0]);
    assert_eq!(obs(&e.game), ZERO);
}

#[test]
fn destruction_and_new_copy_do_not_inherit_a_neighbours_popups() {
    let mut g = acorn(&["j_ice_cream", "j_joker"]);
    g.jokers[0].chips = 5.;
    g.play(vec![0]);
    let rows = obs(&g);
    assert_eq!(g.jokers.len(), 1);
    assert!(rows[0][4] > 0.);
    g.debug_add_consumable("c_ankh");
    assert!(g.use_consumable(0, vec![]));
    assert_eq!(g.jokers.len(), 2);
    assert_eq!(obs(&g), rows);
}
