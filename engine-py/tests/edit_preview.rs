#![cfg(feature = "shop-preview")]
use balatro_engine::card::{Card, Seal};
use balatro_engine::game::{PackItem, PackState, State};
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::spec::{A_PICK_PACK_CARD, A_USE_CONSUMABLE};
use balatro_env::{edits, preview_v3};

fn hand(key: &str) -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("PUBLIC");
    e.step(&Action::SelectBlind).unwrap();
    e.build_hand_rung(
        &["j_baron".into(), "j_mime".into()],
        &[
            (13, "steel".into(), "s".into()),
            (2, "none".into(), "c".into()),
            (14, "none".into(), "d".into()),
            (6, "none".into(), "h".into()),
        ],
        &[key.into()],
        &[],
        None,
        None,
        0,
    )
    .unwrap();
    e.game.hand[0].seal = Some(Seal::Red);
    e
}

fn facts(c: &Card) -> [f32; 6] {
    [
        c.id as f32,
        1. + c.suit as u8 as f32,
        1. + c.enhancement as u8 as f32,
        c.edition.map_or(0., |x| 1. + x as u8 as f32),
        c.seal.map_or(0., |x| 1. + x as u8 as f32),
        c.perma_bonus as f32,
    ]
}

#[test]
fn visible_edit_paths_match_real_ordered_steps() {
    for (key, count) in [
        ("c_death", 12),
        ("c_hanged_man", 10),
        ("c_strength", 10),
        ("c_chariot", 4),
        ("c_deja_vu", 4),
    ] {
        let e = hand(key);
        let rows = edits::rows(&e);
        assert_eq!(rows.len(), count, "{key}");
        for r in rows {
            assert_eq!(r[0], A_USE_CONSUMABLE as f32);
            let t: Vec<_> = r[2..4]
                .iter()
                .filter(|&&i| i >= 0.)
                .map(|&x| x as usize)
                .collect();
            let mut actual = e.clone();
            let a = e.action_from_window(Action::UseConsumable(0, t.clone()));
            actual.step(&a).unwrap();
            for (j, i) in t.iter().enumerate() {
                let c = &e.game.hand[e.hand_perm().map(*i)];
                let post = actual.game.hand.iter().find(|x| x.sort_id == c.sort_id);
                let o = 5 + j * 12;
                assert_eq!(r[o..o + 6], facts(c));
                assert_eq!(r[o + 6..o + 12], post.map_or([0.; 6], facts), "{key} {r:?}");
            }
        }
        let p = edits::packed(&e);
        for slot in p[..24].chunks_exact(6) {
            if matches!(key, "c_strength" | "c_hanged_man") {
                assert_eq!(slot[2..4], slot[4..6]);
            }
        }
    }
}

#[test]
fn death_has_opposite_polarity_and_no_hidden_input() {
    let mut e = hand("c_death");
    let expected = edits::rows(&e);
    let delta = |a, b| expected.iter().find(|r| r[5] == a && r[17] == b).unwrap()[4];
    println!("Death: {} {}", delta(2., 13.), delta(13., 2.));
    assert!(delta(2., 13.) > 2. && delta(13., 2.) < -2.);
    for n in 0..64 {
        e.game.deck.cards.rotate_left(1);
        e.game.rng = balatro_engine::rng::BalatroRng::new(&format!("EDIT{n}"));
        assert_eq!(edits::rows(&e), expected);
    }
    e.game.hand[1].face_down = true;
    assert!(edits::rows(&e).is_empty());
    assert!(edits::packed(&e).iter().all(|&x| x == 0.));
}

#[test]
fn two_card_death_preserves_roles_and_identical_copy_is_zero() {
    let mut e = hand("c_death");
    e.game.hand.truncate(2);
    let rows = edits::rows(&e);
    assert_eq!(rows.len(), 2);
    println!("two-card Death {rows:?}");
    for r in rows {
        let d = r[4];
        assert!(if r[5] == 2. { d > 2. } else { d < -2. }, "{r:?}");
        let packed = edits::packed(&e);
        assert_eq!(packed[r[2] as usize * 6 + 3], d);
        assert_eq!(packed[r[3] as usize * 6 + 5], d);
    }
    let id = e.game.hand[1].sort_id;
    e.game.hand[1] = e.game.hand[0];
    e.game.hand[1].sort_id = id;
    assert_eq!(edits::rows(&e)[0][4], 0.);
}

#[test]
fn pack_offers_use_the_visible_hand_and_the_pick_axis() {
    let mut e = hand("c_strength");
    let visible = e.game.hand.clone();
    e.build_shop_rung(&[], &[], &["j_duo".into()], 3, 50., "bl_wall", 1)
        .unwrap();
    let mut card = e.game.shop.as_ref().unwrap().jokers[0].clone();
    card.center_key = "c_death".into();
    e.game.hand = visible;
    e.game.state = State::PackOpen;
    e.game.pack = Some(PackState {
        key: "p_arcana_normal_1".into(),
        kind: "Arcana",
        choices_left: 1,
        cards: vec![PackItem { card, seal: None }],
        hand_dealt: true,
        interrupt: State::Shop,
    });
    let rows = edits::rows(&e);
    let picks: Vec<_> = rows
        .iter()
        .filter(|r| r[0] == A_PICK_PACK_CARD as f32)
        .collect();
    assert_eq!(picks.len(), 12);
    let best = picks.iter().map(|r| r[4]).fold(f32::NEG_INFINITY, f32::max);
    let market = preview_v3::market(&e);
    assert_eq!(market[0][0], A_PICK_PACK_CARD as f32);
    assert_eq!(market[0][3], best);
    assert!(edits::packed(&e)[16 * 32 * 6..].iter().any(|&x| x != 0.));
}
