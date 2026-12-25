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
        assert_eq!(edits::packed(&e), vec![0.; 4032]);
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
        e.validate(&Action::UseConsumable(
            0,
            vec![r[2] as usize, r[3] as usize],
        ))
        .unwrap();
    }
    let id = e.game.hand[1].sort_id;
    e.game.hand[1] = e.game.hand[0];
    e.game.hand[1].sort_id = id;
    assert_eq!(edits::rows(&e)[0][4], 0.);
}

#[test]
fn pack_edits_are_legal_and_diagnostic_only() {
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
    for key in [
        "c_death",
        "c_strength",
        "c_chariot",
        "c_deja_vu",
        "c_hanged_man",
    ] {
        e.game.pack.as_mut().unwrap().cards[0].card.center_key = key.into();
        let targets = if key == "c_death" {
            vec![1, 0]
        } else {
            vec![0]
        };
        e.validate(&Action::PickPackCard(0, targets)).unwrap();
        let packed = edits::packed_v33(&e);
        let pick = edit(&packed, 16, 0);
        assert_eq!(pick[0], 1., "{key}");
        assert_eq!(&pick[12..], &[0.; 3]);
        assert!(preview_v3::market(&e).is_empty(), "{key}");
        assert!(preview_v3::packed_v32(&e)[..preview_v3::MARKET_SIZE]
            .iter()
            .all(|&v| v == 0.));
        assert_eq!(edits::packed(&e), vec![0.; 4032]);
    }
}

fn edit(packed: &[f32], slot: usize, window: usize) -> &[f32] {
    assert_eq!(packed.len(), 21 * 32 * 15);
    let i = (slot * 32 + window) * 15;
    &packed[i..i + 15]
}

#[test]
fn exact_edits_share_four_probes_and_keep_ordered_death_roles() {
    use balatro_engine::game::round_cleared;
    let mut e = hand("c_strength");
    e.set_consumables(
        &["c_strength", "c_hermit", "c_pluto", "c_chariot", "c_death"].map(String::from),
    )
    .unwrap();
    e.game.chips = 75.;
    e.game.blind.as_mut().unwrap().chips = 300.;
    let packed = edits::packed_v33(&e);
    assert_eq!(packed.chunks_exact(15).filter(|r| r[12] != 0.).count(), 4);
    assert_eq!(edit(&packed, 1, 0)[8], e.game.dollars as f32);
    assert_eq!(edit(&packed, 2, 0)[9], 12.);
    assert_eq!(edit(&packed, 3, 3)[0], 1.);
    assert_eq!(edit(&packed, 4, 0)[10], 2.);
    assert_eq!(edit(&packed, 4, 1)[10], 1.);
    assert_eq!(edit(&packed, 4, 0)[1], -11.);
    assert_eq!(edit(&packed, 4, 1)[1], 11.);
    assert!(edit(&packed, 4, 1)[13] > edit(&packed, 4, 0)[13]);
    for (slot, targets) in [(0, vec![0]), (1, vec![]), (4, vec![0, 1]), (4, vec![1, 0])] {
        let r = edit(&packed, slot, targets.first().copied().unwrap_or(0));
        let mut native = e.clone();
        native
            .step(&e.action_from_window(Action::UseConsumable(slot, targets)))
            .unwrap();
        let score = best(&native);
        assert_eq!(r[12], 1.);
        assert!((r[13] - score).abs() < 1e-5, "{slot} {r:?} vs {score}");
        assert_eq!(
            r[14],
            f32::from(round_cleared(
                e.game.chips + f64::from(score).exp2() - 1.,
                300.
            ))
        );
    }
    e.config.ordered_targets = false;
    let unordered = edits::packed_v33(&e);
    assert_eq!(edit(&unordered, 4, 1)[10], 3.);
    assert_eq!(edit(&unordered, 4, 3), &[0.; 15]);
}

#[test]
fn rejected_random_scores_still_spend_one_of_four_probes() {
    let mut e = hand("c_magician");
    e.set_consumables(
        &[
            "c_magician",
            "c_pluto",
            "c_hermit",
            "c_temperance",
            "c_strength",
        ]
        .map(String::from),
    )
    .unwrap();
    let packed = edits::packed_v33(&e);
    assert_eq!(edit(&packed, 0, 0)[0], 1.);
    assert_eq!(&edit(&packed, 0, 0)[12..], &[0.; 3]);
    assert_eq!(packed.chunks_exact(15).filter(|r| r[12] != 0.).count(), 3);
    assert_eq!(&edit(&packed, 4, 0)[12..], &[0.; 3]);
    e.step(&Action::UseConsumable(1, vec![])).unwrap();
    assert!((edit(&packed, 1, 0)[13] - best(&e)).abs() < 1e-5);
}

#[test]
fn edits_are_public_and_never_sample_a_pool_or_refill() {
    use balatro_engine::game::shop_preview::v3::edit::EditBoard;
    let mut e = hand("c_death");
    let expected = edits::packed_v33(&e);
    for seed in 0..8 {
        assert_eq!(
            edits::packed_v33(&balatro_env::whatif::world(&e, seed)),
            expected
        );
    }
    let board = EditBoard::new(&e.game).unwrap();
    let after = board.after(Some(0), "c_death", &[1, 0]).unwrap();
    assert!(after.rng.is_preview());
    assert_eq!(after.rng.preview_draws(), 0);
    assert!(board.after(None, "c_aura", &[0]).is_none());
    assert!(board.after(None, "c_emperor", &[]).is_none());
    e.game.hand[0].face_down = true;
    assert!(edits::packed_v33(&e).iter().all(|&v| v == 0.));
    let mut e = hand("c_hanged_man");
    e.game.hand.truncate(1);
    assert!(edits::packed_v33(&e).iter().all(|&v| v == 0.));
    e.reset("PUBLIC");
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    e.set_consumables(&["c_pluto".into()]).unwrap();
    assert!(edits::packed_v33(&e).iter().all(|&v| v == 0.));
}

#[test]
fn window_clicks_keep_their_real_cards_and_public_group_deltas() {
    let mut e = hand("c_death");
    for rank in [3, 4, 5, 7, 8, 9, 10] {
        let mut c = Card::new(rank, balatro_engine::card::Suit::Clubs);
        c.sort_id = 1000 + rank as u64;
        e.game.hand.push(c);
    }
    e.game.hand.swap(2, 10);
    e.step(&Action::Reach(10, 0)).unwrap();
    let packed = edits::packed_v33(&e);
    let r = edit(&packed, 0, 0);
    assert_eq!((r[1], r[5], r[6], r[7], r[10]), (-12., 1., 1., 1., 2.));
    let click = e.action_from_window(Action::UseConsumable(0, vec![0, 1]));
    e.step(&click).unwrap();
    let mut native = Vec::new();
    e.game
        .preview_rows_best_order(balatro_engine::preview::base_subsets(), &mut native, false);
    let score = native
        .iter()
        .filter(|p| p.valid)
        .map(|p| p.score)
        .reduce(f64::max)
        .unwrap();
    assert_eq!(r[13], (1. + score).log2() as f32);
}

fn best(e: &EnvCore) -> f32 {
    use balatro_env::spec::{F_SUB_PLAY, SP_L_SCORE};
    e.obs()
        .sub_play
        .chunks_exact(F_SUB_PLAY)
        .map(|r| 16. * r[SP_L_SCORE])
        .fold(0., f32::max)
}

#[test]
fn singleton_edit_scores_do_not_predict_the_best_play() {
    let quads = [13, 13, 13, 12, 8, 6, 4, 2];
    let straight = [13, 12, 9, 6, 5, 4, 3, 2];
    let mut exposed = false;
    for (key, ranks, suits, level, targets, expected) in [
        (
            "c_strength",
            quads,
            "01320321",
            ("Four of a Kind", 10),
            vec![3],
            6.1191,
        ),
        (
            "c_strength",
            quads,
            "01320321",
            ("Four of a Kind", 10),
            vec![0],
            -1.5691,
        ),
        (
            "c_hanged_man",
            straight,
            "32101320",
            ("Straight", 8),
            vec![6, 7],
            -8.66645,
        ),
    ] {
        let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
        e.reset("TEST0012");
        e.build_boss_round("bl_wall", 8).unwrap();
        let cards: Vec<_> = ranks
            .into_iter()
            .zip(suits.bytes())
            .map(|(rank, s)| {
                (
                    rank,
                    "none".into(),
                    ["s", "h", "c", "d"][(s - b'0') as usize].into(),
                )
            })
            .collect();
        e.build_hand_rung(
            &[],
            &cards,
            &[key.into()],
            &[(level.0.into(), level.1)],
            None,
            Some(2000.),
            0,
        )
        .unwrap();
        let before = best(&e);
        let proxy = edits::rows(&e)
            .into_iter()
            .find(|r| {
                r[2] == targets[0] as f32 && r[3] == targets.get(1).map_or(-1., |&i| i as f32)
            })
            .unwrap()[4];
        exposed |= edits::packed(&e).iter().any(|&v| v != 0.);
        let packed = edits::packed_v33(&e);
        e.step(&Action::UseConsumable(0, targets.clone())).unwrap();
        let after = best(&e);
        if targets.len() == 1 {
            let r = edit(&packed, 0, targets[0]);
            assert_eq!(r[12], 1.);
            assert!((r[13] - after).abs() < 1e-5);
        }
        println!(
            "{key} {targets:?}: diagnostic {proxy}, best delta {}",
            after - before
        );
        assert!((after - before - expected).abs() < 0.001);
        assert!(if expected > 0. {
            proxy == 0.
        } else {
            proxy > 0.
        });
        if key == "c_hanged_man" {
            assert!(before >= 2001f32.log2() && after < 2001f32.log2());
        }
    }
    assert!(!exposed, "singleton claims reached the packed actor");
}
