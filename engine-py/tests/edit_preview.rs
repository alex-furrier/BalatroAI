#![cfg(feature = "shop-preview")]
use balatro_engine::card::{Card, Edition, Enhancement, Seal, Suit};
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

fn death_pack(mut e: EnvCore) -> EnvCore {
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
    e
}

#[test]
fn pack_edits_are_legal_and_diagnostic_only() {
    let mut e = death_pack(hand("c_strength"));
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
    assert_eq!(edit(&packed, 4, 0)[10], 3.);
    assert_eq!(edit(&packed, 4, 1)[10], 1.);
    assert_eq!(&edit(&packed, 4, 0)[1..5], &[1. / 14., 1., -1., -1.25]);
    assert_eq!(&edit(&packed, 4, 1)[1..5], &[11. / 14., 1., 1., 1.25]);
    assert!(edit(&packed, 4, 1)[13] > edit(&packed, 4, 0)[13]);
    for (slot, targets) in [(0, vec![0]), (1, vec![]), (4, vec![0, 2]), (4, vec![1, 0])] {
        let r = edit(&packed, slot, targets.first().copied().unwrap_or(0));
        let mut native = e.clone();
        native
            .step(&e.action_from_window(Action::UseConsumable(slot, targets)))
            .unwrap();
        assert_native_delta(r, &e, &native);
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
    let before = e.clone();
    e.step(&Action::UseConsumable(1, vec![])).unwrap();
    assert_native_delta(edit(&packed, 1, 0), &before, &e);
}

#[test]
fn edits_are_public_and_never_sample_a_pool_or_refill() {
    use balatro_engine::game::shop_preview::v3::edit::EditBoard;
    let mut e = hand("c_death");
    let expected = edits::packed_v33(&e);
    for seed in 0..64 {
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
    assert_eq!(
        (r[1], r[5], r[6], r[7], r[10]),
        (-1. / 14., 1., 0., 1., 11.)
    );
    let before = e.clone();
    let click = e.action_from_window(Action::UseConsumable(0, vec![0, 10]));
    e.step(&click).unwrap();
    assert_native_delta(r, &before, &e);
    let mut unordered = before;
    unordered.config.ordered_targets = false;
    assert_eq!(edit(&edits::packed_v33(&unordered), 0, 0), &[0.; 15]);
}

fn native_best(e: &EnvCore) -> (f64, bool) {
    use balatro_engine::preview::{base_subsets, Subset};
    let plays: Vec<_> = base_subsets()
        .iter()
        .map(|s| {
            let Action::Play(real) = e.action_from_window(Action::Play(s.to_vec())) else {
                unreachable!()
            };
            Subset::from_positions(&real).unwrap()
        })
        .collect();
    assert_eq!(plays.len(), 218);
    let mut rows = Vec::new();
    e.game.preview_rows_best_order(&plays, &mut rows, false);
    let best = rows
        .iter()
        .filter(|p| p.valid)
        .max_by(|a, b| a.score.total_cmp(&b.score))
        .unwrap();
    (best.score, best.clears_blind)
}

fn assert_native_delta(row: &[f32], before: &EnvCore, after: &EnvCore) {
    let (a, cleared) = native_best(before);
    let (b, clears) = native_best(after);
    assert_eq!(row[12], 1.);
    assert!(
        (row[13] - ((1. + b).log2() - (1. + a).log2()) as f32).abs() < 1e-5,
        "{row:?}: {a} -> {b}"
    );
    assert_eq!(row[14], f32::from(clears) - f32::from(cleared));
}

fn eight(key: &str) -> EnvCore {
    let mut e = hand(key);
    for rank in [3, 4, 5, 7] {
        let mut c = Card::new(rank, balatro_engine::card::Suit::Clubs);
        c.sort_id = 1000 + rank as u64;
        e.game.hand.push(c);
    }
    e
}

#[test]
fn signed_pack_death_uses_plain_fallback_without_probing() {
    let mut e = death_pack(eight("c_strength"));
    e.game.hand[0].enhancement = Enhancement::None;
    e.game.hand[0].seal = None;
    e.game.hand[2].id = 10;
    for (plain, premium, enh, edition, seal, loss) in [
        (
            (12, Suit::Clubs),
            (2, Suit::Clubs),
            Enhancement::Gold,
            Edition::Polychrome,
            None,
            [-2.5, 0.],
        ),
        (
            (11, Suit::Spades),
            (7, Suit::Hearts),
            Enhancement::None,
            Edition::Foil,
            Some(Seal::Red),
            [-0.75, -1.25],
        ),
    ] {
        e.game.hand[0].id = plain.0;
        e.game.hand[0].suit = plain.1;
        e.game.hand[7].id = premium.0;
        e.game.hand[7].suit = premium.1;
        e.game.hand[7].enhancement = enh;
        e.game.hand[7].edition = Some(edition);
        e.game.hand[7].seal = seal;
        let packed = edits::packed_v33(&e);
        for dest in 0..8 {
            let row = edit(&packed, 16, dest);
            let source = if dest == 7 { 0 } else { 7 };
            e.validate(&Action::PickPackCard(0, vec![dest, source]))
                .unwrap();
            assert_eq!(row[10], (source + 1) as f32);
            assert_eq!(row[3..5], if dest == 7 { loss } else { loss.map(|x| -x) });
            assert_eq!(row[12..], [0.; 3]);
        }
    }
}

#[test]
fn mixed_death_tiers_choose_legal_donors_and_probe_the_new_extremes() {
    let mut e = eight("c_death");
    let h = &mut e.game.hand;
    h[0].enhancement = Enhancement::Bonus;
    h[0].edition = Some(Edition::Foil);
    h[0].seal = None;
    h[1].edition = Some(Edition::Polychrome);
    h[1].seal = Some(Seal::Red);
    h[2].edition = Some(Edition::Holo);
    h[2].seal = Some(Seal::Blue);
    let packed = edits::packed_v33(&e);
    // The old extras count picked the Ace (2); the Red Polychrome Two now wins.
    assert_eq!(edit(&packed, 0, 0)[3..5], [-0.25, 1.25]);
    assert_eq!(edit(&packed, 0, 1)[3..5], [-0.5, -0.25]);
    assert_eq!(edit(&packed, 0, 1)[12], 1.);
    assert_eq!(packed.chunks_exact(15).filter(|r| r[12] == 1.).count(), 4);
    for dest in 0..8 {
        let r = edit(&packed, 0, dest);
        let source = if dest == 1 { 2 } else { 1 };
        assert_eq!(r[10], (source + 1) as f32);
        let mut actual = e.clone();
        actual
            .step(&e.action_from_window(Action::UseConsumable(0, vec![dest, source])))
            .unwrap();
        let copied = actual
            .game
            .hand
            .iter()
            .find(|c| c.sort_id == e.game.hand[dest].sort_id)
            .unwrap();
        assert_eq!(facts(copied), facts(&e.game.hand[source]));
        if r[12] != 0. {
            assert_native_delta(r, &e, &actual);
        }
    }
}

#[test]
fn signed_removal_tracks_identity_and_keeps_stone_rank_private() {
    let mut e = hand("c_hanged_man");
    e.game.hand[1].enhancement = Enhancement::Stone;
    e.game.hand[1].edition = Some(Edition::Foil);
    e.game.hand[1].seal = Some(Seal::Purple);
    let packed = edits::packed_v33(&e);
    let removed = edit(&packed, 0, 1);
    assert_eq!(removed[1..5], [0., 0., -1.25, -1.]);
    assert_eq!(removed[11], -1.);
    e.game.hand[1].id = 14;
    e.game.hand[1].suit = Suit::Spades;
    assert_eq!(edits::packed_v33(&e), packed);
    e.set_consumables(&["c_chariot".into()]).unwrap();
    let chariot = edits::packed_v33(&e);
    assert_eq!(edit(&chariot, 0, 1), &[0.; 15]);
    assert_eq!(edit(&chariot, 0, 2)[3..5], [1., 0.]);
}

#[test]
fn shifted_death_donor_rescues_and_breaks_a_clear() {
    let mut e = eight("c_death");
    e.game.hand.swap(0, 6);
    e.game.hand.swap(1, 4);
    for (dest, source, delta) in [(4, 6, 1.), (6, 2, -1.)] {
        let a = Action::UseConsumable(0, vec![dest, source]);
        let mut after = e.clone();
        after.step(&a).unwrap();
        let threshold = (native_best(&e).0 + native_best(&after).0) / 2.;
        e.game.blind.as_mut().unwrap().chips = threshold;
        let packed = edits::packed_v33(&e);
        let row = edit(&packed, 0, dest);
        assert_eq!(row[10], (source + 1) as f32);
        let mut actual = e.clone();
        actual.step(&a).unwrap();
        assert_native_delta(row, &e, &actual);
        assert_eq!(row[14], delta);
    }
}

#[test]
fn neutral_edit_and_back_half_destinations() {
    let e = hand("c_hermit");
    assert_eq!(&edit(&edits::packed_v33(&e), 0, 0)[12..], &[1., 0., 0.]);
    let mut e = eight("c_strength");
    let packed = edits::packed_v33(&e);
    assert_eq!((4..8).filter(|&i| edit(&packed, 0, i)[12] == 1.).count(), 2);
    for dest in 0..8 {
        let row = edit(&packed, 0, dest);
        if row[12] != 0. {
            let mut actual = e.clone();
            actual.step(&Action::UseConsumable(0, vec![dest])).unwrap();
            assert_native_delta(row, &e, &actual);
        }
    }
    e.game.hand[7].id += 1;
    let rotated = edits::packed_v33(&e);
    for dest in 0..8 {
        assert_eq!(edit(&packed, 0, dest)[12] + edit(&rotated, 0, dest)[12], 1.);
    }
}

#[test]
fn in_place_fill_clears_stale_rows_and_rejects_a_random_baseline() {
    let mut e = hand("c_chariot");
    let mut out = vec![f32::NAN; edits::WIDTH_V33];
    edits::fill_v33(&e, &mut out);
    assert_eq!(out, edits::packed_v33(&e));
    e.game.hand[1].enhancement = balatro_engine::card::Enhancement::Lucky;
    edits::fill_v33(&e, &mut out);
    // Even replacing the only Lucky card cannot establish a deterministic delta.
    assert_eq!(edit(&out, 0, 1)[0], 1.);
    assert!(out.chunks_exact(15).all(|r| r[12..] == [0.; 3]));
    e.game.hand[1].face_down = true;
    edits::fill_v33(&e, &mut out);
    assert!(out.iter().all(|&v| v == 0.));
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
            assert!((r[13] - (after - before)).abs() < 1e-5);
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
