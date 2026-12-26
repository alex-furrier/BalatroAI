#![cfg(feature = "shop-preview")]
use balatro_engine::card::{Card, Enhancement, Seal, Suit::*};
use balatro_engine::hand_eval::HandType::*;
use balatro_engine::hand_fast::fast_eval;
use balatro_engine::preview::SUBSETS;
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::refill::{self, FIELDS_V34, WIDTH_V34};
use balatro_env::spec::*;

fn fixture() -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("REFILL34");
    e.step(&Action::SelectBlind).unwrap();
    e.game.hand_size = 5;
    e.game.hand = vec![
        Card::new(2, Hearts),
        Card::new(3, Hearts),
        Card::new(4, Hearts),
        Card::new(5, Hearts),
        Card::new(11, Clubs),
    ];
    e.game.deck.cards = vec![Card::new(6, Hearts), Card::new(9, Clubs)];
    e.game.blind.as_mut().unwrap().chips = 100.;
    e
}
fn rows(e: &EnvCore) -> Vec<f32> {
    let o = e.obs();
    let mut out = vec![f32::NAN; WIDTH_V34];
    refill::fill_v34_masked(
        e,
        &o.roles,
        &e.obs_masks(),
        16. * o.g_pv[PV_BEST_L_SCORE],
        &mut out,
    );
    assert!(out.iter().all(|v| v.is_finite()));
    out
}
fn row(rows: &[f32], mask: u32) -> &[f32] {
    let i = SUBSETS.iter().position(|s| s.mask() == mask).unwrap();
    &rows[i * FIELDS_V34..][..FIELDS_V34]
}
fn structured(e: &EnvCore, cards: &[Card]) -> bool {
    let hand = fast_eval(cards, e.game.eval_ctx());
    [Flush, Straight, FullHouse, ThreeOfAKind, TwoPair]
        .into_iter()
        .any(|t| hand.contains(t))
}
#[test]
fn equal_marginals_do_not_imply_equal_joint_draws() {
    let mut e = fixture();
    for expected in [1, 2] {
        let count = e
            .game
            .deck
            .cards
            .iter()
            .filter(|&&c| {
                let mut played = e.game.hand.clone();
                played[4] = c;
                structured(&e, &played)
            })
            .count();
        assert_eq!(count, expected);
        assert_eq!(row(&rows(&e), 16)[16], 0.5);
        e.game.deck.cards = vec![Card::new(6, Clubs), Card::new(9, Hearts)];
    }
}
#[test]
fn exhaustive_rank_targets_and_larger_sampled_flush_control() {
    let mut e = fixture();
    e.game.hand[1] = Card::new(2, Clubs);
    e.game.hand[2] = Card::new(10, Spades);
    e.game.deck.cards = [10, 10, 2, 13, 14].map(|r| Card::new(r, Diamonds)).to_vec();
    let mut hits = 0;
    for (i, &a) in e.game.deck.cards.iter().enumerate() {
        for &b in &e.game.deck.cards[..i] {
            let mut played = e.game.hand.clone();
            played[3] = a;
            played[4] = b;
            hits += usize::from(structured(&e, &played));
        }
    }
    assert_eq!(hits, 9);
    assert_eq!(row(&rows(&e), 24)[16], 0.7); // either ten; trips on a two overlap
    let mut e = fixture();
    e.game.hand[2].id = 10;
    e.game.deck.cards = (0..80)
        .map(|i| Card::new(12, if i < 40 { Hearts } else { Clubs }))
        .collect();
    let p = row(&rows(&e), 24)[16];
    assert_eq!(p, 39. / 158.);
    let mut state = 7u32;
    let mut pick = |n: u64| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state as u64 * n) >> 32) as usize
    };
    let mut played = e.game.hand.clone();
    let mut count = 0;
    for _ in 0..4096 {
        let a = pick(80);
        let b = pick(79);
        played[3] = e.game.deck.cards[a];
        played[4] = e.game.deck.cards[b + usize::from(b >= a)];
        count += usize::from(structured(&e, &played));
    }
    assert!((count as f32 / 4096. - p).abs() < 0.025);
}
#[test]
fn underfull_hand_uses_six_real_draws_and_not_the_selection_size() {
    let mut e = fixture();
    e.game.hand_size = 10;
    let mut stone = Card::new(8, Clubs);
    stone.enhancement = Enhancement::Stone;
    e.game.deck.cards = vec![stone; 7];
    e.game.deck.cards[6] = Card::new(6, Clubs);
    let output = rows(&e);
    assert_eq!(row(&output, 16)[0], 6.);
    assert_eq!(row(&output, 16)[16], 6. / 7.);
}

#[test]
fn serpent_refill_matches_discard_even_without_hand_space() {
    for (limit, stock, disabled, expected) in [
        (5, 3, false, 3),
        (4, 3, false, 3),
        (4, 2, false, 2),
        (5, 4, false, 3),
        (5, 3, true, 1),
        (4, 3, true, 0),
    ] {
        let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
        e.reset("SERPENT3");
        e.set_jokers(&["j_blackboard".into()]).unwrap();
        e.build_boss_round("bl_serpent", 8).unwrap();
        let blind = e.game.blind.as_mut().unwrap();
        blind.boss.as_mut().unwrap().disabled = disabled;
        blind.chips = 100.;
        e.game.hand_size = limit;
        e.game.hand = vec![
            Card::new(2, Spades),
            Card::new(3, Clubs),
            Card::new(4, Spades),
            Card::new(5, Clubs),
            Card::new(11, Clubs),
        ];
        e.game.deck.cards = vec![
            Card::new(6, Diamonds),
            Card::new(9, Clubs),
            Card::new(12, Spades),
            Card::new(8, Clubs),
        ];
        e.game.deck.cards.truncate(stock);
        for c in &mut e.game.deck.cards {
            c.enhancement = Enhancement::Steel;
        }
        let preview = rows(&e);
        let r = row(&preview, 16);
        let old = refill::packed_v33(&e, &e.obs().roles);
        let i = SUBSETS.iter().position(|s| s.mask() == 16).unwrap();
        assert_eq!(old[i * refill::FIELDS_V33], (limit - 4) as f32);
        if !disabled {
            let mut play = e.clone();
            play.game.discards_left = 0;
            assert_eq!(row(&rows(&play), 16)[13..], r[13..]);
            play.step(&Action::Play(vec![4])).unwrap();
            assert_eq!(play.game.hand.len(), 4 + expected);
        }
        e.step(&Action::Discard(vec![4])).unwrap();
        let drawn = e
            .game
            .hand
            .iter()
            .filter(|c| c.enhancement == Enhancement::Steel)
            .count();
        assert_eq!(drawn, expected);
        assert_eq!([r[0], r[1], r[17]], [drawn as f32; 3]);
        assert_eq!(r[12], (stock - drawn) as f32 / stock as f32);
        assert_eq!(r[16], drawn as f32 / stock as f32);
        if drawn == stock {
            assert_eq!(r[15], 1.);
            assert!(r[13] > 0.);
        }
    }
}

#[test]
fn native_rules_shortcut_low_ace_smeared_wild_and_stone() {
    let mut e = fixture();
    e.game.hand[0] = Card::new(14, Spades);
    e.game.hand[1] = Card::new(2, Diamonds);
    e.game.hand[2] = Card::new(4, Hearts);
    e.game.hand[3] = Card::new(6, Clubs);
    e.game.deck.cards = vec![Card::new(12, Clubs)];
    for (jokers, want) in [
        (vec!["j_four_fingers"], 0.),
        (vec!["j_shortcut"], 0.),
        (vec!["j_four_fingers", "j_shortcut"], 1.),
    ] {
        e.set_jokers(&jokers.into_iter().map(String::from).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(row(&rows(&e), 16)[16], want);
    }
    e.set_jokers(&["j_smeared".into()]).unwrap();
    e.game.hand[0] = Card::new(14, Hearts);
    e.game.hand[3] = Card::new(8, Diamonds);
    let c = &mut e.game.deck.cards[0];
    c.enhancement = Enhancement::Wild;
    assert_eq!(row(&rows(&e), 16)[16], 1.);
    e.game.deck.cards[0].debuff = true;
    assert_eq!(row(&rows(&e), 16)[16], 0.);
    e.game.deck.cards[0].enhancement = Enhancement::Stone;
    e.game.deck.cards[0].debuff = false;
    assert_eq!(row(&rows(&e), 16)[16], 0.);
}
#[test]
fn live_scores_held_delta_and_legacy_columns() {
    let mut e = fixture();
    e.game.hand[0] = Card::new(2, Spades);
    e.game.deck.cards = vec![Card::new(6, Clubs), Card::new(13, Clubs)];
    e.game.hands_left = 1;
    e.game.hand[4].seal = Some(Seal::Blue);
    let before = rows(&e);
    assert_eq!(row(&before, 16)[15], 0.5);
    assert_eq!(row(&before, 16)[17], -1.);
    assert!(row(&before, 16)[13] > row(&before, 1)[13]);
    e.set_jokers(&["j_baron".into(), "j_banner".into()])
        .unwrap();
    let after = rows(&e);
    assert_eq!(row(&after, 16)[17], -0.5);
    assert_ne!(row(&before, 16)[13], row(&after, 16)[13]);
    let old = refill::packed_v33(&e, &e.obs().roles);
    for (a, b) in after.chunks_exact(18).zip(old.chunks_exact(15)) {
        assert_eq!(&a[..13], &b[..13]);
        assert_eq!(a[14], b[14]);
    }
    e.game.discards_left = 0;
    assert!(rows(&e).chunks_exact(18).all(|r| r[13..] == [0.; 5]));
}
#[test]
fn eight_probes_restore_scratch_and_respect_the_cap() {
    let mut e = fixture();
    e.set_jokers(&["j_trousers".into(), "j_card_sharp".into()])
        .unwrap();
    let mut cards = e.game.hand.clone();
    cards[1].id = 2;
    cards[3].id = 4;
    let anchor = (cards.as_slice(), 4);
    let probes = e.game.preview_anchors(&[anchor; 8]);
    assert_eq!(probes.len(), 8);
    assert_eq!(probes[0].hand, TwoPair);
    assert!(probes.iter().all(|p| p == &probes[0]));
}

#[test]
#[should_panic(expected = "anchors.len() <= 8")]
fn ninth_probe_is_rejected() {
    let e = fixture();
    e.game.preview_anchors(&[(e.game.hand.as_slice(), 1); 9]);
}

#[cfg(feature = "public-firewall")]
#[test]
fn blind_discards_are_pooled_and_private_stock_metadata_cannot_break_ties() {
    let mut e = fixture();
    e.game.deck.cards.push(Card::new(6, Hearts));
    e.blind_discards.push(Card::new(14, Diamonds));
    let baseline = rows(&e);
    e.game.deck.cards[0].sort_id = 999;
    e.game.deck.cards[0].debuff = true; // not published for plain stock
    e.game.deck.cards.reverse();
    std::mem::swap(&mut e.blind_discards[0], &mut e.game.deck.cards[1]);
    assert_eq!(rows(&e), baseline);
}

#[test]
fn order_twins_concealment_truncation_and_acorn() {
    let mut e = fixture();
    let baseline = rows(&e);
    for seed in 0..64 {
        assert_eq!(baseline, rows(&balatro_env::whatif::world(&e, seed)));
    }
    let masked = |e: &EnvCore| {
        assert!(rows(e)
            .chunks_exact(18)
            .all(|r| r[13] == 0. && r[15..] == [0.; 3]))
    };
    e.game.hand[1].face_down = true;
    masked(&e);
    e.game.hand[1].face_down = false;
    e.game.deck.cards.clear();
    masked(&e);
    let mut c = Card::new(6, Spades);
    c.enhancement = Enhancement::Steel;
    e.game.deck.cards = vec![c; MAX_DECK_MODS + MAX_DECK_MODS_X + 1];
    masked(&e);
    e.reset("ACORN34");
    e.set_jokers(&[
        "j_four_fingers".into(),
        "j_banner".into(),
        "j_blueprint".into(),
    ])
    .unwrap();
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    e.game.hand = fixture().game.hand;
    e.game.hand_size = 5;
    e.game.deck.cards = fixture().game.deck.cards;
    let a = rows(&e);
    assert_eq!(row(&a, 16)[16], 0.5);
    assert!(a
        .chunks_exact(18)
        .all(|r| r[9..16] == [0.; 7] && r[17] == 0.));
    e.game.jokers.reverse();
    assert_eq!(a, rows(&e));
}
