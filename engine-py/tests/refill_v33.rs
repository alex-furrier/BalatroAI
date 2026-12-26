#![cfg(feature = "shop-preview")]
use balatro_engine::card::{Card, Enhancement, Suit::*};
use balatro_engine::hand_eval::HandType;
use balatro_engine::preview::SUBSETS;
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::refill::{self, packed_v33, FIELDS_V33};
use balatro_env::spec::*;

fn hand() -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("REFILL33");
    e.step(&Action::SelectBlind).unwrap();
    e.game.hand = [14, 14, 10, 8, 7, 6, 4, 2]
        .into_iter()
        .enumerate()
        .map(|(i, r)| Card::new(r, [Spades, Clubs, Hearts, Diamonds][i % 4]))
        .collect();
    e.game.blind.as_mut().unwrap().chips = 50.;
    e
}

fn row(rows: &[f32], mask: u32) -> &[f32] {
    let i = SUBSETS.iter().position(|s| s.mask() == mask).unwrap();
    &rows[i * FIELDS_V33..][..FIELDS_V33]
}

#[test]
fn retained_clear_matches_disjoint_plays_and_v32_prefix() {
    let mut e = hand();
    for n in [8, 10, 13] {
        while e.game.hand.len() < n {
            e.game.hand.push(Card::new(3, Spades));
        }
        for h in [1, 2] {
            e.game.hands_left = h;
            let o = e.obs();
            let rows = packed_v33(&e, &o.roles);
            assert_eq!(rows.len(), 637 * 15);
            let old = refill::packed(&e, &o.roles);
            let clear = |i: usize| o.sub_play[i * F_SUB_PLAY + SP_CLEARS] == 1.;
            let winners: Vec<_> = SUBSETS
                .iter()
                .enumerate()
                .filter(|(i, _)| clear(*i))
                .map(|(_, s)| s.mask())
                .collect();
            assert!(winners.contains(&3));
            for (i, s) in SUBSETS.iter().enumerate() {
                let r = &rows[i * 15..][..15];
                assert_eq!(r[..9], old[i * 9..][..9]);
                if r[8] == 0. {
                    assert_eq!(r, [0.; 15]);
                    continue;
                }
                let kept = winners.iter().any(|w| w & s.mask() == 0);
                assert_eq!(r[9], f32::from(h == 1 && !clear(i)));
                assert_eq!(r[10], f32::from(h >= 2 && !clear(i) && kept));
                assert_eq!(r[11], f32::from(!kept));
            }
            assert_eq!(row(&rows, 4)[10], f32::from(h == 2));
            assert_eq!(row(&rows, 3)[9], 0.);
        }
    }
}

#[test]
fn physical_draw_enumeration_matches_blackboard_and_level_weighted_ev() {
    let mut e = hand();
    e.set_jokers(&["j_blackboard".into(), "j_banner".into()])
        .unwrap();
    e.set_hand_levels(&[("Pair".into(), 3), ("Flush".into(), 2)])
        .unwrap();
    let value = |kind| {
        let level = e.game.levels.get(kind);
        level.chips * level.mult
    };
    let pair = value(HandType::Pair);
    let flush = value(HandType::Flush);
    e.game.hand = [2, 3, 4, 6, 8, 9, 10, 11]
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            Card::new(
                r,
                [Spades, Spades, Spades, Clubs, Clubs, Clubs, Hearts, Hearts][i],
            )
        })
        .collect();
    let mut wild = Card::new(12, Hearts);
    wild.enhancement = Enhancement::Wild;
    let mut stone = Card::new(3, Spades);
    stone.enhancement = Enhancement::Stone;
    e.game.deck.cards = vec![
        Card::new(2, Spades),
        Card::new(2, Hearts),
        Card::new(6, Clubs),
        wild,
        stone,
    ];
    let rows = packed_v33(&e, &e.obs().roles);
    let mut black = 0.;
    let mut ev = 0.;
    let mut draws = 0.;
    for (i, a) in e.game.deck.cards.iter().enumerate() {
        for b in &e.game.deck.cards[..i] {
            draws += 1.;
            let draw = [a, b];
            if draw
                .iter()
                .all(|c| c.is_suit_flush_calc(Spades, false) || c.is_suit_flush_calc(Clubs, false))
            {
                black += 1.;
            }
            for c in &e.game.hand[..6] {
                if draw.iter().any(|d| !d.is_stone() && d.id == c.id) {
                    ev += pair;
                }
            }
            for suit in [Spades, Clubs] {
                if draw.iter().all(|c| c.is_suit_flush_calc(suit, false)) {
                    ev += flush;
                }
            }
        }
    }
    let r = row(&rows, 0xc0);
    assert_eq!(r[12], (black / draws) as f32);
    assert_eq!(r[13], (ev / draws) as f32);
    assert_eq!(r[14], 30.);
    assert_eq!(row(&rows, 1)[12], 0.);
    e.game.deck.cards.reverse();
    assert_eq!(rows, packed_v33(&e, &e.obs().roles));
    e.game.discards_left = 0;
    assert_eq!(row(&packed_v33(&e, &e.obs().roles), 0xc0)[14], 0.);
}

#[test]
fn pooled_hidden_identities_and_acorn_never_predict_clears_or_draws_from_secrets() {
    let mut e = hand();
    e.set_jokers(&["j_blackboard".into()]).unwrap();
    e.game.hand[1].face_down = true;
    let rows = packed_v33(&e, &e.obs().roles);
    assert_eq!(row(&rows, 2)[..9], [1., 0., 0., 0., 0., 0., 1., 0., 0.]);
    assert!(row(&rows, 2)[13] > 0.);
    assert_eq!(row(&rows, 2)[12], 0.);
    std::mem::swap(&mut e.game.hand[1], &mut e.game.deck.cards[0]);
    e.game.hand[1].face_down = true;
    e.game.deck.cards[0].face_down = false;
    assert_eq!(rows, packed_v33(&e, &e.obs().roles));
    e.game.hand[1].face_down = false;
    e.blind_discards.push(e.game.deck.cards.pop().unwrap());
    let rows = packed_v33(&e, &e.obs().roles);
    std::mem::swap(&mut e.blind_discards[0], &mut e.game.deck.cards[0]);
    assert_eq!(rows, packed_v33(&e, &e.obs().roles));
    e.reset("ACORN21A");
    e.set_jokers(&["j_banner".into(), "j_blueprint".into()])
        .unwrap();
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    e.game.hands_left = 1;
    let rows = packed_v33(&e, &e.obs().roles);
    assert_eq!(row(&rows, 1)[8], 1.);
    assert!(rows.chunks_exact(15).all(|r| r[9..] == [0.; 6]));
    e.done = true;
    assert!(packed_v33(&e, &e.obs().roles).iter().all(|&v| v == 0.));
}

#[cfg(feature = "public-firewall")]
#[test]
fn physical_hidden_keep_and_draw_are_distinct_samples_from_one_pool() {
    let mut e = hand();
    e.set_jokers(&["j_blackboard".into()]).unwrap();
    use balatro_engine::card::Seal;
    let mut pool = [
        Card::new(9, Spades),
        Card::new(9, Clubs),
        Card::new(2, Spades),
        Card::new(6, Hearts),
        Card::new(3, Clubs),
    ];
    pool[0].enhancement = Enhancement::Steel;
    pool[1].enhancement = Enhancement::Glass;
    pool[2].seal = Some(Seal::Blue);
    pool[3].enhancement = Enhancement::Gold;
    pool[4].seal = Some(Seal::Purple);
    e.game.hand = (2..8)
        .map(|r| Card::new(r, if r < 5 { Spades } else { Clubs }))
        .collect();
    e.game.hand.extend(pool[..2].iter().copied().map(|mut c| {
        c.face_down = true;
        c
    }));
    e.game.deck.cards = pool[2..4].to_vec();
    e.blind_discards.push(pool[4]);
    let mut ev = 0.;
    let mut black = 0.;
    let mut worlds = 0.;
    for (i, kept) in pool.iter().enumerate() {
        for (j, drawn) in pool.iter().enumerate() {
            if i == j {
                continue;
            }
            worlds += 1.;
            let held = e.game.hand[..6].iter().chain([kept]);
            if held.clone().chain([drawn]).all(|c| !c.suit.is_red()) {
                black += 1.;
            }
            for (kind, hits) in [
                (
                    HandType::Pair,
                    held.clone().filter(|c| c.id == drawn.id).count() == 1,
                ),
                (
                    HandType::Flush,
                    held.filter(|c| c.suit == drawn.suit).count() == 4,
                ),
            ] {
                let level = e.game.levels.get(kind);
                if hits {
                    ev += level.chips * level.mult;
                }
            }
        }
    }
    let rows = packed_v33(&e, &e.obs().roles);
    let r = row(&rows, 128);
    assert_eq!(r[..9], [1., 0.4, 0.4, 0.4, 0.4, 0.4, 1., 0., 0.]);
    assert_eq!(r[12], (black / worlds) as f32);
    assert_eq!(r[13], (ev / worlds) as f32);
    assert_eq!(row(&rows, 7)[..2], [2., 0.8]);
    std::mem::swap(&mut e.blind_discards[0], &mut e.game.deck.cards[0]);
    assert_eq!(rows, packed_v33(&e, &e.obs().roles));
}

#[test]
fn reused_output_clears_padding_and_handles_a_full_concealed_hand() {
    let mut e = hand();
    let mut out = vec![f32::NAN; refill::WIDTH_V33];
    let roles = e.obs().roles;
    refill::fill_v33(&e, &roles, &mut out);
    assert_eq!(out, packed_v33(&e, &roles));
    let mut steel = Card::new(9, Spades);
    steel.enhancement = Enhancement::Steel;
    e.game.deck.cards = vec![steel; 5];
    steel.face_down = true;
    e.game.hand = vec![steel; MAX_HAND_R5];
    e.game.hand_size = MAX_HAND_R5 as i64;
    let roles = e.obs().roles;
    refill::fill_v33(&e, &roles, &mut out);
    assert_eq!(row(&out, 31)[..9], [5., 32., 0., 0., 0., 0., 1., 0., 0.]);
    assert!(out.iter().all(|v| v.is_finite()));
    e.done = true;
    refill::fill_v33(&e, &roles, &mut out);
    assert!(out.iter().all(|&v| v == 0.));
}

#[test]
fn truncated_joint_tokens_still_publish_marginals_but_not_completion() {
    let mut e = hand();
    let mut steel = Card::new(14, Spades);
    steel.enhancement = Enhancement::Steel;
    e.game.deck.cards = vec![steel; MAX_DECK_MODS + MAX_DECK_MODS_X + 1];
    let roles = e.obs().roles;
    let rows = packed_v33(&e, &roles);
    assert_eq!(row(&rows, 1)[..7], [1., 1., 0., 0., 0., 0., 1.]);
    assert_eq!(row(&rows, 1)[12..14], [0.; 2]);
    assert_eq!(refill::packed(&e, &roles)[6], 0.);
}

#[test]
fn concealed_boss_refill_is_exact_across_64_worlds() {
    for boss in ["bl_mark", "bl_wheel", "bl_fish", "bl_house"] {
        let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
        e.reset("REFILL33");
        e.build_boss_round(boss, 8).unwrap();
        if boss == "bl_fish" {
            e.game.blind.as_mut().unwrap().chips = 1e30;
            e.step(&Action::Play(vec![0])).unwrap();
        }
        let slot = e.game.hand.iter().position(|c| c.face_down).expect(boss);
        e.game.deck.cards[0].enhancement = Enhancement::Steel;
        let hidden = e.game.hand.iter().filter(|c| c.face_down).count();
        let rows = packed_v33(&e, &e.obs().roles);
        let r = row(&rows, 1 << slot);
        assert_eq!(r[0], 1.);
        assert_eq!(
            r[1],
            hidden as f32 / (hidden + e.game.deck.cards.len()) as f32
        );
        assert_eq!(r[6..11], [1., 0., 0., 0., 0.]);
        assert!(r[13] > 0., "{boss}");
        for seed in 0..64 {
            let w = balatro_env::whatif::world(&e, seed);
            assert_eq!(rows, packed_v33(&w, &w.obs().roles), "{boss} {seed}");
        }
    }
}
