#![cfg(feature = "shop-preview")]
use balatro_engine::card::{Card, Enhancement, Seal, Suit};
use balatro_engine::hand_eval::HandType;
use balatro_engine::preview::SUBSETS;
use balatro_env::core::{EnvConfig, EnvCore};
use balatro_env::preview_v3::market;
use balatro_env::spec::*;
use balatro_env::{preview_v3, refill, whatif};

fn shop(board: &[&str], offer: &str) -> EnvCore {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.auto_order = true;
    cfg.auto_card_order = true;
    let mut e = EnvCore::new(cfg);
    e.reset("S6VW25SH");
    e.build_shop_rung(
        &board.iter().map(|k| k.to_string()).collect::<Vec<_>>(),
        &[],
        &[offer.into()],
        8,
        140.,
        "bl_wall",
        1,
    )
    .unwrap();
    e.game.shop.as_mut().unwrap().jokers[0].cost = 10;
    e
}
fn direct(e: &EnvCore) -> f32 {
    market(e)
        .iter()
        .find(|r| r[0] == A_BUY as f32 && r[2] == -1.)
        .unwrap()[3]
}

#[test]
fn t240_blueprint_can_copy_hologram_after_the_bull_sale() {
    let mut e = shop(
        &["j_supernova", "j_certificate", "j_baseball", "j_hologram"],
        "j_blueprint",
    );
    e.game.jokers[3].x_mult = 2.5;
    e.set_hand_levels(&[("Pair".into(), 20)]).unwrap();
    let gain = direct(&e);
    println!("t240: {gain}");
    assert!(gain > 1. && (gain - 2.5f32.log2()).abs() < 0.02);
    e.config.auto_order = false;
    e.config.move_budget = 0;
    assert_eq!(direct(&e), 0.);
}

#[test]
fn canonical_mult_and_brainstorm_match_the_post_buy_board() {
    for (board, offer) in [
        (["j_cavendish", "j_bull"], "j_joker"),
        (["j_bull", "j_cavendish"], "j_brainstorm"),
        (["j_joker", "j_bull"], "j_cavendish"),
    ] {
        let mut e = shop(&board, offer);
        let row = market(&e)
            .into_iter()
            .find(|r| r[0] == A_BUY as f32)
            .unwrap();
        let out = preview_v3::packed_v32(&e);
        assert_eq!(&out[..preview_v3::WIDTH], preview_v3::packed(&e));
        assert_eq!(out[preview_v3::WIDTH], 1.);
        assert!((out[preview_v3::WIDTH + 1] - (row[7] - row[3])).abs() < 1e-5);
        e.step(&balatro_env::core::Action::Buy(0)).unwrap();
        let after = preview_v3::packed_v32(&e);
        assert!(
            (after[preview_v3::WIDTH + 1] - row[7]).abs() < 1e-5,
            "{offer}: {row:?} vs {}",
            after[preview_v3::WIDTH + 1]
        );
    }
    let mut e = shop(&[], "j_joker");
    e.game.shop.as_mut().unwrap().jokers.clear();
    assert!(market(&e).is_empty());
    assert_eq!(preview_v3::packed_v32(&e)[preview_v3::WIDTH], 1.);
}

fn index(mask: u32) -> usize {
    SUBSETS.iter().position(|s| s.mask() == mask).unwrap()
}

fn hand() -> EnvCore {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.auto_card_order = true;
    let mut e = EnvCore::new(cfg);
    e.reset("REFILL32");
    e.step(&balatro_env::core::Action::SelectBlind).unwrap();
    for (c, rank) in e.game.hand.iter_mut().zip([14, 14, 11, 9, 8, 6, 4, 2]) {
        c.id = rank;
    }
    e.game.hand[0].enhancement = Enhancement::Steel;
    e.game.hand[2].seal = Some(Seal::Blue);
    e.game.hand[4].seal = Some(Seal::Purple);
    e.game.hand[5].enhancement = Enhancement::Gold;
    e.game.deck.cards.truncate(4);
    let u = &mut e.game.deck.cards;
    u[0].enhancement = Enhancement::Steel;
    u[0].seal = Some(Seal::Blue);
    u[1].enhancement = Enhancement::Glass;
    u[2].enhancement = Enhancement::Gold;
    u[2].seal = Some(Seal::Purple);
    u[3].enhancement = Enhancement::Steel;
    e
}

#[test]
fn exact_kept_plus_refill_across_all_subsets_and_worlds() {
    let mut e = hand();
    let rows = refill::packed(&e, &e.obs().roles);
    for (i, s) in SUBSETS[..218].iter().enumerate() {
        let row = &rows[i * 9..][..9];
        let d = s.len.min(4) as f32;
        let kept = |k: usize| f32::from(s.mask() & (1u32 << k) == 0u32);
        assert_eq!(
            row[..7],
            [
                d,
                kept(0) + d / 2.,
                d / 4.,
                kept(2) + d / 4.,
                kept(5) + d / 4.,
                kept(4) + d / 4.,
                1.
            ]
        );
        assert_eq!(row[8], 1.);
        assert_eq!(row[7] as u32 & !s.mask(), 0);
    }
    assert_eq!(rows[index(7) * 9 + 7], 3.); // two Aces score, Jack is kicker
    assert!(rows[218 * 9..].iter().all(|&v| v == 0.));
    for seed in 0..64 {
        let w = whatif::world(&e, seed);
        assert_eq!(refill::packed(&w, &w.obs().roles), rows);
    }
    e.game.hand_size = 6;
    e.game.deck.cards.clear();
    assert_eq!(
        &refill::packed(&e, &e.obs().roles)[..7],
        &[0., 0., 0., 1., 1., 1., 1.]
    );
}

#[test]
fn hidden_pool_and_outside_window_roles_are_not_inferred() {
    let mut e = hand();
    e.blind_discards.push(e.game.deck.cards.pop().unwrap());
    assert_eq!(refill::packed(&e, &e.obs().roles)[6], 0.);
    e.blind_discards.clear();
    e.game.hand[2].face_down = true;
    let r = refill::packed(&e, &e.obs().roles);
    assert_eq!(r[index(7) * 9 + 6..index(7) * 9 + 9], [0.; 3]);
    e.game.hand[2].face_down = false;
    e.game.hand.extend([
        Card::new(3, Suit::Clubs),
        Card::new(5, Suit::Hearts),
        Card::new(14, Suit::Hearts),
    ]);
    e.game.hand[10].forced_selection = true;
    let perm = e.hand_perm();
    let a = perm.unmap(10);
    let b = perm.unmap(1);
    assert!(a < 10 && b < 10);
    let r = refill::packed(&e, &e.obs().roles);
    let pair = (1 << a) | (1 << b);
    assert_eq!(r[index(pair) * 9 + 7], pair as f32);
    assert_eq!(r[index(1 << b) * 9..index(1 << b) * 9 + 9], [0.; 9]);
}

#[test]
fn move_card_sharp_or_vagabond_is_public_and_action_specific() {
    let mut e = hand();
    let original = e.game.hand.clone();
    e.game.deck.cards.extend(original.clone());
    e.game.blind.as_mut().unwrap().chips = 1e12;
    e.step(&balatro_env::core::Action::Play(vec![0, 1]))
        .unwrap();
    e.game.hand = original;
    e.config.auto_order = true;
    let board = shop(&["j_vagabond", "j_card_sharp", "j_blueprint"], "j_joker");
    e.game.jokers = board.game.jokers;
    e.game.joker_meta = board.game.joker_meta;
    assert_eq!(e.game.levels.get(HandType::Pair).played_this_round, 1);
    assert!(e.masks().action_type[A_MOVE_JOKER]);
    let preview = |env: &EnvCore| balatro_env::moves::packed(env, &env.obs().roles);
    let rows = preview(&e);
    let i = 2 * MAX_JOKERS_R5 * 4;
    assert_eq!(&rows[i..i + 4], &[1., 0., 1., 1.]);
    assert_eq!(rows[i + 4], 1.);
    assert!(rows[i + 5] > 1.5);
    assert_eq!(&rows[i + 6..i + 8], &[2., 0.]);
    for seed in 0..64 {
        assert_eq!(rows, preview(&whatif::world(&e, seed)));
    }
    e.joker_moves = 2;
    assert!(preview(&e).iter().all(|&x| x == 0.));
    e.joker_moves = 0;
    e.game.hand[0].face_down = true;
    assert!(preview(&e).iter().all(|&x| x == 0.));
    e.reset("ACORN21A");
    e.set_jokers(&["j_vagabond", "j_card_sharp", "j_blueprint"].map(String::from))
        .unwrap();
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    for seed in 0..64 {
        assert!(preview(&whatif::world(&e, seed)).iter().all(|&x| x == 0.));
    }
}

#[test]
fn pinned_destinations_preview_the_effective_drag() {
    for (board, from) in [
        (["j_vagabond", "j_blueprint", "j_cavendish"], 1),
        (["j_vagabond", "j_cavendish", "j_blueprint"], 2),
    ] {
        let mut e = hand();
        e.config.auto_order = true;
        e.set_jokers(&board.map(String::from)).unwrap();
        e.game.jokers[0].pinned = true;
        let rows = balatro_env::moves::packed(&e, &e.obs().roles);
        let i = from * MAX_JOKERS_R5 * 4;
        let a = balatro_env::core::Action::MoveJoker(from, 0);
        e.validate(&a).unwrap();
        e.step(&a).unwrap();
        assert_eq!(e.game.jokers[1].kind.key(), "j_blueprint");
        assert_eq!(e.game.jokers[2].kind.key(), "j_cavendish");
        assert_eq!(rows[i], 1.);
        // The pinned-prefix no-op retains original seat 3 on both sides.
        let pair = if from == 1 { 25. * 3. + 3. } else { 2. };
        assert_eq!(&rows[i + 2..i + 4], &[pair, 0.]);
        if from == 1 {
            assert_eq!(rows[i + 1], 0.);
        } else {
            assert!(rows[i + 1] > 1.5);
        }
        assert!(rows[..4 * MAX_JOKERS_R5].iter().all(|&x| x == 0.));
    }
}

#[test]
fn preview_respects_hand_bounds_and_window_roles() {
    for acorn in [true, false] {
        let mut e = hand();
        if acorn {
            e.reset("ACORN21A");
            e.set_jokers(&["j_blueprint", "j_joker", "j_half"].map(String::from))
                .unwrap();
            e.build_boss_round("bl_final_acorn", 8).unwrap();
        }
        for n in std::iter::once(7).chain(0..=13) {
            e.game.hand = [14, 14, 12, 12, 9, 8, 6, 4, 3, 2, 14, 12, 9]
                .into_iter()
                .take(n)
                .enumerate()
                .map(|(i, rank)| {
                    let suit = [Suit::Hearts, Suit::Clubs][i % 2];
                    let mut c = Card::new(rank, suit);
                    c.face_down = acorn && i == 2;
                    c.forced_selection = n > HAND_WINDOW && i == n - 1;
                    c
                })
                .collect();
            let perm = e.hand_perm();
            if n > HAND_WINDOW {
                assert!(!perm.is_identity());
                assert_eq!(perm.map(HAND_WINDOW - 1), n - 1);
            }
            let o = e.obs();
            if !acorn && n > 2 {
                e.game.hand[2].face_down = true;
                let hidden = e.obs();
                for (i, sub) in SUBSETS.iter().enumerate() {
                    if sub.mask() & (1 << 2) != 0 {
                        assert_eq!(hidden.roles[i], 0);
                        let row = &hidden.sub_play[i * F_SUB_PLAY..][..F_SUB_PLAY];
                        assert_eq!(row, [0.; F_SUB_PLAY]);
                    }
                }
                e.game.hand[2].face_down = false;
            }
            for (i, sub) in SUBSETS.iter().enumerate() {
                let row = &o.sub_play[i * F_SUB_PLAY..][..F_SUB_PLAY];
                let slots = sub.to_vec();
                let case = format!("acorn={acorn} n={n} slots={slots:?}");
                let missing_forced = n > HAND_WINDOW && !slots.contains(&(HAND_WINDOW - 1));
                if slots
                    .iter()
                    .any(|&k| k >= n || e.game.hand[perm.map(k)].face_down)
                    || (!acorn && missing_forced)
                {
                    assert_eq!(row, [0.; F_SUB_PLAY], "{case}");
                    assert_eq!(o.roles[i], 0, "{case}");
                    continue;
                }
                if missing_forced {
                    continue; // Acorn and Bell cannot coexist in a real round.
                }
                let cards: Vec<_> = slots.iter().map(|&k| e.game.hand[perm.map(k)]).collect();
                let eval =
                    balatro_engine::hand_eval::evaluate_poker_hand(&cards, e.game.eval_ctx());
                let kind = eval.top.unwrap();
                assert_eq!(row[SP_TYPE], kind.index() as f32, "{case}");
                let mut roles = TYPE_KNOWN;
                for &j in &eval.groups(kind)[0] {
                    roles |= 1 << slots[j];
                }
                if acorn {
                    let mut expected = [0.; F_SUB_PLAY];
                    expected[SP_TYPE] = kind.index() as f32;
                    assert_eq!(row, expected, "{case}");
                    assert_eq!(o.roles[i], roles, "{case}");
                } else {
                    assert_eq!(row[SP_OK], 1., "{case}");
                    if row[SP_CLEARS] == 1. {
                        roles |= CLEARS_PUBLIC;
                    }
                    assert_eq!(o.roles[i] & !BEST_PUBLIC, roles, "{case}");
                }
            }
        }
    }
}

#[test]
fn acorn_refill_is_public_across_orders_and_64_worlds() {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.auto_order = true;
    cfg.auto_card_order = true;
    cfg.facts_only = true;
    cfg.stake = 8;
    let mut e = EnvCore::new(cfg);
    e.reset("ASTRAB01");
    let keys = ["j_joker", "j_blueprint", "j_half"];
    e.set_jokers(&keys.map(String::from)).unwrap();
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    e.game.hand[0].id = 14;
    e.game.hand[1].id = 14;
    e.game.hand[2].id = 7;
    e.game.hand[3].enhancement = Enhancement::Stone;
    e.game.hand[4].face_down = true;
    let baseline = e.obs();
    let rows = refill::packed(&e, &baseline.roles);
    for a in 0..3 {
        for b in 0..3 {
            if a == b {
                continue;
            }
            let order = [a, b, 3 - a - b];
            for world in 0..64 {
                let mut w = e.clone();
                w.game.jokers = order.map(|i| e.game.jokers[i].clone()).to_vec();
                w.game.joker_meta = order.map(|i| e.game.joker_meta[i].clone()).to_vec();
                w.game.determinize(world);
                let o = w.obs();
                assert_eq!(o.roles, baseline.roles);
                assert_eq!(o.sub_play, baseline.sub_play);
                assert_eq!(refill::packed(&w, &o.roles), rows);
            }
        }
    }
    let i = index(15) * 9;
    assert_eq!(&rows[i + 6..i + 9], &[0., 11., 1.]);
    assert_eq!(baseline.roles[index(31)], 0);
    e.set_jokers(&["j_splash".into()]).unwrap();
    assert_eq!(e.obs().roles[index(15)], TYPE_KNOWN | 15);
    e.game.jokers[0].debuff = true;
    assert_eq!(e.obs().roles[index(15)], TYPE_KNOWN | 11);
}

#[test]
fn acorn_preserves_face_up_type_and_scoring_slots_only() {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("ACORN21A");
    e.set_jokers(&["j_blueprint", "j_joker", "j_half"].map(String::from))
        .unwrap();
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    e.game.hand = [14, 14, 12, 12, 11, 11, 6, 2]
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            Card::new(
                r,
                if i % 2 == 0 {
                    Suit::Hearts
                } else {
                    Suit::Clubs
                },
            )
        })
        .collect();
    let o = e.obs();
    assert_eq!(
        o.sub_play[index(3) * F_SUB_PLAY + SP_TYPE],
        HandType::Pair.index() as f32
    );
    assert_eq!(
        o.sub_play[index(0b11010101) * F_SUB_PLAY + SP_TYPE],
        HandType::HighCard.index() as f32
    );
    assert!(o.jokers_id.iter().all(|&x| x == 0));
    assert!(o
        .sub_play
        .chunks_exact(F_SUB_PLAY)
        .all(|r| r.iter().enumerate().all(|(j, &v)| j == SP_TYPE || v == 0.)));
    e.game.jokers.reverse();
    e.game.joker_meta.reverse();
    assert_eq!(e.obs().sub_play, o.sub_play);
    e.game.hand[0].face_down = true;
    let hidden = e.obs();
    assert_eq!(hidden.roles[index(3)], 0);
    assert_eq!(hidden.roles[index(12)], TYPE_KNOWN | 12);
    assert_eq!(hidden.sub_play[index(3) * F_SUB_PLAY + SP_TYPE], 0.);
    assert_eq!(
        hidden.sub_play[index(12) * F_SUB_PLAY + SP_TYPE],
        HandType::Pair.index() as f32
    );
}
