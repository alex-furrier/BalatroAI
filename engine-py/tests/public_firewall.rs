#![cfg(feature = "public-firewall")]
use balatro_engine::card::{Edition, Enhancement};
use balatro_engine::game::{State, PERISHABLE_ROUNDS};
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::packed::{OBS_F, OBS_I};
use balatro_env::spec::{
    F_JOKER, F_JOKER_X, GID_VOUCHER, GX_ADEQ_NEXT, JX_PERISH_EXPIRED, J_DEBUFF, J_PERISH,
    J_PERISH_TALLY, J_PRESENT, MAX_JOKERS, R5_DISCARD_AUX, X5_CONS, X5_JOKERS, X5_JOKERS_X,
};

fn fresh() -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("PUBLIC21");
    e
}

fn twins(a: &EnvCore, b: &EnvCore) {
    let mut x = vec![0.; OBS_F];
    let mut y = x.clone();
    let mut i = vec![0; OBS_I];
    let mut j = i.clone();
    let left = a.obs_into(&mut x, &mut i);
    let right = b.obs_into(&mut y, &mut j);
    assert_eq!(left, right);
    assert_eq!(i, j);
    assert_eq!(
        x.iter()
            .zip(&y)
            .position(|(a, b)| a.to_bits() != b.to_bits()),
        None
    );
    assert_eq!(a.masks(), b.masks());
    assert_eq!(a.legal_actions(), b.legal_actions());
}

#[test]
fn fish_and_hook_pool_only_surviving_unseen_cards() {
    for boss in ["bl_fish", "bl_hook"] {
        let mut a = fresh();
        a.build_boss_round(boss, 8).unwrap();
        a.game.blind.as_mut().unwrap().chips = 1e30;
        let action = if boss == "bl_fish" {
            a.step(&Action::Play(vec![0])).unwrap();
            Action::Discard(vec![a.game.hand.iter().position(|c| c.face_down).unwrap()])
        } else {
            for c in &mut a.game.hand[1..] {
                c.face_down = true;
            }
            Action::Play(vec![0])
        };
        let mut probe = a.clone();
        probe.step(&action).unwrap();
        let hidden = probe.blind_discards[0].sort_id;
        let fd = a
            .game
            .hand
            .iter()
            .position(|c| c.sort_id == hidden)
            .unwrap();
        a.game.hand[fd].enhancement = Enhancement::Steel;
        let mut b = a.clone();
        let other = &mut b.game.deck.cards[0];
        let card = &mut b.game.hand[fd];
        std::mem::swap(&mut other.id, &mut card.id);
        std::mem::swap(&mut other.suit, &mut card.suit);
        std::mem::swap(&mut other.enhancement, &mut card.enhancement);
        for e in [&mut a, &mut b] {
            e.step(&action).unwrap();
            assert_eq!(
                e.blind_discards.len(),
                if boss == "bl_fish" { 1 } else { 2 }
            );
            let obs = e.obs();
            assert_eq!(obs.deck_aux[0], e.game.deck.cards.len() as f32);
            assert_eq!(obs.g_r5[R5_DISCARD_AUX], 1. / 52.);
        }
        twins(&a, &b);
        a.game.blind.as_mut().unwrap().chips = 0.;
        a.step(&Action::Play(vec![0])).unwrap();
        assert!(a.blind_discards.is_empty());
    }
    let mut e = fresh();
    e.set_jokers(&["j_trading".into()]).unwrap();
    e.build_boss_round("bl_fish", 8).unwrap();
    e.game.hand[0].face_down = true;
    e.step(&Action::Discard(vec![0])).unwrap();
    assert!(e.blind_discards.is_empty() && e.game.discard_pile.is_empty());
}

#[test]
fn first_skip_pack_does_not_reveal_voucher() {
    let mut a = fresh();
    a.game.tag_small = "tag_buffoon".into();
    a.step(&Action::SkipBlind).unwrap();
    assert_eq!(a.game.state, State::PackOpen);
    let mut b = a.clone();
    a.game.voucher = "v_antimatter".into();
    b.game.voucher = "v_crystal_ball".into();
    twins(&a, &b);
    assert_eq!(a.obs().global_ids[GID_VOUCHER], 0);
    for e in [&mut a, &mut b] {
        e.game.pack.as_mut().unwrap().interrupt = State::Shop;
    }
    assert_ne!(
        a.obs().global_ids[GID_VOUCHER],
        b.obs().global_ids[GID_VOUCHER]
    );
}

#[test]
fn shop_memory_expires_before_boss_cashout_even_for_a_repeated_key() {
    let mut e = fresh();
    e.build_shop_rung(&[], &[], &[], 1, 10., "bl_wall", 0)
        .unwrap();
    e.game.voucher = "v_antimatter".into();
    e.step(&Action::EndShop).unwrap();
    assert_ne!(e.obs().global_ids[GID_VOUCHER], 0);
    e.step(&Action::SelectBlind).unwrap();
    e.game.blind.as_mut().unwrap().chips = 0.;
    e.step(&Action::Play(vec![0])).unwrap();
    assert_eq!(e.game.state, State::RoundEval);
    assert_eq!(e.game.ante, 2);
    e.game.voucher = "v_antimatter".into();
    assert_eq!(e.obs().global_ids[GID_VOUCHER], 0);
}

#[test]
fn aura_enumerates_public_clicks_not_private_successes() {
    let mut a = fresh();
    a.set_consumables(&["c_aura".into()]).unwrap();
    a.build_boss_round("bl_house", 8).unwrap();
    a.game.deck.cards[0].edition = Some(Edition::Foil);
    let mut b = a.clone();
    // Move the whole Foil card: the joint modified-card multiset is public.
    std::mem::swap(&mut b.game.hand[0], &mut b.game.deck.cards[0]);
    b.game.hand[0].face_down = true;
    b.game.deck.cards[0].face_down = false;
    let click = Action::UseConsumable(0, vec![0]);
    assert!(a.legal_actions().contains(&click));
    twins(&a, &b);
    for e in [&mut a, &mut b] {
        e.game.hand[0].face_down = false;
    }
    assert!(a.legal_actions().contains(&click));
    assert!(!b.legal_actions().contains(&click));
}

#[test]
fn double_boss_tag_draws_are_not_defeats() {
    let [a, b] = [3, 8].map(|world| {
        let mut e = fresh();
        e.game.determinize(world);
        e.game.tag_small = "tag_boss".into();
        e.game.tags.push(balatro_engine::game::Tag {
            key: "tag_double".into(),
            triggered: false,
            orbital_hand: None,
        });
        e.step(&Action::SkipBlind).unwrap();
        e
    });
    assert_eq!(a.game.boss, b.game.boss);
    assert_ne!(a.game.item_ctx.bosses_used, b.game.item_ctx.bosses_used);
    #[cfg(feature = "tier-c")]
    assert_eq!(a.obs().transition, b.obs().transition);
    #[cfg(feature = "shop-preview")]
    assert_eq!(
        balatro_env::preview_v3::packed_v32(&a),
        balatro_env::preview_v3::packed_v32(&b)
    );
    assert_eq!([a.obs().g_x[37], b.obs().g_x[37]], [0., 0.]);
    twins(&a, &b);
}

#[test]
fn suit_history_counts_distinct_clears_and_resets() {
    let mut e = fresh();
    for (boss, count) in [
        ("bl_head", 1),
        ("bl_head", 1),
        ("bl_wall", 1),
        ("bl_window", 2),
        ("bl_club", 3),
        ("bl_goad", 4),
    ] {
        e.build_boss_round(boss, 8).unwrap();
        e.game.blind.as_mut().unwrap().chips = 0.;
        e.step(&Action::Play(vec![0])).unwrap();
        assert_eq!(e.game.state, State::RoundEval);
        assert_eq!(e.clone().obs().g_x[37], count as f32 / 4.);
        e.step(&Action::CashOut).unwrap();
        e.step(&Action::EndShop).unwrap();
    }
    e.reset("PUBLIC21");
    assert_eq!(e.obs().g_x[37], 0.);
}

#[test]
fn public_macro_changes_match_cold_scores() {
    let mut e = fresh();
    e.build_shop_rung(&[], &[], &[], 2, 30., "bl_wall", 1)
        .unwrap();
    e.game.debug_add_consumable("c_mercury");
    let changes: [fn(&mut EnvCore); 5] = [
        |e| {
            e.game.debug_redeem_voucher("v_observatory");
        },
        |e| {
            e.game.debug_add_consumable("c_mercury");
        },
        |e| {
            e.set_consumables(&["c_pluto".into(), "c_mercury".into()])
                .unwrap()
        },
        |e| e.set_jokers(&["j_joker".into()]).unwrap(),
        |e| e.game.jokers[0].edition = Some(Edition::Foil),
    ];
    for change in changes {
        let before = e.obs().g_x[GX_ADEQ_NEXT];
        change(&mut e);
        let warm = e.obs().g_x[GX_ADEQ_NEXT];
        *e.macro_ln_cache.lock().unwrap() = (0, 0.);
        assert_eq!(warm, e.obs().g_x[GX_ADEQ_NEXT]);
        assert_ne!(before, warm);
    }
}

#[test]
fn reroll_cash_matches_cold_bootstraps_and_bull() {
    for key in ["j_bootstraps", "j_bull"] {
        let mut e = fresh();
        e.build_shop_rung(&[key.into()], &[], &[], 1, 10., "bl_wall", 0)
            .unwrap();
        let before = e.obs().g_x[GX_ADEQ_NEXT];
        e.step(&Action::Reroll).unwrap();
        assert_eq!(e.game.dollars, 5.);
        let warm = e.obs().g_x[GX_ADEQ_NEXT];
        *e.macro_ln_cache.lock().unwrap() = (0, 0.);
        assert_eq!(warm, e.obs().g_x[GX_ADEQ_NEXT]);
        assert_ne!(before, warm);
    }
}

#[test]
fn visible_copier_move_cannot_read_a_hidden_hand() {
    let mut a = fresh();
    a.config.auto_order = true;
    a.config.copier_phase_swap = true;
    a.set_jokers(&["j_blueprint".into(), "j_mail".into(), "j_cavendish".into()])
        .unwrap();
    a.build_boss_round("bl_house", 8).unwrap();
    assert!(a.game.hand[0].face_down);
    let mut b = a.clone();
    let card = &mut b.game.hand[0];
    let other = b
        .game
        .deck
        .cards
        .iter_mut()
        .find(|c| c.id != card.id)
        .unwrap();
    std::mem::swap(&mut card.id, &mut other.id);
    std::mem::swap(&mut card.suit, &mut other.suit);
    twins(&a, &b);
    for e in [&mut a, &mut b] {
        e.step(&Action::MoveJoker(2, 1)).unwrap();
        assert_eq!(e.game.jokers[1].kind.key(), "j_cavendish");
    }
    twins(&a, &b);
}

#[test]
fn gold_perishable_expiry_is_distinct_from_temporary_debuff_only_in_v5() {
    for version in [4, 5] {
        let mut cfg = EnvConfig::default().with_obs_version(version);
        cfg.stake = 8;
        let mut e = EnvCore::new(cfg);
        e.reset("PERISH01");
        e.set_jokers(&vec!["j_joker".into(); e.joker_cap()])
            .unwrap();
        e.build_boss_round("bl_final_heart", 8).unwrap();
        for (perishable, tally, debuff, expired) in [
            (false, 0, false, 0.),
            (true, PERISHABLE_ROUNDS, false, 0.),
            (true, 1, true, 0.),
            (true, 0, true, 1.),
        ] {
            for j in &mut e.game.jokers {
                j.perishable = perishable;
                j.perish_tally = tally;
                j.debuff = debuff;
            }
            let o = e.obs();
            let check = |row: &[f32], extra: &[f32]| {
                assert_eq!(row[J_PERISH], f32::from(perishable));
                assert_eq!(row[J_DEBUFF], f32::from(debuff));
                assert_eq!(row[J_PERISH_TALLY], tally as f32 / PERISHABLE_ROUNDS as f32);
                assert_eq!(
                    extra[JX_PERISH_EXPIRED],
                    if version == 5 { expired } else { 0. }
                );
                assert_eq!(extra[7], 0.);
            };
            check(&o.jokers, &o.jokers_x);
            if version == 5 {
                check(&o.x5[X5_JOKERS..], &o.x5[X5_JOKERS_X..]);
            }
        }
    }
}

#[test]
fn perishable_expiry_respects_acorn_in_64_worlds() {
    for boss in ["bl_wall", "bl_final_acorn"] {
        let mut e = fresh();
        e.set_jokers(&vec!["j_joker".into(); MAX_JOKERS + 1])
            .unwrap();
        e.build_boss_round(boss, 8).unwrap();
        for i in [0, MAX_JOKERS] {
            let j = &mut e.game.jokers[i];
            j.perishable = true;
            j.perish_tally = 0;
            j.debuff = true;
        }
        for world in 0..64 {
            let mut w = e.clone();
            w.game.determinize(world);
            let o = w.obs();
            if boss == "bl_final_acorn" {
                let mut occupied = [0.; F_JOKER];
                occupied[J_PRESENT] = 1.;
                assert!(o.jokers.chunks_exact(F_JOKER).all(|row| row == occupied));
                assert!(o.jokers_x.iter().all(|&v| v == 0.));
                assert_eq!(&o.x5[X5_JOKERS..X5_JOKERS + F_JOKER], &occupied);
                assert!(o.x5[X5_JOKERS + F_JOKER..X5_CONS].iter().all(|&v| v == 0.));
            } else {
                assert_eq!(o.jokers_x[JX_PERISH_EXPIRED], 1.);
                assert_eq!(o.jokers_x[F_JOKER_X + JX_PERISH_EXPIRED], 0.);
                assert_eq!(o.x5[X5_JOKERS_X + JX_PERISH_EXPIRED], 1.);
            }
        }
    }
}

#[test]
fn acorn_all_orders_before_first_play_in_two_worlds() {
    let mut count = 0;
    for seed in ["ACORN21A", "ACORN21B"] {
        let mut e = fresh();
        e.config.auto_order = true;
        e.config.copier_phase_swap = true;
        e.reset(seed);
        e.set_jokers(&[
            "j_joker".into(),
            "j_blueprint".into(),
            "j_brainstorm".into(),
            "j_half".into(),
        ])
        .unwrap();
        e.build_boss_round("bl_final_acorn", 8).unwrap();
        assert!(e.masks().action_type[balatro_env::spec::A_MOVE_JOKER]);
        e.validate(&Action::MoveJoker(0, 1)).unwrap();
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    if a == b || b == c || a == c {
                        continue;
                    }
                    let order = [a, b, c, 6 - a - b - c];
                    let mut other = e.clone();
                    other.game.jokers = order.map(|i| e.game.jokers[i].clone()).to_vec();
                    other.game.joker_meta = order.map(|i| e.game.joker_meta[i].clone()).to_vec();
                    twins(&e, &other);
                    #[cfg(feature = "shop-preview")]
                    assert!(balatro_env::shop_preview::market(&other).is_empty());
                    count += 1;
                }
            }
        }
    }
    assert_eq!(count, 48);
}
