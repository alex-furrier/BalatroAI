#![cfg(feature = "shop-preview")]
use balatro_engine::game::{
    BlindState::{Defeated, Upcoming},
    PackItem, PackState, State,
};
use balatro_engine::item_gen::shop_voucher_card;
use balatro_env::core::{Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::subsets;
use balatro_env::{
    preview_v3::{fill_v33, market, packed_v32, packed_v33, WIDTH, WIDTH_V33},
    spec::*,
    whatif,
};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn shop(js: &[&str], offers: &[&str], boss: &str) -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("AX000001");
    e.build_shop_rung(
        &js.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        &[],
        &offers.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        8,
        50.,
        boss,
        1,
    )
    .unwrap();
    e
}

#[test]
fn public_boss_counters_keep_the_big_blind_target_and_hide_future_boss() {
    let mut e = shop(&[], &["j_chicot", "j_luchador"], "bl_flint");
    e.game.blind_states = [Defeated, Upcoming, Upcoming];
    let rows = market(&e);
    println!("small shop Flint {rows:?}");
    assert!(rows[0][3] > 1. && rows[1][3] > 1.);
    let target = (1. + e.game.blind_requirements().chips[1]).log2();
    assert!((f64::from(rows[0][6] - rows[0][7]) - target).abs() < 1e-5);
    e.game.shop.as_mut().unwrap().jokers[1].eternal = true;
    assert_eq!(market(&e)[1][3], 0.);
    e.game.shop.as_mut().unwrap().jokers[1].eternal = false;
    e.game.boss = "bl_wall".into();
    let wall = market(&e);
    assert!(wall[0][14] > 0.99 && wall[1][14] > 0.99);
    e.game.blind_states = [Upcoming; 3];
    let hidden = packed_v32(&e);
    for seed in 0..64 {
        let mut w = whatif::world(&e, seed);
        w.game.boss = ["bl_flint", "bl_plant", "bl_wall", "bl_water"][seed as usize % 4].into();
        assert_eq!(packed_v32(&w), hidden);
    }
}

#[test]
fn live_sales_restore_debuffed_kings_without_revealing_acorn() {
    for boss in ["bl_final_leaf", "bl_plant", "bl_final_acorn", "bl_house"] {
        let mut e = shop(&["j_baron", "j_mime", "j_luchador", "j_joker"], &[], boss);
        e.game.deck.cards.truncate(24);
        for c in &mut e.game.deck.cards {
            c.id = 13;
            c.enhancement = balatro_engine::card::Enhancement::Steel;
        }
        e.step(&Action::EndShop).unwrap();
        e.step(&Action::SelectBlind).unwrap();
        let rows = market(&e);
        if matches!(boss, "bl_final_acorn" | "bl_house") {
            assert!(rows.is_empty());
            continue;
        }
        assert_eq!(e.game.hand.len(), 8);
        assert!(e.game.hand.iter().all(|c| c.debuff));
        println!("{boss} {rows:?}");
        let sell = |s: usize| {
            rows.iter()
                .find(|r| r[0] == A_SELL_JOKER as f32 && r[1] == s as f32)
                .unwrap()[3]
        };
        assert!(sell(2) > 5.);
        if boss == "bl_final_leaf" {
            assert!(sell(3) > sell(0));
        } else {
            assert_eq!(rows.len(), 1);
            let mut debuffed = e.clone();
            debuffed.game.jokers[2].debuff = true;
            assert!(market(&debuffed).is_empty());
        }
        for seed in 0..64 {
            assert_eq!(market(&whatif::world(&e, seed)), rows);
        }
        let best = |env: &EnvCore| {
            env.obs()
                .sub_play
                .chunks_exact(F_SUB_PLAY)
                .map(|r| r[SP_L_SCORE] * 16.)
                .fold(0., f32::max)
        };
        let before = best(&e);
        e.step(&Action::SellJoker(2)).unwrap();
        assert!((best(&e) - before - sell(2)).abs() < 1e-4);
        assert!(e.game.hand.iter().all(|c| !c.debuff));
        assert!(market(&e).is_empty());
    }
}

fn boss_resources(e: &EnvCore) -> Vec<f32> {
    let before = format!("{:?}", e.game);
    let rows = packed_v33(e);
    let mut reused = vec![f32::NAN; WIDTH_V33];
    fill_v33(e, &mut reused);
    assert!(reused == rows);
    assert_eq!(rows.len(), WIDTH + 2 + 24 * 4);
    assert_eq!(rows[..WIDTH + 2], packed_v32(e));
    assert_eq!(format!("{:?}", e.game), before);
    rows[WIDTH + 2..].to_vec()
}

#[test]
fn live_boss_resources_match_sale_after_partial_progress() {
    for (boss, divisor, hands, discards) in [
        ("bl_wall", 2., 0., 0.),
        ("bl_final_vessel", 3., 0., 0.),
        ("bl_needle", 1., 3., 0.),
        ("bl_water", 1., 0., 3.),
        ("bl_plant", 1., 0., 0.),
    ] {
        let mut e = shop(&["j_joker", "j_luchador"], &[], boss);
        e.game.round_resets_discards = 3; // Gold Red deck
        e.step(&Action::EndShop).unwrap();
        e.step(&Action::SelectBlind).unwrap();
        let target = e.game.blind.as_ref().unwrap().chips;
        if divisor > 1. {
            e.game.chips = (target / 5.).floor();
        }
        let mut post = e.clone();
        post.step(&Action::SellJoker(1)).unwrap();
        assert_eq!(post.game.state, State::SelectingHand);
        let reduced = post.game.blind.as_ref().unwrap().chips;
        assert_eq!(reduced, target / divisor);
        assert_eq!(
            post.game.hands_left as f32 - e.game.hands_left as f32,
            hands
        );
        assert_eq!(
            post.game.discards_left as f32 - e.game.discards_left as f32,
            discards
        );
        let relief = (1. + target - e.game.chips).log2() - (1. + reduced - post.game.chips).log2();
        let mut expected = vec![0.; 24 * 4];
        expected[4..8].copy_from_slice(&[relief as f32, hands, discards, 0.]);
        assert_eq!(boss_resources(&e), expected, "{boss}");
        assert_eq!(boss_resources(&post), vec![0.; 24 * 4]);
    }
}

fn capacity(env: &EnvCore) -> f64 {
    let best_log = env
        .obs()
        .sub_play
        .chunks_exact(F_SUB_PLAY)
        .map(|r| 16. * r[SP_L_SCORE])
        .fold(0., f32::max);
    (1. + env.game.hands_left as f64 * (f64::from(best_log).exp2() - 1.)).log2()
}

#[test]
fn leaf_relief_matches_public_play_estimates_after_each_live_sale() {
    let mut e = shop(
        &["j_misprint", "j_space", "j_joker", "j_invisible"],
        &[],
        "bl_final_leaf",
    );
    e.step(&Action::EndShop).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    e.game.hands_left = 3;
    e.game.jokers[3].invis_rounds = 2;
    for card in &mut e.game.hand {
        card.enhancement = balatro_engine::card::Enhancement::Lucky;
        assert!(card.debuff);
    }
    let before = capacity(&e);
    let tail = boss_resources(&e);
    let rows = packed_v33(&e);
    for i in 0..3 {
        let mut post = e.clone();
        post.step(&Action::SellJoker(i)).unwrap();
        assert!(post.game.hand.iter().all(|c| !c.debuff));
        let expected = capacity(&post) - before;
        assert!(
            (f64::from(tail[i * 4]) - expected).abs() < 1e-4,
            "seller {i}: {} vs {expected}",
            tail[i * 4]
        );
        assert_eq!(&tail[i * 4 + 1..i * 4 + 4], &[0.; 3]);
    }
    assert!(tail[4] > tail[0]); // keeping Misprint beats selling it
    assert_eq!(&tail[12..16], &[0.; 4]); // random Invisible duplication
    assert!(!market(&e).iter().any(|r| r[1] == 3.));
    for seed in 0..64 {
        let twin = whatif::world(&e, seed);
        assert!(packed_v33(&twin) == rows, "hidden twin {seed}");
    }
    e.game.hand[0].face_down = true;
    assert_eq!(boss_resources(&e), vec![0.; 24 * 4]);
}

#[test]
fn boss_resources_require_a_visible_legal_active_sale() {
    let mut e = shop(&["j_luchador"], &[], "bl_wall");
    assert_eq!(boss_resources(&e), vec![0.; 24 * 4]);
    e.step(&Action::EndShop).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    assert!(boss_resources(&e)[0] > 0.);
    e.game.jokers[0].eternal = true;
    assert_eq!(boss_resources(&e), vec![0.; 24 * 4]);
    e.game.jokers[0].eternal = false;
    e.game.jokers[0].debuff = true;
    assert_eq!(boss_resources(&e), vec![0.; 24 * 4]);
    e.game.jokers[0].debuff = false;
    e.game.hand[0].face_down = true;
    assert_eq!(boss_resources(&e), vec![0.; 24 * 4]);
    e.game.hand[0].face_down = false;
    e.game.disable_boss();
    assert_eq!(boss_resources(&e), vec![0.; 24 * 4]);
}

// Rank 2, lane 8, update 30 tick 156. Subsets are policy window indices.
fn wall_before_luchador_sale() -> EnvCore {
    use Action::*;
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.deck = 9;
    cfg.stake = 1;
    cfg.endless = true;
    cfg.unlock_mode = UnlockMode::Random;
    cfg.auto_order = true;
    cfg.auto_card_order = true;
    cfg.ordered_targets = true;
    cfg.copier_phase_swap = true;
    let mut e = EnvCore::new(cfg);
    e.reset("1MKQ5P1K");
    let play = |i: usize| Play(subsets::table()[i].to_vec());
    #[rustfmt::skip]
    let actions = [
        SelectBlind, play(177), play(178), CashOut, Buy(0), EndShop,
        SelectBlind, play(21), play(163), CashOut, Buy(0), OpenPack(0),
        PickPackCard(1, vec![4, 2, 5]), EndShop,
        SelectBlind, play(93), play(94), CashOut, Buy(1), EndShop,
        SelectBlind, play(47), play(117), CashOut, Buy(0), Buy(0),
        UseConsumable(1, vec![]), SellConsumable(0), EndShop,
        SelectBlind, Discard(subsets::table()[172].to_vec()), play(3), play(137), play(172),
        CashOut, Buy(1), EndShop,
        SelectBlind, play(137), play(21), play(5), play(5), CashOut, OpenPack(1),
        PickPackCard(1, vec![1, 2]), BuyAndUse(1), Buy(0), SellJoker(3), EndShop,
        SelectBlind, play(162), play(36), play(182), CashOut, Buy(1), OpenPack(0),
        PickPackCard(1, vec![5]), EndShop,
        SelectBlind, play(197), CashOut, Buy(0), UseConsumable(0, vec![]),
        OpenPack(0), PickPackCard(1, vec![]), EndShop,
        SelectBlind, play(51),
    ];
    for action in actions {
        e.step(&e.action_from_window(action)).unwrap();
    }
    assert_eq!(e.game.boss, "bl_wall");
    assert_eq!(e.game.blind.as_ref().unwrap().chips, 8000.);
    assert_eq!(e.game.chips, 5054.);
    assert_eq!(e.game.jokers[2].kind.key(), "j_luchador");
    e
}

#[test]
fn boss_sale_preview_stops_before_round_settlement() {
    let mut e = wall_before_luchador_sale();
    let probe = e.clone();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(packed_v33(&probe)).unwrap());
    let rows = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("Wall preview stalled");
    assert_eq!(rows[..WIDTH + 2], packed_v32(&e));
    assert_eq!(
        rows[WIDTH + 2 + 8..WIDTH + 2 + 12],
        [2947_f32.log2(), 0., 0., 1.]
    );
    let offset = (11 * 25 + 3) * 13;
    assert_eq!(rows[offset], A_SELL_JOKER as f32);
    assert_eq!(rows[offset + 5], rows[offset + 4]); // zero chips remaining
    let mut times = Vec::new();
    for seed in 0..64 {
        let twin = whatif::world(&e, seed);
        let start = Instant::now();
        let actual = packed_v33(&twin);
        times.push(start.elapsed());
        assert_eq!(actual, rows);
    }
    if !cfg!(debug_assertions) {
        times.sort_unstable();
        assert!(
            times[32] < Duration::from_millis(5),
            "median {:?}",
            times[32]
        );
    }
    e.step(&Action::SellJoker(2)).unwrap();
    assert_eq!(e.game.state, State::RoundEval);
    assert_eq!(e.game.ante, 4);
}

#[test]
fn leaf_sale_matches_automatic_survivor_order() {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.auto_order = true;
    cfg.auto_card_order = true;
    let mut e = EnvCore::new(cfg);
    e.reset("IC000000");
    e.build_shop_rung(
        &[
            "j_luchador",
            "j_joker",
            "j_blueprint",
            "j_half",
            "j_cavendish",
        ]
        .map(String::from),
        &[],
        &["j_joker".into()],
        8,
        50.,
        "bl_final_leaf",
        1,
    )
    .unwrap();
    e.step(&Action::EndShop).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    let rows = market(&e);
    let r = rows.iter().find(|r| r[1] == 4.).unwrap();
    let mut post = e.clone();
    post.step(&Action::SellJoker(4)).unwrap();
    assert_eq!(post.game.jokers[1].kind.key(), "j_blueprint");
    let relief = f64::from(boss_resources(&e)[4 * 4]);
    assert!((relief - (capacity(&post) - capacity(&e))).abs() < 1e-4);
    assert_eq!(boss_resources(&post), vec![0.; 24 * 4]);
    let actual = post
        .obs()
        .sub_play
        .chunks_exact(F_SUB_PLAY)
        .map(|p| 16. * p[SP_L_SCORE])
        .fold(0., f32::max);
    assert!(
        (r[6] - actual).abs() < 1e-4,
        "predicted {} actual {actual}",
        r[6]
    );
    for seed in 0..64 {
        assert_eq!(market(&whatif::world(&e, seed)), rows);
    }
}

#[test]
fn main_voucher_is_not_pack_zero() {
    for key in [
        "v_observatory",
        "v_grabber",
        "v_nacho_tong",
        "v_wasteful",
        "v_recyclomancy",
    ] {
        let mut e = shop(&[], &[], "bl_wall");
        let voucher = shop_voucher_card(&mut e.game.item_ctx, key);
        e.game.shop.as_mut().unwrap().voucher = Some(voucher);
        e.validate(&Action::Buy(SHOP_VOUCHER_ROW)).unwrap();
        let row = market(&e)[0];
        assert_eq!(row[..3], [8., 6., -1.]);
        assert_eq!(row[3], 0.);
        let packed = packed_v32(&e);
        assert_eq!(packed[11 * 25 * 13], 8.);
        assert_eq!(packed[6 * 25 * 13], 0.);
        let mut bought = e.clone();
        bought.step(&Action::Buy(SHOP_VOUCHER_ROW)).unwrap();
        assert_eq!(row[10], bought.game.dollars as f32);
        assert!(market(&bought).is_empty());
        let after = packed_v32(&bought);
        assert!((after[balatro_env::preview_v3::WIDTH + 1] - row[7]).abs() < 1e-5);
        if key == "v_observatory" {
            e.set_consumables(&vec!["c_pluto".into(); 3]).unwrap();
            e.set_hand_levels(&[("High Card".into(), 50)]).unwrap();
            let r = market(&e)[0];
            println!("Observatory {r:?}");
            assert!(r[3] > 1.5);
        }
    }
}

#[test]
fn econ_tarot_price_precedes_use_and_storage_does_not_pay() {
    for key in ["c_hermit", "c_temperance"] {
        for cash in [7., 100.] {
            let mut e = shop(&["j_joker", "j_bull"], &["j_joker"], "bl_wall");
            e.game.dollars = cash;
            if cash > 50. {
                e.game.joker_meta[0].extra_value = 60.;
            }
            let c = &mut e.game.shop.as_mut().unwrap().jokers[0];
            c.center_key = key.into();
            c.cost = 3;
            let card = c.clone();
            let mut pack = e.clone();
            pack.game.state = State::PackOpen;
            // An Arcana hand can exhaust the stock. Cash needs no deal panel.
            pack.game.hand = pack.game.deck.cards.drain(..8).collect();
            pack.game.deck.cards.clear();
            pack.game.pack = Some(PackState {
                key: "p_arcana_normal_1".into(),
                kind: "Arcana",
                choices_left: 1,
                cards: vec![PackItem { card, seal: None }],
                hand_dealt: true,
                interrupt: State::Shop,
            });
            let mut use_c = e.clone();
            use_c.set_consumables(&[key.into()]).unwrap();
            for (mut env, action, verb) in [
                (e, Action::BuyAndUse(0), A_BUY_AND_USE),
                (pack, Action::PickPackCard(0, vec![]), A_PICK_PACK_CARD),
                (use_c, Action::UseConsumable(0, vec![]), A_USE_CONSUMABLE),
            ] {
                let rows = market(&env);
                assert!(!rows.iter().any(|r| r[0] == A_BUY as f32));
                let row = rows.iter().find(|r| r[0] == verb as f32).unwrap();
                if verb != A_USE_CONSUMABLE {
                    let packed = packed_v32(&env);
                    let start = if verb == A_PICK_PACK_CARD {
                        6 * 25 * 13
                    } else {
                        0
                    };
                    assert_eq!(packed[start], verb as f32);
                    assert_eq!(packed[start + 8], row[10]);
                }
                env.step(&action).unwrap();
                assert_eq!(row[10], env.game.dollars as f32);
                if cash > 50. {
                    assert_eq!(
                        env.game.dollars - cash + if verb == A_BUY_AND_USE { 3. } else { 0. },
                        if key == "c_hermit" { 20. } else { 50. }
                    );
                }
            }
        }
    }
}
