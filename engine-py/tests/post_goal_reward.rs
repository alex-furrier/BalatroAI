//! The "win, then depth" reward (the development log section 26): with `reward.post_goal_ante`
//! set and `endless` on, nothing but the win is paid up to the goal ante when the blind rewards are
//! zeroed, and after the win every boss at a NEW deepest ante pays once. Driven by the scripted,
//! level-boosted player of `goal.rs` / `endless_env.rs`, so the ante walk is deterministic.

use balatro_engine::game::State;
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore};

fn boost(e: &mut EnvCore) {
    let req = e.game.blind.as_ref().unwrap().chips;
    let b = if req.is_finite() { (16.0 * req).sqrt().max(1.0) } else { 1e150 };
    for h in HAND_TYPES {
        e.game.levels.debug_set_chips_mult(h, b * 4.0, b / 4.0);
    }
}

fn scripted(e: &mut EnvCore) -> Action {
    match e.game.state {
        State::BlindSelect => Action::SelectBlind,
        State::SelectingHand => {
            boost(e);
            let mut pos: Vec<usize> =
                (0..e.game.hand.len()).filter(|&i| e.game.hand[i].forced_selection).collect();
            for i in 0..e.game.hand.len() {
                if pos.len() >= 5.min(e.game.hand.len()) {
                    break;
                }
                if !pos.contains(&i) {
                    pos.push(i);
                }
            }
            pos.sort_unstable();
            Action::Play(pos)
        }
        State::RoundEval => Action::CashOut,
        State::Shop => Action::EndShop,
        s => panic!("unexpected state {s:?}"),
    }
}

fn win_then_depth(version: u8) -> EnvConfig {
    let mut cfg = EnvConfig::default().with_obs_version(version);
    cfg.endless = true;
    cfg.reward.blind_base = 0.0;
    cfg.reward.boss_extra = 0.0;
    cfg.reward.loss_frac_scale = 0.0;
    cfg.reward.win_bonus = 1.0;
    cfg.reward.post_goal_ante = 0.25;
    cfg
}

/// Plays with the scripted player until the ante passes `stop_after`; returns (ante before the
/// step, reward) of every step that paid anything.
fn paid_steps(e: &mut EnvCore, seed: &str, stop_after: i32) -> Vec<(i32, f64)> {
    e.reset(seed);
    let mut paid = Vec::new();
    let mut steps = 0;
    while !e.done && e.game.ante <= stop_after && steps < 4000 {
        let ante = e.game.ante;
        let a = scripted(e);
        let out = e.step(&a).unwrap();
        if out.reward != 0.0 {
            paid.push((ante, out.reward));
        }
        steps += 1;
    }
    paid
}

#[test]
fn nothing_before_the_win_then_the_win_then_one_payment_per_new_ante() {
    for version in [4u8, 5] {
        for ep in 0..6u64 {
            let mut e = EnvCore::new(win_then_depth(version));
            let paid = paid_steps(&mut e, &seed_from_int(91_000 + ep), 12);
            // antes 1..7 pay nothing; the ante-8 boss pays the win; antes 9..12 pay 0.25 each, once
            let want: Vec<(i32, f64)> = vec![(8, 1.0), (9, 0.25), (10, 0.25), (11, 0.25), (12, 0.25)];
            assert_eq!(paid, want, "v{version} ep {ep}");
            assert!(e.goal_reached);
            assert_eq!(e.post_goal_paid, 12);
        }
    }
}

#[test]
fn an_ante_cleared_twice_is_paid_once() {
    // Hieroglyph lowers the ante by one; the same boss ante is then cleared again.
    let mut e = EnvCore::new(win_then_depth(5));
    e.reset(&seed_from_int(92_001));
    let mut total_at = std::collections::BTreeMap::<i32, f64>::new();
    let mut lowered = false;
    let mut steps = 0;
    while !e.done && e.game.ante <= 11 && steps < 4000 {
        if !lowered && e.game.ante == 10 && e.game.state == State::BlindSelect && e.goal_reached {
            // what the voucher does to the run: one ante back, the env's bookkeeping untouched
            e.game.ante -= 1;
            lowered = true;
        }
        let ante = e.game.ante;
        let a = scripted(&mut e);
        let out = e.step(&a).unwrap();
        if out.reward != 0.0 {
            *total_at.entry(ante).or_insert(0.0) += out.reward;
        }
        steps += 1;
    }
    assert!(lowered, "the run never reached ante 10");
    assert_eq!(total_at.get(&8), Some(&1.0));
    assert_eq!(total_at.get(&9), Some(&0.25), "ante 9 was cleared twice and must be paid once");
    assert_eq!(total_at.get(&10), Some(&0.25));
}

fn dense_env(goal: i32) -> EnvCore {
    let mut cfg = win_then_depth(5);
    cfg.goal_ante = Some(goal);
    cfg.reward.blind_base = 1.0;
    cfg.reward.boss_extra = 2.0;
    cfg.reward.loss_frac_scale = 1.0;
    let mut e = EnvCore::new(cfg);
    e.reset("DENSE");
    e
}

// From BlindSelect through the clear, leaving the shop open for a voucher purchase.
fn clear(e: &mut EnvCore) -> f64 {
    e.step(&Action::SelectBlind).unwrap();
    let play = scripted(e);
    let out = e.step(&play).unwrap();
    assert!(out.blind_cleared);
    e.step(&Action::CashOut).unwrap();
    out.reward
}

fn rollback(e: &mut EnvCore) {
    use balatro_env::spec::SHOP_VOUCHER_ROW;
    let ante = e.game.ante;
    e.game.dollars = 30.0;
    e.game.voucher = "v_hieroglyph".into();
    let shop = e.game.shop.as_mut().unwrap();
    shop.voucher.as_mut().unwrap().center_key = e.game.voucher.clone();
    e.step(&Action::Buy(SHOP_VOUCHER_ROW)).unwrap();
    assert_eq!(e.game.ante, ante - 1);
    e.step(&Action::EndShop).unwrap();
}

fn first_ante(e: &mut EnvCore) {
    for _ in 0..2 {
        assert_eq!(clear(e), 0.5);
        e.step(&Action::EndShop).unwrap();
    }
    assert_eq!(clear(e), 1.5);
}

#[test]
fn hieroglyph_replays_clear_without_dense_reward_then_progress_resumes() {
    let mut e = dense_env(2);
    first_ante(&mut e);
    rollback(&mut e);
    for expected in [0.0, 0.0, 0.0, 1.0, 1.0, 4.0] {
        assert_eq!(clear(&mut e), expected);
        e.step(&Action::EndShop).unwrap();
    }
    e.reset("DENSE");
    first_ante(&mut e);
}

#[test]
fn rollback_reward_does_not_drift_across_determinizations() {
    let mut e = dense_env(2);
    first_ante(&mut e);
    rollback(&mut e);
    for seed in 0..64 {
        let mut w = balatro_env::whatif::world(&e, seed);
        assert_eq!(clear(&mut w), 0.0, "world {seed}");
    }
}

#[test]
fn post_goal_pays_only_depth() {
    let mut cfg = win_then_depth(5);
    cfg.reward.blind_base = 1.0;
    cfg.reward.boss_extra = 2.0;
    let mut e = EnvCore::new(cfg);
    let paid = paid_steps(&mut e, "DENSE", 9);
    assert_eq!(&paid[21..], [(8, 1.0), (8, 1.0), (8, 4.0), (9, 0.25)]);
}

fn lose(e: &mut EnvCore) -> f64 {
    e.step(&Action::SelectBlind).unwrap();
    for h in HAND_TYPES {
        e.game.levels.debug_set_chips_mult(h, 1.0, 1.0);
    }
    loop {
        let out = e.step(&Action::Play(vec![0])).unwrap();
        if out.terminated {
            assert_eq!(e.game.state, State::GameOver);
            assert!(e.game.chips > 0.0);
            return out.reward;
        }
    }
}

#[test]
fn loss_credit_requires_new_in_goal_progress() {
    let mut e = dense_env(2);
    first_ante(&mut e);
    let mut fresh = e.clone();
    fresh.step(&Action::EndShop).unwrap();
    assert!(lose(&mut fresh) > 0.0);
    rollback(&mut e);
    assert_eq!(lose(&mut e), 0.0);
}

#[test]
fn ante_zero_is_below_the_first_paid_blind() {
    let mut e = dense_env(2);
    assert_eq!(clear(&mut e), 0.5);
    rollback(&mut e);
    assert_eq!(e.game.ante, 0);
    assert_eq!(lose(&mut e), 0.0);
}

#[test]
fn no_post_goal_loss_credit() {
    let mut e = dense_env(1);
    paid_steps(&mut e, "DENSE", 1);
    e.step(&Action::CashOut).unwrap();
    e.step(&Action::EndShop).unwrap();
    assert_eq!(lose(&mut e), 0.0);
}

#[test]
fn explicit_zero_depth_matches_the_default() {
    for ep in 0..4u64 {
        let seed = seed_from_int(93_000 + ep);
        let mut plain_cfg = EnvConfig::default().with_obs_version(5);
        plain_cfg.endless = true;
        let mut a = EnvCore::new(plain_cfg.clone());
        let mut b = EnvCore::new(plain_cfg);
        b.config.reward.post_goal_ante = 0.0;
        let pa = paid_steps(&mut a, &seed, 11);
        let pb = paid_steps(&mut b, &seed, 11);
        assert_eq!(pa.len(), pb.len());
        assert!(pa.iter().zip(&pb).all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits()));
        assert_eq!(a.post_goal_paid, 0);
    }
}

#[test]
fn a_loss_before_the_win_pays_nothing() {
    // no level boost: the scripted player's five-card play dies early; with the blind rewards and
    // the loss credit zeroed the whole episode must sum to exactly 0
    let mut e = EnvCore::new(win_then_depth(5));
    e.reset(&seed_from_int(94_000));
    let mut total = 0.0;
    let mut steps = 0;
    while !e.done && steps < 4000 {
        let a = match e.game.state {
            State::BlindSelect => Action::SelectBlind,
            State::SelectingHand => Action::Play(vec![0]),
            State::RoundEval => Action::CashOut,
            State::Shop => Action::EndShop,
            s => panic!("unexpected state {s:?}"),
        };
        total += e.step(&a).unwrap().reward;
        steps += 1;
    }
    assert!(e.done && !e.goal_reached, "a one-card player should lose before ante 8");
    assert_eq!(total, 0.0);
}
