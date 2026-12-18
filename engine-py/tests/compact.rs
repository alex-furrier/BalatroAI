#![cfg(feature = "tier-c")]
use balatro_engine::{
    compact::{self, Encoder},
    game::State,
    preview::{SUBSETS, Transition},
    solver,
};
use balatro_env::{
    core::{Action, EnvConfig, EnvCore, UnlockMode},
    history,
    packed::{OBS_F, OBS_I},
    spec::*,
    vecenv::{OutBufs, VecCore},
};
use std::time::{Duration, Instant};

#[test]
fn exceptions_capacity_and_last_row() {
    let mut encoder = Encoder::default();
    for i in 0..1300 {
        encoder.push(
            i,
            &Transition {
                cash: Some(-(i as f64)),
                activations_valid: true,
                ..Default::default()
            },
            1023,
        );
    }
    let bytes = encoder.finish(65536).unwrap();
    let mut n = 0;
    compact::decode(&bytes, |i, row| {
        assert_eq!(i, n);
        assert_eq!(row[1], 1023.);
        assert_eq!(row[6].to_bits(), (-(i as f32)).to_bits());
        n += 1;
    })
    .unwrap();
    assert_eq!(n, 1300);
    assert!(compact::decode(&bytes[..bytes.len() - 1], |_, _| {}).is_err());
    let mut encoder = Encoder::default();
    encoder.push(
        1299,
        &Transition {
            cash: Some(-0.),
            ..Default::default()
        },
        0,
    );
    assert!(encoder.finish(1).is_err());
}

#[test]
fn maximal_board_all_rows_and_vector_parity() {
    for version in [4, 5] {
        for auto in [false, true] {
            let mut cfg = EnvConfig::default().with_obs_version(version);
            cfg.auto_card_order = auto;
            let mut vector = VecCore::new(2, cfg, Some(2)).unwrap();
            let mut out = OutBufs::new(2);
            vector.reset_arrays(&["COMPACT1".into(), "COMPACT2".into()], &out.ptrs());
            for (i, s) in vector.slots.iter().enumerate() {
                assert_eq!(out.transition[i], s.core.obs().transition);
            }
            let e = &mut vector.slots[0].core;
            e.step(&Action::SelectBlind).unwrap();
            while e.game.hand.len() < 10 {
                e.game.hand.push(e.game.deck.cards.pop().unwrap());
            }
            for key in [
                "j_square",
                "j_ride_the_bus",
                "j_green_joker",
                "j_trading",
                "j_vagabond",
                "j_campfire",
                "j_dna",
                "j_square",
                "j_green_joker",
                "j_trading",
            ] {
                e.game.debug_add_joker(key, None);
            }
            for _ in 0..MAX_CONS_R5 {
                e.game.debug_add_consumable("c_fool");
            }
            assert_eq!(e.game.jokers.len(), 10);
            let mut previews = Vec::new();
            if auto {
                e.game.preview_subsets_best_order_into(&mut previews);
            } else {
                e.game.preview_subsets_into(&mut previews);
            }
            let masks = e.obs_masks();
            let mut dense = vec![[0.; 71]; compact::ROWS];
            for (i, s) in SUBSETS.iter().enumerate() {
                let p = &previews[i];
                if p.valid && masks.build.allows(i) {
                    dense[i] = compact::project(&p.transition, p.scoring_mask);
                }
                dense[N_SUB + i] =
                    compact::project(&e.game.preview_discard_transition(&s.to_vec()), 0);
            }
            for (joker, start, count) in [
                (true, 2 * N_SUB, MAX_JOKERS),
                (false, 2 * N_SUB + MAX_JOKERS, MAX_CONS_R5),
            ] {
                for i in 0..count {
                    if if joker {
                        masks.joker_sell_at(i)
                    } else {
                        masks.consumable_sell_at(i)
                    } {
                        dense[start + i] =
                            compact::project(&e.game.preview_sale_transition(joker, i), 0);
                    }
                }
            }
            let bytes = e.obs().transition;
            let (_, payload) = history::decode(&bytes).unwrap();
            let mut decoded = vec![[0.; 71]; compact::ROWS];
            compact::decode(payload, |i, row| decoded[i] = row).unwrap();
            for (i, row) in dense.iter().enumerate() {
                assert_eq!(
                    row.map(f32::to_bits),
                    decoded[i].map(f32::to_bits),
                    "{version} {auto} row {i}"
                );
            }
            println!(
                "maximal v{version} auto={auto} payload={} bytes",
                bytes.len()
            );
            assert!(history::encode(e, None, Encoder::default(), 1).is_err());
        }
    }
}

#[test]
fn trajectory_storage_budget() {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.stake = 8;
    cfg.auto_card_order = true;
    cfg.auto_order = true;
    cfg.unlock_mode = UnlockMode::Random;
    let mut e = EnvCore::new(cfg);
    let mut f = vec![0.; OBS_F];
    let mut ids = vec![0; OBS_I];
    let mut elapsed = Duration::ZERO;
    let mut offsets = vec![0u32];
    let mut payload = Vec::new();
    let mut max = 0;
    let mut hands = 0;
    let mut odds_ns = Vec::new();
    let mut encode_ns = Vec::new();
    let mut tempo_ns = Vec::new();
    let mut available = 0;
    let episodes = if cfg!(debug_assertions) { 8 } else { 384 };
    for seed in 0..episodes {
        e.reset(&format!("TC{seed:06}"));
        while !e.done {
            let start = Instant::now();
            let lane = e.obs_into(&mut f, &mut ids);
            elapsed += start.elapsed();
            if e.game.state == State::SelectingHand {
                let start = Instant::now();
                let odds = std::hint::black_box(history::completion_odds(&e));
                odds_ns.push(start.elapsed().as_nanos());
                available += usize::from(odds.is_some());
                let facts = history::decode(&lane).unwrap().0;
                let row = (facts.tempo[3] as usize).checked_sub(1);
                let start = Instant::now();
                let tempo = balatro_env::tempo::vector(&e, &facts.bosses_used, row);
                tempo_ns.push(start.elapsed().as_nanos());
                assert_eq!(tempo, facts.tempo);
                let start = Instant::now();
                let encoded =
                    history::encode(&e, row, Encoder::default(), history::MAX_BYTES).unwrap();
                encode_ns.push(start.elapsed().as_nanos());
                assert_eq!(history::decode(&encoded).unwrap().0.completion, odds);
            }
            max = max.max(lane.len());
            payload.extend(lane);
            offsets.push(u32::try_from(payload.len()).unwrap());
            let action = match e.game.state {
                State::BlindSelect => Action::SelectBlind,
                State::RoundEval => Action::CashOut,
                State::SelectingHand => {
                    hands += 1;
                    let (p, _) = solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
                    let a = Action::Play(p);
                    if e.validate(&a).is_ok() {
                        a
                    } else {
                        e.legal_actions()
                            .into_iter()
                            .find(|a| matches!(a, Action::Play(_)))
                            .unwrap()
                    }
                }
                State::Shop => e
                    .legal_actions()
                    .into_iter()
                    .find(|a| matches!(a, Action::Buy(_)))
                    .unwrap_or(Action::EndShop),
                _ => e.legal_actions()[0].clone(),
            };
            e.step(&action).unwrap();
        }
    }
    let payload = payload.into_boxed_slice();
    let offsets = offsets.into_boxed_slice();
    let n = offsets.len() - 1;
    let stored = std::mem::size_of_val(&*payload) + std::mem::size_of_val(&*offsets);
    println!(
        "{episodes} games {n} decisions {hands} hands {} payload + {} offsets = {stored} bytes, mean {:.4}, max {} including offset, obs_into {:.3} us/state",
        payload.len(),
        offsets.len() * 4,
        stored as f64 / n as f64,
        max + 4,
        elapsed.as_secs_f64() * 1e6 / n as f64
    );
    odds_ns.sort_unstable();
    encode_ns.sort_unstable();
    tempo_ns.sort_unstable();
    println!("boss tempo median {} ns/hand state", tempo_ns[hands / 2]);
    println!(
        "completion median {} ns/hand state, with history and empty actions {} ns, {available}/{hands} available",
        odds_ns[hands / 2],
        encode_ns[hands / 2]
    );
    assert!(hands > 0 && stored <= 1024 * n);
}
