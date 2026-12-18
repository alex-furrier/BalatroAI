use balatro_engine::card::{Card, Suit};
use balatro_engine::game::Game;
use balatro_engine::preview::{PlayPreview, PreviewMode};

#[cfg(feature = "tier-c")]
fn roundtrip(g: &Game) {
    use balatro_engine::{compact, preview::SUBSETS};
    let mut expected = vec![[0.; 71]; compact::ROWS];
    let mut encoder = compact::Encoder::default();
    for (i, (s, p)) in SUBSETS.iter().zip(g.preview_subsets()).enumerate() {
        if p.valid {
            expected[i] = compact::project(&p.transition, p.scoring_mask);
            encoder.push(i, &p.transition, p.scoring_mask);
        }
        let t = g.preview_discard_transition(&s.to_vec());
        expected[i + SUBSETS.len()] = compact::project(&t, 0);
        encoder.push(i + SUBSETS.len(), &t, 0);
    }
    for (joker, start, count) in [
        (true, 1274, g.jokers.len()),
        (false, 1284, g.consumables.len()),
    ] {
        for i in 0..count {
            let t = g.preview_sale_transition(joker, i);
            expected[start + i] = compact::project(&t, 0);
            encoder.push(start + i, &t, 0);
        }
    }
    let bytes = encoder.finish(65536).unwrap();
    let mut decoded = vec![[0.; 71]; compact::ROWS];
    compact::decode(&bytes, |i, row| decoded[i] = row).unwrap();
    for (i, (got, want)) in decoded.iter().zip(expected).enumerate() {
        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "row {i}");
    }
}

fn fixture(keys: &[&str], ranks: &[i32]) -> Game {
    let mut g = Game::new_run("TIERCPU");
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 1e12;
    for key in keys {
        g.debug_add_joker(key, None);
    }
    g.hand = ranks
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let mut c = Card::new(
                r,
                [Suit::Hearts, Suit::Clubs, Suit::Spades, Suit::Diamonds][i % 4],
            );
            c.sort_id = i as u64 + 1;
            c.unique_val = 1. - c.sort_id as f64 / 1603301.;
            c
        })
        .collect();
    g
}

// Equality before log scaling implies equality of all twelve legacy sub_play columns.
fn legacy(p: PlayPreview, n: usize) -> [f64; 12] {
    [
        p.valid as u8 as f64,
        p.hand.index() as f64,
        p.score,
        p.chips,
        p.mult,
        p.dollars - p.tooth_cost,
        p.scoring_mask.count_ones() as f64,
        n as f64,
        p.clears_blind as u8 as f64,
        p.debuffed_hand as u8 as f64,
        p.luck_dependent as u8 as f64,
        p.ox_zeroes_dollars as u8 as f64,
    ]
}

fn size(g: &Game) -> i32 {
    (g.hand.len() + g.deck.cards.len() + g.discard_pile.len()) as i32
}

#[test]
fn matched_legacy_rows_different_real_changes() {
    for key in [
        "j_square",
        "j_ride_the_bus",
        "j_trousers",
        "j_green_joker",
        "j_vagabond",
        "j_dna",
        "j_trading",
    ] {
        let n = match key {
            "j_square" | "j_trousers" => 4,
            _ => 1,
        };
        let pos: Vec<_> = (0..n).collect();
        let mut rows = Vec::new();
        let mut changes = Vec::new();
        for second in [false, true] {
            let mut g = fixture(&[key], &[10, 10, 3, 3, 5]);
            let discard = key == "j_trading";
            match key {
                "j_square" => {
                    g.jokers[0].debuff = second;
                    if second {
                        g.hand[0].perma_bonus = 4.;
                    }
                }
                "j_ride_the_bus" => {
                    if second {
                        g.hand[0].id = 13;
                        g.hand[0].enhancement = balatro_engine::card::Enhancement::Mult;
                    } else {
                        g.jokers[0].mult = 3.;
                    }
                }
                "j_trousers" => {
                    g.jokers[0].debuff = second;
                    if second {
                        g.levels.debug_set_chips_mult(
                            balatro_engine::hand_eval::HandType::TwoPair,
                            20.,
                            4.,
                        );
                    }
                }
                "j_green_joker" => {
                    g.jokers[0].debuff = second;
                    if second {
                        g.levels.debug_set_chips_mult(
                            balatro_engine::hand_eval::HandType::HighCard,
                            5.,
                            2.,
                        );
                    }
                }
                "j_vagabond" => g.dollars = if second { 5. } else { 4. },
                "j_dna" => g.hands_played_this_round = second as u32,
                "j_trading" => g.discards_used = second as u32,
                _ => unreachable!(),
            }
            // Discard has only the corresponding *play* row in the old layout.
            let p = g.preview_play(&pos, PreviewMode::LuckFree);
            assert!(p.valid);
            rows.push(legacy(p, n));
            #[cfg(feature = "tier-c")]
            let t = if discard {
                g.preview_discard_transition(&pos)
            } else {
                p.transition
            };
            #[cfg(feature = "tier-c")]
            roundtrip(&g);
            let j = g.jokers[0];
            let cash = g.dollars;
            let slots = g.consumables.len() as i32;
            let cards = size(&g);
            if discard {
                g.discard(pos.clone());
            } else {
                g.play(pos.clone());
            }
            let delta = [
                g.jokers[0].chips - j.chips,
                g.jokers[0].mult - j.mult,
                g.dollars - cash,
                (g.consumables.len() as i32 - slots) as f64,
                (size(&g) - cards) as f64,
            ];
            changes.push(delta);
            #[cfg(feature = "tier-c")]
            {
                assert!(t.counters[0].valid);
                assert_eq!(t.counters[0].reset, key == "j_ride_the_bus" && second);
                assert_eq!(
                    [
                        t.counters[0].chips,
                        t.counters[0].mult,
                        t.cash.unwrap(),
                        t.consumables.unwrap() as f64,
                        t.cards.unwrap() as f64
                    ],
                    delta,
                    "{key}"
                );
            }
        }
        assert_eq!(rows[0], rows[1], "{key}");
        assert_ne!(changes[0], changes[1], "{key}");
        println!("{key} score={} changes={changes:?}", rows[0][2]);
    }
}

#[test]
#[ignore = "compare the same public eight-card state with and without --features tier-c"]
fn bench_preview() {
    let g = fixture(
        &[
            "j_square",
            "j_ride_the_bus",
            "j_green_joker",
            "j_trading",
            "j_vagabond",
        ],
        &[13, 13, 10, 10, 7, 6, 3, 2],
    );
    let mut buf = Vec::new();
    for _ in 0..40 {
        g.preview_subsets_best_order_into(&mut buf);
    }
    assert_eq!(buf.iter().filter(|p| p.valid).count(), 218);
    for _ in 0..7 {
        let start = std::time::Instant::now();
        for _ in 0..200 {
            g.preview_subsets_best_order_into(&mut buf);
            std::hint::black_box(&buf);
        }
        println!(
            "preview us/state {:.3}",
            start.elapsed().as_secs_f64() * 5000.
        );
    }
}

#[cfg(feature = "tier-c")]
mod matrix {
    use super::*;
    use balatro_engine::card::{Enhancement, Seal};
    use balatro_engine::game::BlindKind;
    use balatro_engine::preview::Transition;
    use balatro_engine::scoring::BossState;

    fn check(mut g: Game, n: usize, discard: bool) -> Transition {
        let pos: Vec<_> = (0..n).collect();
        roundtrip(&g);
        let before = g.jokers.clone();
        let cash = g.dollars;
        let slots = g.consumables.len() as i32;
        let cards = size(&g);
        let t = if discard {
            let t = g.preview_discard_transition(&pos);
            g.discard(pos);
            t
        } else {
            let p = g.preview_play(&pos, PreviewMode::LuckFree);
            assert!(p.valid && p.transition.activations_valid);
            let r = g.play(pos);
            let t = p.transition;
            assert_eq!([t.played, t.faces, t.held], r.passes);
            assert_eq!(
                (p.score, p.chips, p.mult, p.scoring_mask),
                (r.score, r.chips, r.mult, r.scoring_mask as u32)
            );
            p.transition
        };
        for (i, (a, b)) in before.iter().zip(&g.jokers).enumerate() {
            let c = t.counters[i];
            assert!(c.valid);
            assert_eq!(
                [c.chips, c.mult, c.x_mult, c.extra],
                [
                    b.chips - a.chips,
                    b.mult - a.mult,
                    b.x_mult - a.x_mult,
                    b.extra - a.extra
                ],
                "{}",
                a.kind.key()
            );
        }
        assert_eq!(t.cash, Some(g.dollars - cash));
        assert_eq!(t.consumables, Some(g.consumables.len() as i32 - slots));
        assert_eq!(t.cards, Some(size(&g) - cards));
        t
    }

    #[test]
    fn play_discard_and_copies() {
        let mut count = 0;
        for off in [false, true] {
            for keys in [
                vec![],
                vec!["j_blueprint"],
                vec!["j_blueprint", "j_brainstorm"],
                vec!["j_brainstorm", "j_blueprint"],
            ] {
                for (key, ranks, n, discard) in [
                    ("j_square", [9, 9, 3, 4, 6], 3, false),
                    ("j_square", [9, 9, 3, 4, 6], 4, false),
                    ("j_square", [9, 9, 3, 4, 6], 5, false),
                    ("j_ride_the_bus", [13, 3, 5, 6, 7], 1, false),
                    ("j_ride_the_bus", [9, 9, 13, 6, 7], 3, false),
                    ("j_ride_the_bus", [9, 9, 3, 6, 7], 2, false),
                    ("j_trousers", [9, 9, 3, 3, 7], 4, false),
                    ("j_trousers", [9, 9, 3, 3, 3], 5, false),
                    ("j_trousers", [9, 9, 3, 6, 7], 2, false),
                    ("j_green_joker", [9, 9, 3, 6, 7], 2, false),
                    ("j_green_joker", [9, 9, 3, 6, 7], 2, true),
                    ("j_dna", [9, 9, 3, 6, 7], 1, false),
                    ("j_dna", [9, 9, 3, 6, 7], 2, false),
                    ("j_trading", [9, 9, 3, 6, 7], 1, true),
                    ("j_trading", [9, 9, 3, 6, 7], 2, true),
                ] {
                    let mut board = keys.clone();
                    board.push(key);
                    let mut g = fixture(&board, &ranks);
                    let i = keys.len();
                    g.jokers[i].debuff = off;
                    if matches!(key, "j_green_joker" | "j_ride_the_bus") {
                        g.jokers[i].mult = 3.;
                    }
                    let t = check(g, n, discard);
                    let c = t.counters[i];
                    assert_eq!(c.reset, !off && key == "j_ride_the_bus" && n == 1);
                    if !off && keys.is_empty() {
                        match key {
                            "j_square" => assert_eq!(c.chips, if n == 4 { 4. } else { 0. }),
                            "j_ride_the_bus" => assert_eq!(c.mult, if n == 1 { -3. } else { 1. }),
                            "j_trousers" => assert_eq!(c.mult, if n >= 4 { 2. } else { 0. }),
                            "j_green_joker" => assert_eq!(c.mult, if discard { -1. } else { 1. }),
                            "j_dna" => assert_eq!(t.cards, Some(i32::from(n == 1))),
                            "j_trading" => {
                                assert_eq!(t.cards, Some(-i32::from(n == 1)));
                                assert_eq!(t.cash, Some(if n == 1 { 3. } else { 0. }));
                            }
                            _ => unreachable!(),
                        }
                    }
                    count += 1;
                }
            }
        }
        assert_eq!(count, 120);
        assert_eq!(
            check(fixture(&["j_green_joker"], &[3, 2]), 1, true).counters[0].mult,
            0.
        );
    }

    #[test]
    fn live_copy_chains_and_independent_masks() {
        for key in ["j_dna", "j_hanging_chad", "j_vagabond"] {
            for off in [false, true] {
                // Brainstorm -> Blueprint -> target, not the two-copier cycle.
                let mut g = fixture(&["j_blueprint", key, "j_brainstorm"], &[13, 6]);
                g.jokers[1].debuff = off;
                let t = check(g, 1, false);
                if !off {
                    match key {
                        "j_dna" => assert_eq!(t.cards, Some(3)),
                        "j_hanging_chad" => assert_eq!(t.played, 7),
                        _ => assert_eq!(t.consumables, Some(2)),
                    }
                }
            }
        }
        let mut g = fixture(&["j_green_joker"], &[13, 6]);
        g.hand[0].enhancement = Enhancement::Glass;
        roundtrip(&g);
        let t = g.preview_play(&[0], PreviewMode::LuckFree).transition;
        assert_eq!(t.cards, None);
        assert_eq!(t.cash, Some(0.));
        assert!(t.activations_valid && t.counters[0].valid);
        g.hand[0].enhancement = Enhancement::Lucky;
        roundtrip(&g);
        assert_eq!(
            g.preview_play(&[0], PreviewMode::LuckFree).transition,
            Transition::default()
        );
        g.hand[0].enhancement = Enhancement::None;
        g.blind.as_mut().unwrap().boss = Some(BossState::new("bl_hook"));
        roundtrip(&g);
        assert_eq!(
            g.preview_play(&[0], PreviewMode::LuckFree).transition,
            Transition::default()
        );
    }

    #[test]
    fn capacity_and_trigger_cash() {
        for cash in [0., 4., 5.] {
            for free in 0..=2 {
                for off in [false, true] {
                    for copy in [false, true] {
                        let mut g = fixture(
                            if copy {
                                &["j_blueprint", "j_vagabond"]
                            } else {
                                &["j_vagabond"]
                            },
                            &[8, 9],
                        );
                        g.dollars = cash;
                        g.jokers.last_mut().unwrap().debuff = off;
                        for _ in free..2 {
                            g.debug_add_consumable("c_fool");
                        }
                        let t = check(g, 1, false);
                        if !copy {
                            assert_eq!(
                                t.consumables,
                                Some(i32::from(!off && cash <= 4. && free > 0))
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn boss_resets_and_sales() {
        for boss in ["bl_plant", "bl_eye", "bl_needle", "bl_final_bell"] {
            for clear in [false, true] {
                for off in [false, true] {
                    let mut g = fixture(&["j_campfire", "j_ride_the_bus"], &[13, 4, 5]);
                    let b = g.blind.as_mut().unwrap();
                    b.kind = BlindKind::Boss;
                    b.boss = Some(BossState::new(boss));
                    if clear {
                        b.chips = 1.;
                    }
                    match boss {
                        "bl_plant" => g.hand[0].debuff = true,
                        "bl_eye" => b.boss.as_mut().unwrap().eye_hands.fill(true),
                        "bl_needle" => g.hands_left = 1,
                        _ => {
                            g.hand[0].forced_selection = true;
                            assert!(!g.preview_play(&[1], PreviewMode::LuckFree).valid);
                        }
                    }
                    g.jokers[0].x_mult = 2.;
                    g.jokers[0].debuff = off;
                    let t = check(g, 1, false);
                    assert_eq!(
                        t.counters[0].reset,
                        (clear || boss == "bl_needle") && boss != "bl_eye" && !off
                    );
                    assert_eq!(t.counters[1].reset, !matches!(boss, "bl_eye" | "bl_plant"));
                }
            }
        }
        for joker in [true, false] {
            for off in [true, false] {
                let mut g = fixture(&["j_campfire", "j_square"], &[7, 9]);
                g.jokers[0].debuff = off;
                g.debug_add_consumable("c_fool");
                let before = g.jokers[0].x_mult;
                let d = g.dollars;
                let t = g.preview_sale_transition(joker, joker as usize);
                roundtrip(&g);
                assert!(if joker {
                    g.sell_joker(1)
                } else {
                    g.sell_consumable(0)
                });
                assert_eq!(t.cash, Some(g.dollars - d));
                assert_eq!(t.counters[0].x_mult, g.jokers[0].x_mult - before);
                assert_eq!(t.counters[0].x_mult, if off { 0. } else { 0.25 });
            }
        }
    }

    #[test]
    fn hidden_twins_and_passes() {
        let mut g = fixture(&["j_hanging_chad", "j_sock_and_buskin", "j_mime"], &[13, 7]);
        g.hand[0].seal = Some(Seal::Red);
        g.hand[1].seal = Some(Seal::Red);
        g.hand[1].enhancement = Enhancement::Steel;
        let t = check(g.clone(), 1, false);
        assert_eq!((t.played, t.faces, t.held), (5, 5, 3));
        g.deck.cards.reverse();
        assert_eq!(g.preview_play(&[0], PreviewMode::LuckFree).transition, t);
        g.hand[0].id = 10;
        assert_ne!(g.preview_play(&[0], PreviewMode::LuckFree).transition, t);
        g.discards_left = 0;
        assert_eq!(g.preview_discard_transition(&[0]), Transition::default());
        for mode in 0..3 {
            let mut x = fixture(&["j_blueprint", "j_ride_the_bus"], &[13, 5]);
            match mode {
                0 => x.hand[0].face_down = true,
                1 => x.hand[0].enhancement = Enhancement::Stone,
                _ => x.blind.as_mut().unwrap().boss = Some(BossState::new("bl_final_acorn")),
            }
            for _ in 0..2 {
                for pos in [0, 1] {
                    assert_eq!(
                        x.preview_play(&[pos], PreviewMode::LuckFree).transition,
                        Transition::default()
                    );
                    assert_eq!(x.preview_discard_transition(&[pos]), Transition::default());
                }
                if mode == 2 {
                    x.jokers.swap(0, 1);
                } else {
                    x.hand[0].id = 2;
                }
            }
        }
    }
}
