#![cfg(feature = "tier-c")]
use balatro_engine::{
    card::{Card, Enhancement, Suit::*},
    completion::{SUITS, odds},
    hand_eval::{EvalContext, HAND_TYPES, HandType::*, evaluate_poker_hand},
};

// Independent oracle: enumerate physical draw combinations, then every
// one-to-five-card play. Use the engine's reference (not fast) evaluator.
fn check(hand: &[Card], deck: &[Card], k: usize, ctx: EvalContext) {
    let mut hits = [0; 16];
    let mut total = 0;
    for draw in 0usize..1 << deck.len() {
        if draw.count_ones() as usize != k {
            continue;
        }
        total += 1;
        let mut pool = hand.to_vec();
        for (i, card) in deck.iter().enumerate() {
            if draw & (1 << i) != 0 {
                pool.push(card.clone());
            }
        }
        let mut made = [false; 16];
        for mask in 1usize..1 << pool.len() {
            if mask.count_ones() > 5 {
                continue;
            }
            let play: Vec<_> = pool
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, c)| c.clone())
                .collect();
            let result = evaluate_poker_hand(&play, ctx);
            for h in HAND_TYPES {
                made[h.index()] |= result.contains(h);
            }
            for (s, suit) in SUITS.iter().enumerate() {
                made[12 + s] |= play
                    .iter()
                    .filter(|c| c.is_suit_flush_calc(*suit, ctx.smeared))
                    .count()
                    >= 5 - usize::from(ctx.four_fingers);
            }
        }
        for i in 0..16 {
            hits[i] += i32::from(made[i]);
        }
    }
    let p = odds(hand, deck, k, ctx);
    for i in 0..16 {
        let want = hits[i] as f64 / total as f64;
        assert!(
            (p[i] as f64 - want).abs() < 1e-6,
            "field {i} {ctx:?} k={k}: {} vs {want}",
            p[i]
        );
    }
    let mut twin = deck.to_vec();
    twin.reverse();
    assert_eq!(
        p.map(f32::to_bits),
        odds(hand, &twin, k, ctx).map(f32::to_bits)
    );
}

#[test]
fn physical_draws_and_every_subset() {
    let mut wild = Card::new(4, Hearts);
    wild.enhancement = Enhancement::Wild;
    let mut debuffed = wild.clone();
    debuffed.debuff = true;
    let mut stone = Card::new(4, Spades);
    stone.enhancement = Enhancement::Stone;
    let s = Card::new(4, Spades);
    let a = Card::new(14, Spades);
    let cases = [
        (
            vec![a.clone(), Card::new(2, Spades), wild.clone(), stone.clone()],
            vec![
                Card::new(3, Clubs),
                Card::new(3, Spades),
                Card::new(5, Spades),
                Card::new(7, Diamonds),
                stone.clone(),
            ],
        ),
        (
            vec![s.clone(), s.clone(), wild.clone(), a.clone()],
            vec![s.clone(), s.clone(), a.clone(), debuffed, stone],
        ),
        (
            vec![
                Card::new(10, Hearts),
                Card::new(11, Hearts),
                Card::new(12, Diamonds),
                Card::new(13, Hearts),
            ],
            vec![
                a.clone(),
                Card::new(14, Hearts),
                Card::new(9, Clubs),
                Card::new(8, Hearts),
            ],
        ),
        (
            vec![wild.clone(); 3],
            vec![wild.clone(), wild.clone(), a.clone(), a.clone()],
        ),
    ];
    for flags in 0..8 {
        let ctx = EvalContext {
            four_fingers: flags & 1 != 0,
            shortcut: flags & 2 != 0,
            smeared: flags & 4 != 0,
        };
        for (hand, deck) in &cases {
            for k in 0..=2 {
                check(hand, deck, k, ctx);
            }
        }
    }
    let ctx = EvalContext::default();
    check(&[], &[], 0, ctx);
    check(&[wild], &[a.clone()], 1, ctx);
    let hand = [s.clone(), s.clone(), s.clone(), a.clone(), a];
    check(&hand, &[], 0, ctx);
    let p = odds(&hand, &[], 0, ctx);
    assert_eq!(p[FlushHouse.index()], 1.);
    assert_eq!(p[FlushFive.index()], 0.);
    let p = odds(&hand, &[s.clone(), s, Card::new(2, Diamonds)], 2, ctx);
    assert_eq!(p[FiveOfAKind.index()], 1. / 3.);
    assert_eq!(p[FlushFive.index()], 1. / 3.);
}
