//! Offline, fully specified hypothetical seating, not a purchase policy or a draw model.
#![cfg(feature = "tier-c")]
use balatro_engine::card::{Card, Enhancement, Seal, Suit};
use balatro_engine::game::Game;
use balatro_engine::jokers::Joker;
use balatro_engine::preview::PreviewMode;
use std::hint::black_box;
use std::time::Instant;

const OFFERS: [&str; 4] = [
    "j_photograph",
    "j_sock_and_buskin",
    "j_hanging_chad",
    "j_blueprint",
];

// Same cash, blind, levels and occupied board on every scenario. Insert at seat 0,
// immediately left of Chad. No draws, actual shop contents, or ordering solver.
fn scenarios() -> [(Game, usize); 6] {
    [
        (&[10, 7][..], 1),
        (&[13, 7], 1),
        (&[13, 7], 1),
        (&[10, 13, 10, 13, 7], 4),
        (&[13, 10, 13, 10, 7], 4),
        (&[9, 9, 13], 2),
    ]
    .into_iter()
    .enumerate()
    .map(|(s, (ranks, n))| {
        let mut g = Game::new_run("PUBLIC");
        g.select_blind();
        g.blind.as_mut().unwrap().chips = 1e12;
        g.debug_add_joker("j_hanging_chad", None);
        g.hand = ranks
            .iter()
            .enumerate()
            .map(|(i, &rank)| {
                let mut c = Card::new(
                    rank,
                    [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][i % 4],
                );
                c.sort_id = i as u64 + 1;
                c.unique_val = 1. - c.sort_id as f64 / 1603301.;
                c
            })
            .collect();
        if s == 2 {
            g.hand[0].seal = Some(Seal::Red);
            g.hand[0].enhancement = Enhancement::Glass;
        }
        if s == 5 {
            g.hand[2].enhancement = Enhancement::Steel;
            g.hand[2].seal = Some(Seal::Red);
        }
        (g, n)
    })
    .collect::<Vec<_>>()
    .try_into()
    .ok()
    .unwrap()
}

type Response = [f64; 6];
fn score(g: &Game, n: usize) -> Response {
    let p = g.preview_play(&[0, 1, 2, 3, 4][..n], PreviewMode::LuckFree);
    let t = p.transition;
    assert!(p.valid && t.activations_valid && !p.luck_dependent);
    [
        p.score,
        p.chips,
        p.mult,
        t.played as f64,
        t.faces as f64,
        t.held as f64,
    ]
}

fn matrix(states: &mut [(Game, usize); 6]) -> [[Response; 4]; 6] {
    std::array::from_fn(|s| {
        let (g, n) = &mut states[s];
        let base = score(g, *n);
        OFFERS.map(|key| {
            g.jokers.insert(0, Joker::by_key(key).unwrap());
            let after = score(g, *n);
            g.jokers.remove(0);
            std::array::from_fn(|k| after[k] - base[k])
        })
    })
}

fn actual(mut g: Game, n: usize) -> Response {
    let r = g.play((0..n).collect());
    let [played, faces, held] = r.passes.map(f64::from);
    [r.score, r.chips, r.mult, played, faces, held]
}

#[test]
fn matched_baselines_and_real_steps() {
    let mut states = scenarios();
    let m = matrix(&mut states);
    assert_eq!(&score(&states[0].0, 1)[..3], &score(&states[1].0, 1)[..3]);
    assert_eq!(&score(&states[3].0, 4)[..3], &score(&states[4].0, 4)[..3]);
    assert_eq!(m[0][0][0], 0.);
    assert!(m[1][0][0] > 0.);
    assert_eq!(m[0][1][3], 0.);
    assert_eq!(m[1][1][3], 1.);
    assert_eq!(m[0][2][4], 0.);
    assert_eq!(m[1][2][4], 2.);
    for (s, (g, n)) in states.iter().enumerate() {
        let base = actual(g.clone(), *n);
        for (a, key) in OFFERS.iter().enumerate() {
            let mut changed = g.clone();
            changed.debug_add_joker(key, None);
            changed.jokers.swap(0, 1);
            changed.joker_meta.swap(0, 1);
            let after = actual(changed, *n);
            for k in 0..6 {
                assert_eq!(m[s][a][k], after[k] - base[k]);
            }
            assert_eq!(m[s][a][5], 0.);
        }
        assert_eq!(m[s][2], m[s][3]);
        println!("s={s} {:?}", m[s]);
    }
}

#[test]
#[ignore = "single-thread local release benchmark"]
fn bench_matrix() {
    let mut states = scenarios();
    for _ in 0..100 {
        black_box(matrix(&mut states));
    }
    for _ in 0..7 {
        let start = Instant::now();
        for _ in 0..2000 {
            black_box(matrix(black_box(&mut states)));
        }
        println!("shop us/state {:.3}", start.elapsed().as_secs_f64() * 500.);
    }
}
