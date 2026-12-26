//! Individual completion targets, not a joint distribution. A target is one
//! rank, pair of ranks, suit or straight window. Taking maxima misses unions;
//! even exact marginals do not determine which completions coincide.
use super::*;
#[path = "anchors.rs"]
mod calibration;
use balatro_engine::hand_eval::{EvalContext, HandType::*};
use balatro_engine::hand_fast::fast_eval;
use calibration::anchors;
use std::sync::OnceLock;

const TYPES: [HandType; 8] = [
    HighCard,
    Pair,
    TwoPair,
    ThreeOfAKind,
    Straight,
    Flush,
    FullHouse,
    FourOfAKind,
];

// Let native classification decide which distinct-rank sets make a straight,
// including low Ace and gaps. Build once per rule combination, not per lane.
fn windows(ctx: EvalContext) -> &'static [u16] {
    static SETS: [OnceLock<Vec<u16>>; 4] = [const { OnceLock::new() }; 4];
    SETS[2 * ctx.four_fingers as usize + ctx.shortcut as usize].get_or_init(|| {
        let n = 5 - ctx.four_fingers as usize;
        (1u16..8192)
            .filter(|bits| {
                if bits.count_ones() as usize != n {
                    return false;
                }
                let mut cards = [Card::new(2, SUITS[0]); 5];
                let mut mask = *bits;
                for c in &mut cards[..n] {
                    c.id = 2 + mask.trailing_zeros() as i32;
                    mask &= mask - 1;
                }
                fast_eval(&cards[..n], ctx).contains(Straight)
            })
            .collect()
    })
}

pub(super) struct Redraw {
    n: usize,
    held: [u32; 17],
    stock: [usize; 17],
    windows: &'static [u16],
    flush: usize,
    engine: u32,
    engine_rate: f32,
    scores: Vec<(usize, f32, bool)>,
    best: f32,
    binom: Vec<[f64; 6]>,
}

impl Redraw {
    pub(super) fn new(
        env: &EnvCore,
        live: bool,
        best: f32,
        witness: impl Fn(u32, usize) -> Option<(u32, usize)>,
    ) -> Self {
        let g = &env.game;
        // No eval_ctx, scorer or engine lookup under Acorn. Column 16 then
        // describes ordinary poker structure, not concealed Joker effects.
        let ctx = if live {
            g.eval_ctx()
        } else {
            EvalContext::default()
        };
        let baron = live && g.has_joker("j_baron");
        let moon = live && g.has_joker("j_shoot_the_moon");
        let perm = env.hand_perm();
        let mut held = [0; 17];
        let mut stock = [0; 17];
        let mut engine = 0;
        let mut hits = 0;
        let mut n = 0;
        for (i, c) in (0..g.hand.len())
            .map(|i| &g.hand[perm.map(i)])
            .chain(unseen(env))
            .enumerate()
        {
            let visible = i < g.hand.len();
            let mut add = |r: usize| {
                if visible {
                    held[r] |= 1 << i;
                } else {
                    stock[r] += 1;
                }
            };
            if !c.is_stone() {
                add((c.id - 2) as usize);
            }
            for (s, suit) in SUITS.into_iter().enumerate() {
                if c.is_suit_flush_calc(suit, ctx.smeared) {
                    add(13 + s);
                }
            }
            n += usize::from(!visible);
            if live
                && !(c.debuff && (visible || is_modified(c) || c.perma_bonus > 0.))
                && (c.enhancement == Enhancement::Steel
                    || matches!(c.seal, Some(Seal::Blue | Seal::Gold))
                    || (!c.is_stone() && ((baron && c.id == 13) || (moon && c.id == 12))))
            {
                if visible {
                    engine |= 1 << i;
                } else {
                    hits += 1;
                }
            }
        }
        let windows = windows(ctx);
        let scores = if live {
            anchors(env, ctx, windows, witness)
        } else {
            vec![]
        };
        let binom = (0..=n)
            .map(|i| {
                let mut a = [1.; 6];
                for j in 1..=5 {
                    a[j] = a[j - 1] * (i + 1).saturating_sub(j) as f64 / j as f64;
                }
                a
            })
            .collect();
        Self {
            n,
            held,
            stock,
            windows,
            flush: 5 - ctx.four_fingers as usize,
            engine,
            engine_rate: hits as f32 / n as f32,
            scores,
            best,
            binom,
        }
    }

    // Underfull hands can refill by more than the five cards selected.
    fn ways(&self, n: usize, d: usize) -> f64 {
        if d <= 5 {
            self.binom[n][d]
        } else {
            choose(n, d)
        }
    }

    // Number of draws containing at least `need` members of a bucket.
    fn tail(&self, n: usize, d: usize, hits: usize, need: usize) -> f64 {
        if need == 0 {
            return self.ways(n, d);
        }
        (need..=d.min(hits))
            .map(|k| self.ways(hits, k) * self.ways(n - hits, d - k))
            .sum()
    }

    fn joint(&self, d: usize, a: usize, b: usize, x: usize, y: usize) -> f64 {
        if x + y > d {
            return 0.;
        }
        if x == 0 {
            return self.tail(self.n, d, b, y);
        }
        if y == 0 {
            return self.tail(self.n, d, a, x);
        }
        (x..=(d - y).min(a))
            .map(|i| self.ways(a, i) * self.tail(self.n - a, d - i, b, y))
            .sum()
    }

    fn straight(&self, missing: u16, d: usize) -> f64 {
        let m = missing.count_ones() as usize;
        if m > d {
            return 0.;
        }
        if m == 0 {
            return self.ways(self.n, d);
        }
        let r = missing.trailing_zeros() as usize;
        if m == 1 {
            return self.tail(self.n, d, self.stock[r], 1);
        }
        // With at most one spare, choose one per rank and divide duplicate
        // hits by two (either copy could have been the spare).
        if m + 1 >= d {
            let mut ways = 1.;
            let mut hits = 0;
            let mut bits = missing;
            while bits != 0 {
                let count = self.stock[bits.trailing_zeros() as usize];
                ways *= count as f64;
                hits += count;
                bits &= bits - 1;
            }
            if m == d {
                return ways;
            }
            return ways * (self.n as f64 - (hits + m) as f64 * 0.5);
        }
        // Inclusion-exclusion of missing ranks within this one window.
        let mut ways = self.ways(self.n, d);
        let mut sub = missing;
        while sub != 0 {
            let mut left = self.n;
            let mut bits = sub;
            while bits != 0 {
                left -= self.stock[bits.trailing_zeros() as usize];
                bits &= bits - 1;
            }
            let count = self.ways(left, d);
            ways += if sub.count_ones() % 2 == 0 {
                count
            } else {
                -count
            };
            sub = (sub - 1) & missing;
        }
        ways
    }

    pub(super) fn fill(&self, mask: u32, draw: usize, row: &mut [f32]) {
        row[17] = draw as f32 * self.engine_rate - (mask & self.engine).count_ones() as f32;
        let d = draw;
        let total = self.ways(self.n, d);
        let mut p = [0f64; 8];
        p[0] = total;
        let mut ranks = 0;
        // Within a kept multiplicity, larger stock dominates. Two largest
        // buckets suffice for any distinct pair of targets (including FH).
        let mut top = [[None; 2]; 4];
        for r in 0..13 {
            let k = (self.held[r] & !mask).count_ones() as usize;
            ranks |= u16::from(k > 0) << r;
            let pair = &mut top[k.min(3)];
            let a = Some(self.stock[r]);
            if a > pair[0] {
                pair[1] = pair[0];
                pair[0] = a;
            } else if a > pair[1] {
                pair[1] = a;
            }
            p[7] = p[7].max(self.tail(self.n, d, self.stock[r], 4usize.saturating_sub(k)));
        }
        for (i, &[a, _]) in top.iter().enumerate() {
            let Some(a) = a else {
                continue;
            };
            let pair = 2usize.saturating_sub(i);
            p[1] = p[1].max(self.tail(self.n, d, a, pair));
            p[3] = p[3].max(self.tail(self.n, d, a, 3 - i));
            for (j, bs) in top.iter().enumerate() {
                let Some(b) = bs[usize::from(i == j)] else {
                    continue;
                };
                let other = 2usize.saturating_sub(j);
                if i >= j {
                    p[2] = p[2].max(self.joint(d, a, b, pair, other));
                }
                p[6] = p[6].max(self.joint(d, a, b, 3 - i, other));
            }
        }
        for &w in self.windows {
            p[4] = p[4].max(self.straight(w & !ranks, d));
            if p[4] == total {
                break;
            }
        }
        for s in 13..17 {
            let k = (self.held[s] & !mask).count_ones() as usize;
            p[5] = p[5].max(self.tail(self.n, d, self.stock[s], self.flush.saturating_sub(k)));
        }
        let p = p.map(|v| (v / total).clamp(0., 1.) as f32);
        row[16] = p[2..=6].iter().copied().fold(0., f32::max);
        // Conservative overlap model: use the largest supported marginal
        // above each score threshold. Not disjoint odds or stochastic EV.
        let mut cover = 0f32;
        let mut estimate = 0.;
        for &(i, score, clear) in &self.scores {
            if clear {
                row[15] = row[15].max(p[i]);
            }
            estimate += score * (p[i] - cover).max(0.);
            cover = cover.max(p[i]);
        }
        // If no valid High Card probe covers the residual, that portion
        // contributes zero change rather than an invented zero-score loss.
        row[13] = estimate - cover * self.best;
    }
}
