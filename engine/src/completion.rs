//! Exact two-card opportunity set. Count unordered physical draws, not plays:
//! a draw with several winning subsets contributes only once to each event.
use crate::card::{Card, Suit};
use crate::hand_eval::{EvalContext, HandType::*};

pub const SUITS: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];

// Bit r in plane i means at least i+1 copies of rank r. Zero rank mask
// represents Stone (or padding for a zero/one-card draw).
#[derive(Clone, Copy, Default)]
struct Ranks([u16; 5]);

impl Ranks {
    fn add(mut self, bit: u16) -> Self {
        for i in (1..5).rev() {
            self.0[i] |= self.0[i - 1] & bit;
        }
        self.0[0] |= bit;
        self
    }

    fn house(self) -> bool {
        self.0[2] != 0 && self.0[1].count_ones() >= 2
    }

    fn straight(self, ctx: EvalContext) -> bool {
        // Duplicate ace below deuce. A path can advance one or (Shortcut)
        // two ranks; even four such advances cannot reuse the same ace.
        let ranks = (self.0[0] << 1) | (self.0[0] >> 12);
        let mut ends = ranks;
        for _ in 1..(5 - usize::from(ctx.four_fingers)) {
            let skip = if ctx.shortcut { ends << 2 } else { 0 };
            ends = ranks & ((ends << 1) | skip);
        }
        ends != 0
    }

    fn suited(self, ctx: EvalContext) -> [bool; 3] {
        [self.straight(ctx), self.house(), self.0[4] != 0]
    }
}

#[derive(Clone, Copy, Default)]
struct Bucket {
    counts: [u64; 14], // ranks 2..A, then Stone
    suits: u8,
}

fn rank(i: usize) -> u16 {
    (1 << i) & 0x1fff
}

// Within one bucket choose two, across distinct buckets take the product.
fn pairs(a: &Bucket, b: &Bucket, same: bool, mut visit: impl FnMut(u16, u16, u64)) {
    for (i, &n) in a.counts.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let start = if same { i } else { 0 };
        for j in start..14 {
            let m = b.counts[j];
            let weight = if same && i == j {
                n * (n - 1) / 2
            } else {
                n * m
            };
            if weight != 0 {
                visit(rank(i), rank(j), weight);
            }
        }
    }
}

/// Public hand plus k unseen cards. k must be 0..=min(2, unseen.len()).
/// Output: HAND_TYPES followed by SUITS. No replacement, RNG or score model.
pub fn odds(hand: &[Card], unseen: &[Card], k: usize, ctx: EvalContext) -> [f32; 16] {
    assert!(k <= 2 && k <= unseen.len());
    let mut held = Ranks::default();
    let mut suited = [Ranks::default(); 4];
    let mut sizes = [0usize; 4];
    let mut all = Bucket::default();
    // Four printed suits, Wild, Stone. Merge identical suit masks (Smeared).
    let mut groups = [Bucket::default(); 6];
    let mut len = 0;
    let draws = if k == 0 { &[][..] } else { unseen };
    for (i, card) in hand.iter().chain(draws).enumerate() {
        let r = if card.is_stone() {
            13
        } else {
            (card.id - 2) as usize
        };
        let mut mask = 0;
        for (s, suit) in SUITS.iter().enumerate() {
            if card.is_suit_flush_calc(*suit, ctx.smeared) {
                mask |= 1 << s;
            }
        }
        if i < hand.len() {
            held = held.add(rank(r));
            for s in 0..4 {
                if mask & (1 << s) != 0 {
                    suited[s] = suited[s].add(rank(r));
                    sizes[s] += 1;
                }
            }
        } else {
            all.counts[r] += 1;
            let g = groups[..len]
                .iter()
                .position(|b| b.suits == mask)
                .unwrap_or(len);
            groups[g].suits = mask;
            groups[g].counts[r] += 1;
            len = len.max(g + 1);
        }
    }
    let n = unseen.len() as u64;
    let total = match k {
        2 => n * (n - 1) / 2,
        1 => n,
        _ => 1,
    };
    let mut hits = [0u64; 16];
    hits[HighCard.index()] = total * u64::from(!hand.is_empty() || k > 0);
    // Pad unused draw slots with one deterministic rankless, suitless item.
    let mut pad = Bucket::default();
    pad.counts[13] = 1;
    let right = if k == 2 { &all } else { &pad };
    let left = if k == 0 { &pad } else { &all };
    pairs(left, right, k == 2, |x, y, w| {
        let ranks = held.add(x).add(y);
        for (ty, made) in [
            (Pair, ranks.0[1] != 0),
            (TwoPair, ranks.0[1].count_ones() >= 2),
            (ThreeOfAKind, ranks.0[2] != 0),
            (Straight, ranks.straight(ctx)),
            (FullHouse, ranks.house()),
            (FourOfAKind, ranks.0[3] != 0),
            (FiveOfAKind, ranks.0[4] != 0),
        ] {
            hits[ty.index()] += w * u64::from(made);
        }
    });
    let left_groups = if k == 0 {
        std::slice::from_ref(&pad)
    } else {
        &groups[..len]
    };
    for (i, a) in left_groups.iter().enumerate() {
        let right_groups = if k == 2 {
            &groups[i..len]
        } else {
            std::slice::from_ref(&pad)
        };
        for (j, b) in right_groups.iter().enumerate() {
            let mut flushes = 0u8;
            for (s, &size) in sizes.iter().enumerate() {
                if size + usize::from((a.suits >> s) & 1) + usize::from((b.suits >> s) & 1)
                    >= 5 - usize::from(ctx.four_fingers)
                {
                    flushes |= 1 << s;
                }
            }
            if flushes == 0 {
                continue;
            }
            pairs(a, b, k == 2 && j == 0, |x, y, w| {
                hits[Flush.index()] += w;
                let mut made = [false; 3];
                let mut remaining = flushes;
                while remaining != 0 {
                    let s = remaining.trailing_zeros() as usize;
                    remaining &= remaining - 1;
                    hits[12 + s] += w;
                    let mut ranks = suited[s];
                    if a.suits & (1 << s) != 0 {
                        ranks = ranks.add(x);
                    }
                    if b.suits & (1 << s) != 0 {
                        ranks = ranks.add(y);
                    }
                    let mut events = ranks.suited(ctx);
                    if ctx.four_fingers {
                        // Four suited cards plus at most one off-suit card.
                        // A four-rank straight using that card has a spare
                        // suited filler, so the union still fits five slots.
                        let pool = held.add(x).add(y);
                        let mut extra = 0;
                        for p in 0..5 {
                            extra |= pool.0[p] & !ranks.0[p];
                        }
                        while extra != 0 {
                            let with_extra = ranks.add(extra & extra.wrapping_neg()).suited(ctx);
                            extra &= extra - 1;
                            for t in 0..3 {
                                events[t] |= with_extra[t];
                            }
                        }
                    }
                    for t in 0..3 {
                        made[t] |= events[t];
                    }
                }
                for (t, ty) in [StraightFlush, FlushHouse, FlushFive].iter().enumerate() {
                    hits[ty.index()] += w * u64::from(made[t]);
                }
            });
        }
    }
    hits.map(|h| (h as f64 / total as f64) as f32)
}
