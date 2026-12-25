//! Shared PLAY / DISCARD removal arithmetic. This is the untriggered refill,
//! not a forecast of action effects, round termination or subsequent draws.
use crate::core::{is_modified, EnvCore};
use crate::spec::*;
use balatro_engine::card::{Card, Enhancement, Seal};
use balatro_engine::completion::SUITS;
use balatro_engine::game::State;
use balatro_engine::hand_eval::HandType;
use balatro_engine::preview::{rows_for_hand, SUBSETS};

pub const FIELDS: usize = 9;
pub const WIDTH: usize = N_SUB * FIELDS;
pub const FIELDS_V33: usize = 15;
pub const WIDTH_V33: usize = N_SUB * FIELDS_V33;

fn choose(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.;
    }
    (1..=k.min(n - k)).fold(1., |v, i| v * (n + 1 - i) as f64 / i as f64)
}

// One mask per rank or distinct flush suit (two colors with Smeared).
// Wild contributes to every matching suit, Stone to no bucket.
#[derive(Default)]
struct Completion {
    held: [u32; 17],
    blockers: u32,
    black: [f32; 6],
    pair: [[f64; 13]; 6],
    flush: [[[f64; 5]; 4]; 6],
}

impl Completion {
    fn new(env: &EnvCore, draws: [usize; 6], public: bool) -> Self {
        let g = &env.game;
        let ctx = g.eval_ctx();
        let perm = env.hand_perm();
        let mut result = Self::default();
        let pile = if public { &g.deck.cards[..] } else { &[] };
        let mut counts = [0usize; 17];
        let mut black = 0;
        for (i, c) in (0..g.hand.len())
            .map(|i| &g.hand[perm.map(i)])
            .chain(pile)
            .enumerate()
        {
            if c.face_down && i < g.hand.len() {
                continue;
            }
            let mut add = |bucket: usize| {
                if i < g.hand.len() {
                    result.held[bucket] |= 1 << i;
                } else {
                    counts[bucket] += 1;
                }
            };
            if !c.is_stone() {
                add((c.id - 2) as usize);
            }
            let mut is_black = false;
            for (s, &suit) in SUITS.iter().enumerate() {
                if ctx.smeared && s >= 2 {
                    break;
                }
                if c.is_suit_flush_calc(suit, ctx.smeared) {
                    add(13 + s);
                    is_black |= !suit.is_red();
                }
            }
            if i < g.hand.len() {
                if !is_black {
                    result.blockers |= 1 << i;
                }
            } else if is_black {
                black += 1;
            }
        }
        let value = |kind| {
            let level = g.levels.get(kind);
            level.chips * level.mult
        };
        let n = pile.len();
        let target = 5 - usize::from(ctx.four_fingers);
        for (k, d) in draws.into_iter().enumerate() {
            if d > n {
                continue;
            }
            let total = choose(n, d);
            result.black[k] = (choose(black, d) / total) as f32;
            if d == 0 {
                continue;
            }
            for (r, ev) in result.pair[k].iter_mut().enumerate() {
                *ev = value(HandType::Pair) * (1. - choose(n - counts[r], d) / total);
            }
            for (s, ev) in result.flush[k].iter_mut().enumerate() {
                let hits = counts[13 + s];
                let mut tail = 0.;
                for j in (1..=d.min(hits)).rev() {
                    tail += choose(hits, j) * choose(n - hits, d - j) / total;
                    if j < target {
                        ev[target - j] = value(HandType::Flush) * tail;
                    }
                }
            }
        }
        result
    }

    // Additive base chips × mult EV of completing kept singletons and
    // unfinished flushes. Overlapping events count separately, not best-hand EV.
    fn ev(&self, kept: u32, k: usize) -> f32 {
        let mut sum = 0.;
        for (r, &ev) in self.pair[k].iter().enumerate() {
            if (self.held[r] & kept).is_power_of_two() {
                sum += ev;
            }
        }
        for (s, ev) in self.flush[k].iter().enumerate() {
            let count = (self.held[13 + s] & kept).count_ones() as usize;
            if count < ev.len() {
                sum += ev[count];
            }
        }
        sum.max(0.).min(f32::MAX as f64) as f32
    }
}

fn flags(c: &Card) -> [bool; 5] {
    [
        c.enhancement == Enhancement::Steel,
        c.enhancement == Enhancement::Glass,
        c.seal == Some(Seal::Blue),
        c.enhancement == Enhancement::Gold,
        c.seal == Some(Seal::Purple),
    ]
}

pub fn packed(env: &EnvCore, roles: &[u16; N_SUB]) -> Vec<f32> {
    pack::<FIELDS>(env, roles)
}

/// Columns 0..9 retain v3.2 DISCARD semantics even for terminal plays.
/// PLAY consumers must mask draw columns 0..7 and 12..14 unless the public
/// play is known not to clear and at least two hands remain. 14 is DISCARD only.
pub fn packed_v33(env: &EnvCore, roles: &[u16; N_SUB]) -> Vec<f32> {
    pack::<FIELDS_V33>(env, roles)
}

fn pack<const F: usize>(env: &EnvCore, roles: &[u16; N_SUB]) -> Vec<f32> {
    let mut out = vec![0.; N_SUB * F];
    let g = &env.game;
    if env.done
        || !env.config.is_v5()
        || g.state != State::SelectingHand
        || g.hand.len() > env.hand_cap()
    {
        return out;
    }
    let m = env.obs_masks();
    let perm = env.hand_perm();
    let mut held = [0u32; 5];
    let mut unknown = 0u32;
    let mut forced = 0u32;
    let mut selectable = 0u32;
    for i in 0..g.hand.len() {
        let c = &g.hand[perm.map(i)];
        if m.card_forced_at(i) {
            forced |= 1 << i;
        }
        if m.card_at(i) {
            selectable |= 1 << i;
        }
        if c.face_down {
            unknown |= 1 << i;
            continue;
        }
        for (bits, yes) in held.iter_mut().zip(flags(c)) {
            *bits |= (yes as u32) << i;
        }
    }
    let pile = &g.deck.cards;
    // Unseen discards and concealed hand cards are pooled by the firewall.
    // Do not infer the physical pile's contents by subtracting their identities.
    let mut public = env.blind_discards.is_empty() && unknown == 0;
    let mut counts = [0u32; 5];
    if public {
        let mut mods = 0;
        for c in pile {
            mods += usize::from(is_modified(c) || c.perma_bonus > 0.);
            for (n, yes) in counts.iter_mut().zip(flags(c)) {
                *n += u32::from(yes);
            }
        }
        public = mods <= MAX_DECK_MODS + MAX_DECK_MODS_X;
    }
    // Precompute the six possible finite-population means once per hand.
    let mean: [_; 6] = std::array::from_fn(|k| {
        let kept = g.hand.len().saturating_sub(k);
        let d = (g.hand_size.max(0) as usize)
            .saturating_sub(kept)
            .min(pile.len());
        (
            d,
            counts.map(|n| (d * n as usize) as f32 / pile.len().max(1) as f32),
        )
    });
    let subs = &SUBSETS[..rows_for_hand(g.hand.len())];
    let legal = |i: usize, v: usize, idx: usize| {
        let sub = &subs[i];
        let mask = sub.mask();
        let [lo, hi] = m.select_bounds[idx];
        mask & !selectable == 0
            && forced & !mask == 0
            && m.action_type[v]
            && (lo..=hi).contains(&(sub.len as i32))
    };
    let playable = |i| legal(i, A_PLAY, 0) && m.build.allows(i);
    let mut clears = [false; 1 << HAND_WINDOW];
    let mut any_clear = false;
    let mut banner = 0.;
    let mut blackboard = false;
    // Acorn hides joker tokens, including suit rules and Banner ownership.
    let window = g.hand.len().min(HAND_WINDOW);
    let completion = (F == FIELDS_V33 && !env.n_concealed()).then(|| {
        for (i, sub) in subs.iter().enumerate() {
            if roles[i] & CLEARS_PUBLIC != 0 && playable(i) {
                clears[sub.mask() as usize] = true;
                any_clear = true;
            }
        }
        // Subset OR: does the kept window contain a complete clearing play?
        if any_clear {
            let n = 1 << window;
            for bit in 0..window {
                for chunk in clears[..n].chunks_exact_mut(2 << bit) {
                    let (lo, hi) = chunk.split_at_mut(1 << bit);
                    for (a, b) in hi.iter_mut().zip(lo) {
                        *a |= *b;
                    }
                }
            }
        }
        for j in g.jokers.iter().filter(|j| !j.debuff) {
            match j.kind.key() {
                "j_banner" => banner += 30.,
                "j_blackboard" => blackboard = true,
                _ => (),
            }
        }
        Completion::new(env, mean.map(|(d, _)| d), public)
    });
    for (i, sub) in subs.iter().enumerate() {
        let mask = sub.mask();
        let play = playable(i);
        let discard = legal(i, A_DISCARD, 1);
        if !play && !discard {
            continue;
        }
        let row = &mut out[i * F..][..F];
        if play {
            row[7] = (roles[i] & (TYPE_KNOWN - 1)) as f32;
            row[8] = f32::from(roles[i] & TYPE_KNOWN != 0);
        }
        let k = sub.len as usize;
        if completion.is_some() {
            let nonclear = play && roles[i] & (TYPE_KNOWN | CLEARS_PUBLIC) == TYPE_KNOWN;
            let retained = clears[(!mask as usize) & ((1 << window) - 1)];
            row[9] = f32::from(nonclear && g.hands_left == 1);
            row[10] = f32::from(nonclear && g.hands_left >= 2 && retained);
            row[11] = f32::from(any_clear && !retained);
            if discard {
                row[14] = banner;
            }
        }
        let (d, extra) = mean[k];
        if (!public && d != 0) || unknown & !mask != 0 {
            continue;
        }
        row[0] = d as f32;
        for j in 0..5 {
            row[1 + j] = (held[j] & !mask).count_ones() as f32 + extra[j];
        }
        row[6] = 1.;
        if let Some(c) = &completion {
            if blackboard && c.blockers & !mask == 0 {
                row[12] = c.black[k];
            }
            row[13] = c.ev(!mask, k);
        }
    }
    out
}
