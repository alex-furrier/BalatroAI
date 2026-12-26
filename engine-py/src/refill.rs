//! Shared PLAY / DISCARD removal arithmetic. This is the untriggered refill,
//! not a forecast of action effects, round termination or subsequent draws.
use crate::core::{is_modified, EnvCore, Masks};
use crate::spec::*;
use balatro_engine::card::{Card, Enhancement, Seal};
use balatro_engine::completion::SUITS;
use balatro_engine::game::State;
use balatro_engine::hand_eval::HandType;
use balatro_engine::preview::{rows_for_hand, SUBSETS};

mod v34;
pub const FIELDS_V34: usize = 18;
pub const WIDTH_V34: usize = N_SUB * FIELDS_V34;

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
    // Indexed by total removed and face-down removed (both at most five).
    odds: [[Odds; 6]; 6],
}

#[derive(Default)]
struct Odds {
    black: f32,
    pair: [[f64; 2]; 13],
    flush: [[f64; 5]; 4],
}

// Same multiset as core's deck_remaining and deck_aux, never a zone-specific count.
fn unseen(env: &EnvCore) -> impl Iterator<Item = &Card> {
    env.game
        .deck
        .cards
        .iter()
        .chain(env.game.hand.iter().filter(|c| c.face_down))
        .chain(
            env.blind_discards
                .iter()
                .filter(|_| env.config.public_firewall()),
        )
}

impl Completion {
    fn new(env: &EnvCore, draws: [usize; 6], hidden: usize, n: usize) -> Self {
        let g = &env.game;
        let ctx = g.eval_ctx();
        let perm = env.hand_perm();
        let mut result = Self::default();
        let mut counts = [0usize; 17];
        let mut black = 0;
        for (i, c) in (0..g.hand.len())
            .map(|i| &g.hand[perm.map(i)])
            .chain(unseen(env))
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
        let target = 5 - usize::from(ctx.four_fingers);
        for (k, d) in draws.into_iter().enumerate().skip(1) {
            for removed in k.saturating_sub(g.hand.len() - hidden)..=k.min(hidden) {
                let u = hidden - removed;
                let odds = &mut result.odds[k][removed];
                odds.black = (choose(black, u + d) / choose(n, u + d)) as f32;
                if d == 0 {
                    continue;
                }
                // Condition the draw on h hits in u exchangeable hidden keeps.
                // Removed cards and blind discards stay marginalized in the pool.
                let keeps = choose(n, u);
                let draws = choose(n - u, d);
                for (bucket, hits) in counts.into_iter().enumerate() {
                    let rank = bucket < 13;
                    let max_held = if rank { 1 } else { target - 1 };
                    for h in u.saturating_sub(n - hits)..=u.min(hits).min(max_held) {
                        let p = choose(hits, h) * choose(n - hits, u - h) / keeps;
                        let left = hits - h;
                        let misses = n - u - left;
                        if rank {
                            odds.pair[bucket][1 - h] =
                                value(HandType::Pair) * p * (1. - choose(misses, d) / draws);
                            continue;
                        }
                        let mut tail = 0.;
                        for j in (1..=d.min(left)).rev() {
                            tail += choose(left, j) * choose(misses, d - j) / draws;
                            if j < target && j + h <= target {
                                odds.flush[bucket - 13][target - j - h] +=
                                    value(HandType::Flush) * p * tail;
                            }
                        }
                    }
                }
            }
        }
        result
    }

    // Additive base chips × mult EV of completing kept singletons and
    // unfinished flushes. Overlapping events count separately, not best-hand EV.
    fn ev(&self, kept: u32, odds: &Odds) -> f32 {
        let mut sum = 0.;
        for (r, ev) in odds.pair.iter().enumerate() {
            let count = (self.held[r] & kept).count_ones() as usize;
            if count < ev.len() {
                sum += ev[count];
            }
        }
        for (s, ev) in odds.flush.iter().enumerate() {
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
    let mut out = vec![0.; WIDTH];
    fill::<FIELDS>(env, roles, None, 0., &mut out);
    out
}

/// Columns 0..9 use DISCARD semantics even for terminal plays. Unlike v3.2,
/// concealed keeps and draws use the public unseen pool.
/// PLAY consumers must mask draw columns 0..7 and 12..14 unless the public
/// play is known not to clear and at least two hands remain. 14 is DISCARD only.
pub fn packed_v33(env: &EnvCore, roles: &[u16; N_SUB]) -> Vec<f32> {
    let mut out = vec![0.; WIDTH_V33];
    fill_v33(env, roles, &mut out);
    out
}

pub fn fill_v33(env: &EnvCore, roles: &[u16; N_SUB], out: &mut [f32]) {
    fill::<FIELDS_V33>(env, roles, None, 0., out);
}

pub fn fill_v33_masked(env: &EnvCore, roles: &[u16; N_SUB], observed: &Masks, out: &mut [f32]) {
    fill::<FIELDS_V33>(env, roles, Some(observed), 0., out);
}

/// `best_log` is 16 * PV_BEST_L_SCORE. As in v33, DISCARD takes precedence
/// on shared rows; PLAY must mask redraw facts on terminal/unknown plays.
pub fn fill_v34_masked(
    env: &EnvCore,
    roles: &[u16; N_SUB],
    observed: &Masks,
    best_log: f32,
    out: &mut [f32],
) {
    fill::<FIELDS_V34>(env, roles, Some(observed), best_log, out);
}

fn fill<const F: usize>(
    env: &EnvCore,
    roles: &[u16; N_SUB],
    observed: Option<&Masks>,
    best_log: f32,
    out: &mut [f32],
) {
    if F >= FIELDS_V33 {
        assert_eq!(out.len(), N_SUB * F);
        out.fill(0.);
    }
    let g = &env.game;
    if env.done
        || !env.config.is_v5()
        || g.state != State::SelectingHand
        || g.hand.len() > env.hand_cap()
    {
        return;
    }
    let mut cold = None;
    let m = observed.unwrap_or_else(|| cold.insert(env.obs_masks()));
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
    let mut n = 0;
    let mut mods = 0;
    let mut counts = [0usize; 5];
    for c in unseen(env) {
        n += 1;
        mods += usize::from(is_modified(c) || c.perma_bonus > 0.);
        for (count, yes) in counts.iter_mut().zip(flags(c)) {
            *count += usize::from(yes);
        }
    }
    let complete = mods <= MAX_DECK_MODS + MAX_DECK_MODS_X;
    let hidden = unknown.count_ones() as usize;
    // PLAY and DISCARD both advance the round counters before refilling.
    // Only v34 applies The Serpent to all draw facts; v33 keeps vacancy semantics.
    let serpent = F == FIELDS_V34
        && matches!(g.blind.as_ref().and_then(|bl| bl.boss.as_ref()),
            Some(b) if b.name == "The Serpent" && !b.disabled);
    let draws: [_; 6] = std::array::from_fn(|k| {
        if serpent {
            return g.deck.cards.len().min(3);
        }
        let kept = g.hand.len().saturating_sub(k);
        (g.hand_size.max(0) as usize)
            .saturating_sub(kept)
            .min(g.deck.cards.len())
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
    let public_jokers = F >= FIELDS_V33 && !env.n_concealed();
    if public_jokers {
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
    }
    // Truncated joint tokens can hide Wild debuffs, but not deck_aux marginals.
    let completion = (public_jokers && complete && (F == FIELDS_V33 || blackboard))
        .then(|| Completion::new(env, draws, hidden, n));
    let redraw = (F == FIELDS_V34
        && complete
        && hidden == 0
        && !g.deck.cards.is_empty()
        && (m.action_type[A_DISCARD] || g.hands_left >= 2))
        .then(|| {
            // Each prototype needs one legal path to its played and held
            // cards. Respect forced selections, the active window and stock.
            let witness = |required: u32, stock: usize| {
                subs.iter().enumerate().find_map(|(i, sub)| {
                    let d = draws[sub.len as usize];
                    if d == 0 || d < stock || required & sub.mask() != 0 {
                        return None;
                    }
                    let future_play = g.hands_left >= 2
                        && playable(i)
                        && roles[i] & (TYPE_KNOWN | CLEARS_PUBLIC) == TYPE_KNOWN;
                    (legal(i, A_DISCARD, 1) || future_play).then_some((sub.mask(), d))
                })
            };
            v34::Redraw::new(env, public_jokers, best_log, witness)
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
        if public_jokers {
            let nonclear = play && roles[i] & (TYPE_KNOWN | CLEARS_PUBLIC) == TYPE_KNOWN;
            let retained = clears[(!mask as usize) & ((1 << window) - 1)];
            row[9] = f32::from(nonclear && g.hands_left == 1);
            row[10] = f32::from(nonclear && g.hands_left >= 2 && retained);
            row[11] = f32::from(any_clear && !retained);
            if discard {
                row[14] = banner;
            }
        }
        let d = draws[k];
        let removed = (unknown & mask).count_ones() as usize;
        if F == FIELDS
            && (hidden != removed
                || (d != 0 && (!complete || hidden != 0 || !env.blind_discards.is_empty())))
        {
            continue;
        }
        let samples = hidden - removed + d;
        row[0] = d as f32;
        for j in 0..5 {
            row[1 + j] = (held[j] & !mask).count_ones() as f32
                + (samples * counts[j]) as f32 / n.max(1) as f32;
        }
        row[6] = 1.;
        if let Some(c) = &completion {
            let odds = &c.odds[k][removed];
            if blackboard && c.blockers & !mask == 0 {
                row[12] = odds.black;
            }
            if F == FIELDS_V33 {
                row[13] = c.ev(!mask, odds);
            }
        }
        if let Some(model) = &redraw {
            if d != 0
                && (discard
                    || (g.hands_left >= 2 && roles[i] & (TYPE_KNOWN | CLEARS_PUBLIC) == TYPE_KNOWN))
            {
                model.fill(mask, d, row);
            }
        }
    }
}
