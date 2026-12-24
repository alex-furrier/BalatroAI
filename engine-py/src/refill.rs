//! Shared PLAY / DISCARD removal arithmetic. This is the untriggered refill,
//! not a forecast of action effects, round termination or subsequent draws.
use crate::core::{is_modified, EnvCore};
use crate::spec::*;
use balatro_engine::card::{Card, Enhancement, Seal};
use balatro_engine::game::State;
use balatro_engine::preview::{rows_for_hand, SUBSETS};

pub const FIELDS: usize = 9;
pub const WIDTH: usize = N_SUB * FIELDS;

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
    for (i, sub) in SUBSETS[..rows_for_hand(g.hand.len())].iter().enumerate() {
        let mask = sub.mask();
        if mask & !selectable != 0 || forced & !mask != 0 {
            continue;
        }
        let legal = |v, idx: usize| {
            let [lo, hi] = m.select_bounds[idx];
            m.action_type[v] && (lo..=hi).contains(&(sub.len as i32))
        };
        let play = legal(A_PLAY, 0) && m.build.allows(i);
        if !play && !legal(A_DISCARD, 1) {
            continue;
        }
        let row = &mut out[i * FIELDS..][..FIELDS];
        if play {
            row[7] = (roles[i] & (TYPE_KNOWN - 1)) as f32;
            row[8] = f32::from(roles[i] & TYPE_KNOWN != 0);
        }
        let (d, extra) = mean[sub.len as usize];
        if (!public && d != 0) || unknown & !mask != 0 {
            continue;
        }
        row[0] = d as f32;
        for j in 0..5 {
            row[1 + j] = (held[j] & !mask).count_ones() as f32 + extra[j];
        }
        row[6] = 1.;
    }
    out
}
