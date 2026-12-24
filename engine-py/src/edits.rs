//! Opt-in sidecar. Click positions are observation slots, not internal positions.
use crate::core::EnvCore;
use crate::spec::{A_PICK_PACK_CARD, A_USE_CONSUMABLE, MAX_CONS_R5, MAX_HAND_R5, MAX_PACK};
use balatro_engine::card::Card;
use balatro_engine::game::shop_preview::v3::edit::{supported, Probe};
use balatro_engine::game::State;

pub const WIDTH: usize = (MAX_CONS_R5 + MAX_PACK) * MAX_HAND_R5 * 6;

fn facts(c: &Card) -> [f32; 6] {
    [
        if c.is_stone() { 0. } else { c.id as f32 },
        if c.is_stone() {
            0.
        } else {
            1. + c.suit as u8 as f32
        },
        1. + c.enhancement as u8 as f32,
        c.edition.map_or(0., |x| 1. + x as u8 as f32),
        c.seal.map_or(0., |x| 1. + x as u8 as f32),
        c.perma_bonus as f32,
    ]
}

fn visit(env: &EnvCore, mut push: impl FnMut([f32; 29], bool)) {
    let g = &env.game;
    if env.done
        || !env.config.is_v5()
        || env.n_concealed()
        || !env.blind_discards.is_empty()
        || g.hand.is_empty()
        || g.hand.len() > env.hand_cap()
        || g.jokers.len() > env.joker_cap()
        || g.consumables.len() > env.cons_cap()
        || !matches!(g.state, State::SelectingHand | State::PackOpen)
    {
        return;
    }
    let pack = g.pack.as_ref().filter(|_| g.state == State::PackOpen);
    if !g.consumables.iter().any(|c| supported(&c.key))
        && !pack.is_some_and(|p| p.cards.iter().any(|c| supported(&c.card.center_key)))
    {
        return;
    }
    let Some(probe) = Probe::new(g) else {
        return;
    };
    let m = env.masks();
    let perm = env.hand_perm();
    let mut emit = |verb: usize, slot: usize, key: &str, bounds: [i32; 2]| {
        if !supported(key) {
            return;
        }
        for targets in env.target_sets(key, bounds) {
            let mut actual = targets.clone();
            if key == "c_death" && !env.config.ordered_targets {
                actual.sort_unstable();
            }
            let Some((d, post)) = probe.apply(key, &actual) else {
                continue;
            };
            let mut row = [0.; 29];
            row[..5].copy_from_slice(&[
                verb as f32,
                slot as f32,
                perm.unmap(targets[0]) as f32,
                targets.get(1).map_or(-1., |&i| perm.unmap(i) as f32),
                d as f32,
            ]);
            for (k, &t) in targets.iter().enumerate() {
                let start = 5 + 12 * k;
                row[start..start + 6].copy_from_slice(&facts(&g.hand[t]));
                let index = if actual[0] == t { 0 } else { 1 };
                if let Some(c) = post[index] {
                    row[start + 6..start + 12].copy_from_slice(&facts(&c));
                }
            }
            push(row, key != "c_death");
        }
    };
    for (i, c) in g.consumables.iter().enumerate() {
        if m.consumable_use_at(i) {
            emit(A_USE_CONSUMABLE, i, &c.key, m.use_bounds_at(i));
        }
    }
    if let Some(p) = pack {
        for (i, c) in p.cards.iter().take(MAX_PACK).enumerate() {
            let key = &c.card.center_key;
            if m.pack_pick[i] && supported(key) {
                if let Some((lo, hi)) = env.consumable_usable(key, false) {
                    emit(A_PICK_PACK_CARD, i, key, [lo as i32, hi as i32]);
                }
            }
        }
    }
}

pub fn rows(env: &EnvCore) -> Vec<[f32; 29]> {
    let mut out = vec![];
    visit(env, |row, _| out.push(row));
    out
}

pub fn packed(env: &EnvCore) -> Vec<f32> {
    let mut out = vec![0.; WIDTH];
    visit(env, |row, symmetric| {
        let slot = row[1] as usize
            + if row[0] as usize == A_PICK_PACK_CARD {
                MAX_CONS_R5
            } else {
                0
            };
        let mut record = |card: f32, role: usize| {
            let i = (slot * MAX_HAND_R5 + card as usize) * 6 + role * 2;
            if out[i] == 0. || row[4] > out[i + 1] {
                out[i] = 1.;
                out[i + 1] = row[4];
            }
        };
        if row[3] < 0. {
            record(row[2], 0);
        } else {
            record(row[2], 1);
            record(row[3], 2);
            if symmetric {
                record(row[2], 2);
                record(row[3], 1);
            }
        }
    });
    out
}
