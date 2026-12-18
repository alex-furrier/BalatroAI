//! ABI 3 public boss and tempo vector. Pool bits follow the blind catalog.
use crate::{catalog, core::EnvCore};
use balatro_engine::{
    content,
    game::{State, get_blind_amount},
    preview::{SUBSETS, Subset},
};
use std::collections::BTreeMap;

pub const FIELDS: [&str; 32] = [
    "pool_known",
    "unseen_regular",
    "unseen_terminal",
    "play_row_plus_one",
    "conditional",
    "boss_score",
    "boss_target",
    "score_over_target",
    "round_hands",
    "round_score",
    "plant_share",
    "head_share",
    "goad_share",
    "club_share",
    "window_share",
    "pillar_share",
    "flint_valid",
    "flint_retention",
    "needle_hand_fraction",
    "wall_target_ratio",
    "vessel_target_ratio",
    "margin_now",
    "margin_next",
    "margin_next2",
    "margin_ante1",
    "margin_ante2",
    "margin_ante3",
    "margin_ante4",
    "margin_ante5",
    "margin_ante6",
    "margin_ante7",
    "margin_ante8",
];
pub type Tempo = [f32; FIELDS.len()];

fn finite(value: f64) -> f32 {
    value.clamp(f32::MIN as f64, f32::MAX as f64) as f32
}

pub fn vector(env: &EnvCore, used: &BTreeMap<u8, u32>, row: Option<usize>) -> Tempo {
    let g = &env.game;
    let mut out = [0.; FIELDS.len()];
    if !(1..=8).contains(&g.ante) || env.next_ante_hidden_in_obs() {
        return out;
    }
    let mut bits = 0u32;
    if env.last_rung < 0 {
        out[0] = 1.;
        for (i, b) in content::BLINDS.iter().enumerate().skip(2) {
            // Union over strictly later Antes, not a prediction of the next roll.
            let eligible = if b.boss_showdown {
                g.ante < 8
            } else {
                g.ante < 7 && b.boss_min <= 7
            };
            if eligible
                && !used.contains_key(&((i + 1) as u8))
                && !g.item_ctx.banned_keys.contains(b.key)
            {
                bits |= 1 << (i - 2);
            }
        }
        out[1] = (bits & ((1 << 23) - 1)) as f32;
        out[2] = (bits >> 23) as f32;
    }
    let unseen = |key: &str| bits & (1 << (catalog::blind_id(key) - 3)) != 0;
    if unseen("bl_needle") {
        out[18] = 1. / g.round_resets_hands.max(1) as f32;
    }
    if unseen("bl_wall") {
        out[19] = 2.;
    }
    if unseen("bl_final_vessel") {
        out[20] = 3.;
    }
    let Some(i) = row else {
        return out;
    };
    if g.state != State::SelectingHand
        || env.n_concealed()
        || g.hand.len() > env.hand_cap()
        || g.jokers.len() > env.joker_cap()
        || !env.blind_discards.is_empty()
        || g.hand.iter().any(|c| c.face_down || c.is_stone())
    {
        return out;
    }
    let positions = env.hand_perm().real_sorted(&SUBSETS[i].to_vec());
    let sub = Subset::from_positions(&positions).unwrap();
    let p = g.project_boss(&sub, unseen);
    let Some(blind) = g.blind.as_ref() else {
        return out;
    };
    let mut targets = g.blind_requirements().chips;
    targets[blind.kind as usize] = blind.chips;
    let target = targets[2];
    if !p.score.is_finite() || p.score < 0. || targets.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return out;
    }
    let capacity = (p.score * p.hands as f64).min(f64::MAX);
    out[3..10].copy_from_slice(&[
        (i + 1) as f32,
        p.conditional as u8 as f32,
        finite(p.score),
        finite(target),
        finite(p.score / target),
        p.hands as f32,
        finite(capacity),
    ]);
    out[10..16].copy_from_slice(&p.affected);
    if let Some(r) = p.flint_retention.filter(|v| v.is_finite()) {
        out[16] = 1.;
        out[17] = finite(r);
    }
    let log = capacity.ln_1p();
    let base = |ante| get_blind_amount(ante, g.scaling) * g.ante_scaling as f64;
    for offset in 0..3 {
        let j = blind.kind as usize + offset;
        let chips = if j < 3 {
            targets[j]
        } else {
            base(g.ante + 1) * [1., 1.5][j - 3]
        };
        out[21 + offset] = finite(log - chips.ln_1p());
    }
    for ante in g.ante..=8 {
        let chips = if ante == g.ante {
            target
        } else {
            base(ante) * 2.
        };
        out[24 + (ante - 1) as usize] = finite(log - chips.ln_1p());
    }
    out
}
