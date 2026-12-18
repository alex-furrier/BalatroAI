//! Public facts at settled action boundaries. Never read the engine's private
//! boss tallies: a chain of Boss tags may have drawn unobserved intermediates.
use crate::spec::{MAX_DECK_MODS, MAX_DECK_MODS_X};
use crate::{catalog, core::EnvCore};
use balatro_engine::{card::Enhancement, compact, completion, content, game::State};
use std::collections::BTreeMap;

pub const MAX_BYTES: usize = 64 * 1024;

/// ABI 3 lanes start with 0x80 (unavailable) or 0x81 + draw count.
const ABSENT: u8 = 0x80;

#[derive(Debug, PartialEq)]
pub struct Facts {
    pub tempo: crate::tempo::Tempo,
    pub completion: Option<(u8, [f32; 16])>,
    /// Synthetic curriculum starts lack a witnessed prefix.
    pub history_known: bool,
    pub bosses_used: BTreeMap<u8, u32>,
    pub gros_michel_extinct: bool,
    pub last_fool: u16,
    pub planets: u16,
    pub pending_tags: Vec<u8>,
}

pub fn completion_odds(env: &EnvCore) -> Option<(u8, [f32; 16])> {
    let g = &env.game;
    if g.state != State::SelectingHand
        || env.n_concealed()
        || g.hand.len() > env.hand_cap()
        || g.jokers.len() > env.joker_cap()
        || g.hand.iter().any(|c| c.face_down)
    {
        return None;
    }
    let deck = &g.deck.cards;
    let k = if g.discards_left > 0 && g.hands_left > 0 {
        deck.len().min(2)
    } else {
        0
    };
    if k > 0 {
        // The physical pile excludes unseen discards whose identities are unknown.
        if !env.blind_discards.is_empty() {
            return None;
        }
        let v5 = env.config.is_v5();
        // R4 omits unseen debuffs. Never infer Wild status from a private
        // flag, or use joint card identities beyond the visible mod list.
        let mut mods = 0;
        for c in deck {
            if !v5 && c.enhancement == Enhancement::Wild {
                return None;
            }
            mods += usize::from(crate::core::is_modified(c) || (v5 && c.perma_bonus > 0.0));
        }
        if mods > MAX_DECK_MODS + if v5 { MAX_DECK_MODS_X } else { 0 } {
            return None;
        }
    }
    Some((k as u8, completion::odds(&g.hand, deck, k, g.eval_ctx())))
}

pub fn encode(
    env: &EnvCore,
    row: Option<usize>,
    actions: compact::Encoder,
    capacity: usize,
) -> Result<Vec<u8>, compact::Error> {
    let g = &env.game;
    let mut bosses = env.past_bosses.clone();
    if !env.next_ante_hidden_in_obs() {
        let count = bosses.entry(catalog::blind_id(&g.boss) as u8).or_default();
        *count = count.checked_add(1).ok_or("boss count overflow")?;
    }
    if bosses.contains_key(&0) {
        return Err("unknown boss");
    }
    let mut out = Vec::with_capacity(240);
    if let Some((k, odds)) = completion_odds(env) {
        out.push(ABSENT + 1 + k);
        for p in odds {
            out.extend(p.to_le_bytes());
        }
    } else {
        out.push(ABSENT);
    }
    out.push(0x93);
    for value in crate::tempo::vector(env, &bosses, row) {
        if !value.is_finite() {
            return Err("invalid boss tempo");
        }
        out.extend(value.to_le_bytes());
    }
    out.push(bosses.len() as u8);
    for (id, count) in bosses {
        out.push(id);
        out.extend(count.to_le_bytes());
    }
    out.push(g.witnessed_extinction as u8 | (u8::from(env.last_rung < 0) << 1));
    let last = match g.last_tarot_planet.as_deref() {
        None | Some("c_fool") => 0,
        Some(key) => {
            let id = catalog::catalog().id(key);
            if id == 0 {
                return Err("unknown Fool target");
            }
            u16::try_from(id).map_err(|_| "Fool ID overflow")?
        }
    };
    out.extend(last.to_le_bytes());
    let mut planets = 0u16;
    for key in &g.planets_used {
        let i = content::PLANETS
            .iter()
            .position(|p| p.key == key)
            .ok_or("unknown Planet")?;
        planets |= 1u16.checked_shl(i as u32).ok_or("planet overflow")?;
    }
    out.extend(planets.to_le_bytes());
    let tags = g.tags.iter().filter(|t| !t.triggered);
    out.extend(
        u16::try_from(tags.clone().count())
            .map_err(|_| "tag queue overflow")?
            .to_le_bytes(),
    );
    for tag in tags {
        out.push(catalog::tag_index(&tag.key).ok_or("unknown tag")? as u8);
    }
    let remaining = capacity
        .checked_sub(out.len())
        .ok_or("tier-c history capacity exceeded")?;
    out.extend(actions.finish(remaining)?);
    Ok(out)
}

pub fn decode(mut bytes: &[u8]) -> Result<(Facts, &[u8]), compact::Error> {
    let completion = match *bytes.split_off_first().ok_or("missing completion header")? {
        ABSENT => None,
        tag @ 0x81..=0x83 => {
            let mut odds = [0.; 16];
            for p in &mut odds {
                *p = f32::from_le_bytes(
                    bytes
                        .split_off(..4)
                        .ok_or("missing odds")?
                        .try_into()
                        .unwrap(),
                );
                if !(0.0..=1.0).contains(p) {
                    return Err("invalid odds");
                }
            }
            Some((tag - ABSENT - 1, odds))
        }
        _ => return Err("invalid completion header"),
    };
    if bytes.split_off_first() != Some(&0x93) {
        return Err("missing ABI 3 tempo");
    }
    let mut tempo = [0.; crate::tempo::FIELDS.len()];
    for v in &mut tempo {
        *v = f32::from_le_bytes(
            bytes
                .split_off(..4)
                .ok_or("missing tempo")?
                .try_into()
                .unwrap(),
        );
        if !v.is_finite() {
            return Err("invalid boss tempo");
        }
    }
    let mut bosses_used = BTreeMap::new();
    let n = bytes.split_off_first().ok_or("missing history")?;
    for _ in 0..*n {
        let id = *bytes.split_off_first().ok_or("missing boss")?;
        let count = u32::from_le_bytes(
            bytes
                .split_off(..4)
                .ok_or("missing count")?
                .try_into()
                .unwrap(),
        );
        if id == 0
            || id as usize > content::BLINDS.len()
            || count == 0
            || bosses_used.insert(id, count).is_some()
        {
            return Err("invalid boss history");
        }
    }
    let [flags, a, b, c, d, e, f]: [u8; 7] = bytes
        .split_off(..7)
        .ok_or("missing facts")?
        .try_into()
        .unwrap();
    let pending_tags = bytes
        .split_off(..u16::from_le_bytes([e, f]) as usize)
        .ok_or("missing tags")?
        .to_vec();
    Ok((
        Facts {
            tempo,
            completion,
            bosses_used,
            history_known: flags & 2 != 0,
            gros_michel_extinct: flags & 1 != 0,
            last_fool: u16::from_le_bytes([a, b]),
            planets: u16::from_le_bytes([c, d]),
            pending_tags,
        },
        bytes,
    ))
}
