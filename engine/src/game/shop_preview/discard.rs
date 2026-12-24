//! Run the engine discard hooks on public selected cards only. No refill, random
//! Tarot identities, live deck order, live RNG, or concealed card values.
use super::{EMPTY, Game, Seal};
use crate::hand_eval::{EvalContext, HAND_TYPES, evaluate_poker_hand};

fn counters(g: &Game) -> [f32; 8] {
    let mut v = [0.; 8];
    for j in &g.jokers {
        match j.kind.key() {
            "j_castle" => v[0] += j.chips,
            "j_hit_the_road" => v[1] += j.x_mult,
            "j_green_joker" => v[2] += j.mult,
            "j_ramen" => v[3] += j.x_mult,
            "j_yorick" => {
                v[4] += j.chips;
                v[5] += j.x_mult;
            }
            "j_caino" => v[6] += j.x_mult,
            "j_glass" => v[7] += j.x_mult,
            _ => (),
        }
    }
    v.map(|x| x as f32)
}

/// [known, cash, destroyed, purple, hand type + 1, levels, 8 counters,
/// Arm, Eye, Mouth, Ox, Psychic]. Boss flags are post-highlight values.
pub fn response(g: &Game, pos: &[usize]) -> [f32; 19] {
    let mut row = [0.; 19];
    if pos.is_empty() || pos.iter().any(|&i| g.hand[i].face_down) {
        return row;
    }
    row[0] = 1.;
    let mut b = EMPTY.clone();
    b.jokers.clone_from(&g.jokers);
    b.joker_meta.clone_from(&g.joker_meta);
    b.levels.clone_from(&g.levels);
    b.discards_used = g.discards_used;
    b.dollars = g.dollars;
    b.mail_rank_id = g.mail_rank_id;
    b.castle_suit = g.castle_suit;
    let mut room = g.consumable_slots.saturating_sub(g.consumables.len());
    for &i in pos {
        let mut c = g.hand[i];
        if c.seal == Some(Seal::Purple) {
            if !c.debuff && room > 0 {
                row[3] += 1.;
                room -= 1;
            }
            c.seal = None;
        }
        b.hand.push(c);
    }
    if let Some(mut boss) = g.blind.as_ref().and_then(|b| b.boss.clone()) {
        let h = evaluate_poker_hand(&b.hand, EvalContext::default())
            .top
            .unwrap();
        boss.debuff_hand_check(pos.len(), h, g.levels.get(h).level, g.most_played);
        if let Some(i) = ["bl_arm", "bl_eye", "bl_mouth", "bl_ox", "bl_psychic"]
            .iter()
            .position(|k| *k == boss.key)
        {
            row[14 + i] = u8::from(boss.triggered) as f32;
        }
    }
    let before = counters(&b);
    row[2] = b
        .run_discard_flow(&[0, 1, 2, 3, 4][..pos.len()], false)
        .len() as f32;
    row[1] = (b.dollars - g.dollars) as f32;
    for (i, h) in HAND_TYPES.iter().enumerate() {
        let change = b.levels.get(*h).level - g.levels.get(*h).level;
        if change > 0 {
            row[4] = (i + 1) as f32;
            row[5] = change as f32;
        }
    }
    for (i, v) in counters(&b).iter().enumerate() {
        row[6 + i] = *v - before[i];
    }
    row
}
