use super::{facts, EnvCore, State, MAX_CONS_R5, MAX_HAND_R5, MAX_PACK};
use crate::core::HandPerm;
use balatro_engine::card::Suit;
use balatro_engine::consumables::{highlight_limits, planet_hand};
use balatro_engine::game::{shop_preview::v3::edit::EditBoard, Game};
use balatro_engine::preview::{base_subsets, Subset};

const COLS: usize = 15;
pub const WIDTH_V33: usize = (MAX_CONS_R5 + MAX_PACK) * MAX_HAND_R5 * COLS;

fn groups(g: &Game) -> [f32; 3] {
    let mut ranks = [0; 15];
    let mut pairs = 0;
    let mut blockers = 0;
    let mut suits = [0; 4];
    let smeared = g.eval_ctx().smeared;
    for c in &g.hand {
        if !c.is_stone() {
            pairs += ranks[c.id as usize];
            ranks[c.id as usize] += 1;
        }
        let matches = |s| c.is_suit_flush_calc(s, smeared);
        blockers += i32::from(!matches(Suit::Clubs) && !matches(Suit::Spades));
        for suit in [Suit::Clubs, Suit::Spades, Suit::Hearts, Suit::Diamonds] {
            suits[suit as usize] += i32::from(matches(suit));
        }
    }
    [
        pairs as f32,
        *suits.iter().max().unwrap() as f32,
        blockers as f32,
    ]
}

fn exact(g: &Game, ordered: bool) -> Option<[f32; 3]> {
    // A use clears Reach. Recompute forced seating on the post-edit hand.
    let perm = HandPerm::of_game(g, MAX_HAND_R5);
    let mapped;
    let mut plays = base_subsets();
    if !perm.is_identity() {
        mapped = plays
            .iter()
            .map(|s| Subset::from_positions(&perm.real_sorted(&s.to_vec())).unwrap())
            .collect::<Vec<_>>();
        plays = &mapped;
    }
    let mut scores = Vec::new();
    if ordered {
        g.preview_rows_best_order(plays, &mut scores, false);
    } else {
        g.preview_rows(plays, &mut scores, false);
    }
    let mut best = None;
    for p in scores.into_iter().filter(|p| p.valid) {
        if p.luck_dependent || p.pre_scoring_random || !p.score.is_finite() || p.score < 0. {
            return None;
        }
        if best.is_none_or(|(s, _)| p.score > s) {
            best = Some((p.score, p.clears_blind));
        }
    }
    best.map(|(s, clears)| [1., (1. + s).log2() as f32, f32::from(clears)])
}

/// [16 pocket + 5 pack, 32 window destinations, 15]. Untargeted uses occupy
/// row zero. Optional multi-target uses describe one click, Death both clicks.
/// 0 present; 1..4 post-minus-pre rank (2..14), suit, enhancement, seal
/// (one-based: SHCD, None/Bonus/Mult/Wild/Glass/Steel/Stone/Gold/Lucky,
/// Gold/Red/Blue/Purple; absent/removed = 0, Stone rank/suit = 0);
/// 5..7 Δ equal-rank pairs, Δ largest flush group, Blackboard blockers removed
/// (red non-wilds or Stone); 8 dollars gained; 9 HandType.index()+1 leveled
/// once (13 = all); 10 Death source window+1; 11 Δ cards in hand.
/// 12..14 valid, best log2(1+score), clears, over the native 218 base plays.
/// Pack edits have facts only: no hypothetical blind or unseen refill.
pub fn packed_v33(env: &EnvCore) -> Vec<f32> {
    let mut out = vec![0.; WIDTH_V33];
    let g = &env.game;
    if env.done
        || !env.config.is_v5()
        || env.config.build.is_some()
        || env.n_concealed()
        || !env.blind_discards.is_empty()
        || g.hand.len() > env.hand_cap()
        || g.consumables.len() > env.cons_cap()
        || g.jokers.len() > env.joker_cap()
        || (g.state == State::PackOpen && g.pack.is_none())
    {
        return out;
    }
    let pack = g.pack.as_ref().filter(|_| g.state == State::PackOpen);
    if g.consumables.is_empty() && pack.is_none() {
        return out;
    }
    let Some(board) = EditBoard::new(g) else {
        return out;
    };
    let m = env.masks();
    let perm = env.hand_perm();
    let mut clicks = Vec::new();
    let mut add = |slot, key| {
        let targeted = highlight_limits(key).is_some();
        let count = if targeted { g.hand.len() } else { 1 };
        for window in 0..count {
            clicks.push((window, slot, key, targeted));
        }
    };
    for (i, c) in g.consumables.iter().enumerate() {
        if m.consumable_use_at(i) {
            add(i, c.key.as_str());
        }
    }
    if let Some(pack) = pack {
        for (i, c) in pack.cards.iter().take(MAX_PACK).enumerate() {
            if m.pack_pick[i] {
                add(MAX_CONS_R5 + i, c.card.center_key.as_str());
            }
        }
    }
    let before = groups(g);
    let mut budget = if g.state == State::SelectingHand
        && g.blind.is_some()
        && !g.hand.is_empty()
        && !(env.config.auto_order && g.joker_order_hand_dependent())
    {
        4
    } else {
        0
    };
    // Keep a coupled Death pair together, then share the remaining probes
    // across items before returning to additional destinations.
    clicks.sort_by_key(|&(window, slot, key, _)| {
        (
            if key == "c_death" && window < 2 {
                0
            } else {
                window + 1
            },
            slot,
        )
    });
    for (window, slot, key, targeted) in clicks {
        let dest = perm.map(window);
        let mut targets = [dest, 0];
        let n = if key == "c_death" {
            let source = window ^ 1;
            targets[1] = if env.config.ordered_targets && g.can_rearrange_hand() {
                perm.map(if source < g.hand.len() { source } else { 0 })
            } else {
                dest + 1
            };
            2
        } else {
            usize::from(targeted)
        };
        let pocket = (slot < MAX_CONS_R5).then_some(slot);
        let Some(post) = board.after(pocket, key, &targets[..n]) else {
            continue;
        };
        let offset = (slot * MAX_HAND_R5 + window) * COLS;
        let r = &mut out[offset..offset + COLS];
        r[0] = 1.;
        if targeted {
            let old = facts(&g.hand[dest]);
            let edited = post.hand.iter().find(|c| c.sort_id == dest as u64 + 1);
            let new = edited.map_or([0.; 6], facts);
            for (i, k) in [0, 1, 2, 4].into_iter().enumerate() {
                r[1 + i] = new[k] - old[k];
            }
            let after = groups(&post);
            r[5] = after[0] - before[0];
            r[6] = after[1] - before[1];
            r[7] = before[2] - after[2];
        }
        r[8] = (post.dollars - g.dollars) as f32;
        r[9] = if key == "c_black_hole" {
            13.
        } else {
            planet_hand(key).map_or(0., |h| (h.index() + 1) as f32)
        };
        if n == 2 {
            r[10] = (perm.unmap(targets[1]) + 1) as f32;
        }
        r[11] = post.hand.len() as f32 - g.hand.len() as f32;
        if budget > 0 && post.hand.len() <= env.hand_cap() {
            budget -= 1;
            if let Some(probe) = exact(&post, env.config.auto_card_order) {
                r[12..].copy_from_slice(&probe);
            }
        }
    }
    out
}
