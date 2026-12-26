use super::{facts, EnvCore, State, MAX_CONS_R5, MAX_HAND_R5, MAX_PACK};
use crate::core::{HandPerm, Masks};
use balatro_engine::card::{Card, Edition, Enhancement, Seal, Suit};
use balatro_engine::consumables::{highlight_limits, planet_hand};
use balatro_engine::game::{shop_preview::v3::edit::EditBoard, Game};
use balatro_engine::preview::{base_subsets, Subset};

const COLS: usize = 15;
pub const WIDTH_V33: usize = (MAX_CONS_R5 + MAX_PACK) * MAX_HAND_R5 * COLS;

fn tiers(c: &Card) -> (f32, f32) {
    let enhancement = match c.enhancement {
        Enhancement::None => 0.,
        Enhancement::Stone => 0.5,
        _ => 1.,
    };
    let edition = match c.edition {
        None | Some(Edition::Negative) => 0.,
        Some(Edition::Foil) => 0.75,
        Some(Edition::Holo) => 1.,
        Some(Edition::Polychrome) => 1.5,
    };
    let seal = match c.seal {
        None => 0.,
        Some(Seal::Red) => 1.25,
        Some(_) => 1.,
    };
    (enhancement + edition, seal)
}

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

fn exact(g: &Game, perm: HandPerm, ordered: bool) -> Option<(f64, bool)> {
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
    best.map(|(s, clears)| ((1. + s).log2(), clears))
}

/// [16 pocket + 5 pack, 32 window destinations, 15]. Untargeted uses occupy
/// row zero. Optional multi-target uses describe one click, Death both clicks.
/// 0 present; 1 Δ rank / 14 (removed or Stone rank = 0);
/// 2 suit changed (binary); 3..4 signed Δ (enhancement + edition), Δ seal
/// tiers (removed = 0);
/// 5..7 Δ equal-rank pairs, Δ largest flush group, Blackboard blockers removed
/// (red non-wilds or Stone); 8 dollars gained; 9 HandType.index()+1 leveled
/// once (13 = all); 10 Death source window+1; 11 Δ cards in hand.
/// 12..14 valid, Δ best log2(1+score), Δ clears, over the native 218 base plays.
/// Pack edits have facts only: no hypothetical blind or unseen refill.
pub fn packed_v33(env: &EnvCore) -> Vec<f32> {
    let mut out = vec![0.; WIDTH_V33];
    fill_v33(env, &mut out);
    out
}

pub fn fill_v33(env: &EnvCore, out: &mut [f32]) {
    fill(env, None, out);
}

pub fn fill_v33_masked(env: &EnvCore, real: &Masks, out: &mut [f32]) {
    fill(env, Some(real), out);
}

fn fill(env: &EnvCore, real: Option<&Masks>, out: &mut [f32]) {
    assert_eq!(out.len(), WIDTH_V33);
    out.fill(0.);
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
        return;
    }
    let pack = g.pack.as_ref().filter(|_| g.state == State::PackOpen);
    if g.consumables.is_empty() && pack.is_none() {
        return;
    }
    let Some(board) = EditBoard::new(g) else {
        return;
    };
    let mut cold = None;
    let m = real.unwrap_or_else(|| cold.insert(env.masks()));
    let perm = env.hand_perm();
    let hand = &board.before().hand;
    let mut donors: Vec<_> = (0..hand.len()).collect();
    donors.sort_by_key(|&i| {
        let c = &hand[i];
        let (modifier, seal) = tiers(c);
        (
            (4. * (modifier + seal)) as u8,
            c.perma_bonus > 0.,
            if c.is_stone() { 0 } else { c.id },
        )
    });
    let ordered = env.config.ordered_targets && g.can_rearrange_hand();
    // Alternate the sampled member of each two-seat stratum using only visible ranks.
    let flip = hand
        .iter()
        .filter(|c| !c.is_stone())
        .fold(1, |bit, c| bit ^ (c.id as usize & 1));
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
    let before = groups(board.before());
    let mut baseline = None;
    let mut budget = if g.state == State::SelectingHand
        && g.blind.is_some()
        && !g.hand.is_empty()
        && !(env.config.auto_order && g.joker_order_hand_dependent())
    {
        4
    } else {
        0
    };
    // Probe Death's weakest and strongest destinations, then round-robin items.
    // Interleave front/back and edges/centre before revisiting any stratum.
    let first_death = clicks.iter().find(|c| c.2 == "c_death").map(|c| c.1);
    clicks.sort_by_key(|&(window, slot, _, targeted)| {
        let dest = perm.map(window);
        if Some(slot) == first_death
            && (donors.first() == Some(&dest) || donors.last() == Some(&dest))
        {
            return (0, slot);
        }
        let priority = if targeted && hand.len() >= 8 && window < 8 {
            [0, 4, 6, 2, 3, 7, 5, 1][window ^ flip]
        } else {
            window
        };
        (priority + 1 + usize::from(Some(slot) == first_death), slot)
    });
    for (window, slot, key, targeted) in clicks {
        let dest = perm.map(window);
        let mut targets = [dest, 0];
        let n = if key == "c_death" {
            let Some(&source) = donors
                .iter()
                .rev()
                .find(|&&i| i > dest || (ordered && i != dest))
            else {
                continue;
            };
            targets[1] = source;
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
            let old = facts(&hand[dest]);
            let edited = post.hand.iter().find(|c| c.sort_id == dest as u64 + 1);
            let new = edited.map_or([0.; 6], facts);
            r[1] = (new[0] - old[0]) / 14.;
            r[2] = f32::from(new[1] != old[1]);
            let (modifier, seal) = tiers(&hand[dest]);
            let (new_modifier, new_seal) = edited.map_or((0., 0.), tiers);
            r[3] = new_modifier - modifier;
            r[4] = new_seal - seal;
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
            let auto = env.config.auto_card_order;
            let Some((score, clears)) =
                *baseline.get_or_insert_with(|| exact(board.before(), perm, auto))
            else {
                budget = 0;
                continue;
            };
            budget -= 1;
            // A use clears Reach. Only forced seating survives on the new hand.
            if let Some((after, cleared)) =
                exact(&post, HandPerm::of_game(&post, MAX_HAND_R5), auto)
            {
                r[12] = 1.;
                r[13] = (after - score) as f32;
                r[14] = f32::from(cleared) - f32::from(clears);
            }
        }
    }
}
