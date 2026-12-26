//! Current-hand counterplay only. No sampled deal or private draw on sale.
use super::{Game, ReferenceBoard, WIDTH, identity, public_card, upkeep};
use crate::game::{BlindKind, State, get_blind_amount, round_cleared};
use crate::preview::Subset;

// Public play estimate (Misprint midpoint, luck-free triggers), not a sampled score.
fn best(g: &Game, plays: &[Subset], ordered: bool) -> Option<f64> {
    let mut rows = Vec::new();
    if ordered {
        g.preview_rows_best_order(plays, &mut rows, false);
    } else {
        g.preview_rows(plays, &mut rows, false);
    }
    rows.iter()
        .filter(|p| p.valid)
        .map(|p| p.score)
        .reduce(f64::max)
        .filter(|v| v.is_finite())
}

/// The caller supplies legal sellers and the public selection window. Only
/// Verdant Leaf sacrifices and active Luchador sales change the boss here.
/// Returns seller, v3 score/economy row, and v3.3 relief, hands, discards, clear-now.
pub fn boss_sales(
    g: &Game,
    sellers: impl Iterator<Item = usize>,
    plays: &[Subset],
    ordered: bool,
    order_limit: Option<usize>,
) -> Vec<(usize, [f32; WIDTH], [f32; 4])> {
    let mut rows = vec![];
    let Some(blind) = g.blind.as_ref().filter(|b| b.kind == BlindKind::Boss) else {
        return rows;
    };
    let Some(boss) = blind.boss.as_ref().filter(|b| !b.disabled) else {
        return rows;
    };
    let Some(mut board) = ReferenceBoard::visible_board(g) else {
        return rows;
    };
    board.state = State::SelectingHand;
    board.blind = Some(blind.clone());
    board.blind_on_deck = BlindKind::Boss;
    board.levels.clone_from(&g.levels);
    board.hands_left = g.hands_left;
    board.discards_left = g.discards_left;
    board.hands_played_this_round = g.hands_played_this_round;
    board.discards_used = g.discards_used;
    board.hand_size = g.hand_size;
    board.most_played = g.most_played;
    board.chips = g.chips;
    // The macro uses rank and suit, not just enhancement totals. Rebuild
    // its public pool in canonical order, never using physical draw order.
    if order_limit.is_some() {
        board.deck.cards = g
            .deck
            .cards
            .iter()
            .chain(&g.discard_pile)
            .map(public_card)
            .collect();
        board.deck.cards.sort_by_key(identity);
        for (i, card) in board.deck.cards.iter_mut().enumerate() {
            card.sort_id = (board.hand.len() + i + 1) as u64;
        }
    }
    board.discard_pile = board.deck.cards.split_off(g.deck.cards.len());
    for (card, live) in board.hand.iter_mut().zip(&g.hand) {
        card.debuff = live.debuff;
        card.forced_selection = live.forced_selection;
        card.perma_bonus = live.perma_bonus;
    }
    let Some(pre) = best(&board, plays, ordered) else {
        return rows;
    };
    let base = (1. + pre).log2();
    let capacity = |score: f64| (1. + g.hands_left as f64 * score).log2();
    let remaining = |target: f64| (1. + (target - g.chips).max(0.)).log2();
    let before = remaining(blind.chips);
    for i in sellers {
        let j = &board.jokers[i];
        if boss.key != "bl_final_leaf" && (j.kind.key() != "j_luchador" || j.debuff) {
            continue;
        }
        let mut after = board.clone();
        // Disable can draw (Manacle). Evaluate only the known cards; keep
        // the anonymous deck counts for scoring, never score drawn stand-ins.
        let pile = std::mem::take(&mut after.deck.cards);
        if !after.sell_joker(i) || after.rng.preview_draws() != 0 {
            continue;
        }
        after.deck.cards = pile;
        // Like EnvCore::auto_order_after: a sale changes the Joker set, so
        // apply the macro first and then the visible-hand copier search.
        if let Some(limit) = order_limit.filter(|_| after.jokers.len() >= 2) {
            if let Some(choice) = after
                .best_joker_order_macro_with(limit)
                .filter(|c| c.changed)
            {
                after.apply_joker_order(&choice.order);
            }
            if after.state == State::SelectingHand
                && after.joker_order_hand_dependent()
                && let Some(choice) = after
                    .best_joker_order_for_hand_with(limit)
                    .filter(|c| c.changed)
            {
                after.apply_joker_order(&choice.order);
            }
        }
        let Some(active) = after.blind.as_ref() else {
            continue;
        };
        let Some(post) = best(&after, plays, ordered) else {
            continue;
        };
        let abs = (1. + post).log2();
        let delta = abs - base;
        let required = remaining(active.chips);
        let relief = if boss.key == "bl_final_leaf" {
            capacity(post) - capacity(pre)
        } else {
            before - required
        };
        let (rent, interest) = upkeep(&after);
        let margin = |ante| {
            abs - (1. + 2. * get_blind_amount(ante, g.scaling) * g.ante_scaling as f64).log2()
        };
        rows.push((
            i,
            [
                delta,
                delta,
                delta,
                abs,
                abs - required,
                margin(8),
                margin(12),
                after.dollars,
                interest - upkeep(&board).1,
                rent,
                0.,
                delta.max(0.),
            ]
            .map(|v| v as f32),
            [
                relief as f32,
                after.hands_left as f32 - board.hands_left as f32,
                after.discards_left as f32 - board.discards_left as f32,
                f32::from(round_cleared(g.chips, active.chips)),
            ],
        ));
    }
    rows
}
