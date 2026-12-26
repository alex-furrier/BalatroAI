//! Sparse v3 rows. No changes to the v5 observation layout.
use crate::core::{EnvCore, Masks};
use crate::spec::{
    A_BUY, A_BUY_AND_USE, A_DISCARD, A_PICK_PACK_CARD, A_SELL_JOKER, A_USE_CONSUMABLE,
    MAX_JOKERS_R5, MAX_PACK, MAX_SHOP_CARDS, SHOP_VOUCHER_ROW,
};
use balatro_engine::game::{
    shop_preview::{
        discard,
        v3::{boss_sales, cash_use, Panel},
    },
    State,
};
use balatro_engine::item_gen::{center_set, GenCard};
use balatro_engine::preview::{rows_for_hand, Subset, SUBSETS};

// Native axes: 6 shelf + 5 pack + pure sale, crossed with no sale +
// 24 seller slots. Presence is explicit: a valid response can be all zeros.
pub const MARKET_SIZE: usize = 12 * 25 * 13;
pub const WIDTH: usize = MARKET_SIZE + crate::spec::N_SUB * 19;
const WIDTH_V32: usize = WIDTH + 2;
pub const WIDTH_V33: usize = WIDTH_V32 + MAX_JOKERS_R5 * 4;

pub fn packed(env: &EnvCore) -> Vec<f32> {
    pack(env, WIDTH)
}

pub fn packed_v32(env: &EnvCore) -> Vec<f32> {
    pack(env, WIDTH_V32)
}

/// v3.2 prefix followed by [seller, (relief, hands Δ, discards Δ, clear now)].
/// Relief is estimated log scoring capacity gained for Leaf, log target saved otherwise.
pub fn packed_v33(env: &EnvCore) -> Vec<f32> {
    let mut out = vec![0.; WIDTH_V33];
    fill_v33(env, &mut out);
    out
}

pub fn fill_v33(env: &EnvCore, out: &mut [f32]) {
    fill_v33_into(env, None, None, out);
}

pub fn fill_v33_masked(env: &EnvCore, real: &Masks, observed: &Masks, out: &mut [f32]) {
    fill_v33_into(env, Some(real), Some(observed), out);
}

fn fill_v33_into(env: &EnvCore, real: Option<&Masks>, observed: Option<&Masks>, out: &mut [f32]) {
    assert_eq!(out.len(), WIDTH_V33);
    out.fill(0.);
    fill(env, real, observed, out);
}

/// Separate from packed_v33: [valid, log2 margin, effective hands] for next
/// and visible boss, then base hands/discards and posted voucher deltas.
pub fn forecast_panel_v33(env: &EnvCore) -> [f32; 10] {
    if !forecast_available(env) {
        return [0.; 10];
    }
    let order = env.copier_phase_order(State::BlindSelect, &crate::core::Action::SelectBlind);
    env.forecast_cache
        .panel(&env.game, order.as_deref())
        .unwrap_or_default()
}

/// Appends disabled margin, positive gain / 8, predicted clear flip, and
/// predicted quarter-target loss. These are five-deal estimates, not actual
/// rescue eligibility (e.g. an active Bones and nonempty hand are required).
pub fn forecast_panel_v34(env: &EnvCore) -> [f32; 14] {
    if !forecast_available(env) {
        return [0.; 14];
    }
    let order = env.copier_phase_order(State::BlindSelect, &crate::core::Action::SelectBlind);
    env.forecast_cache
        .panel_v34(&env.game, order.as_deref())
        .unwrap_or_default()
}

pub(crate) fn market_move_deltas(env: &EnvCore) -> Option<std::sync::Arc<[Option<f32>]>> {
    if !matches!(env.game.state, State::Shop | State::PackOpen) || !forecast_available(env) {
        return None;
    }
    env.forecast_cache.move_deltas(
        &env.game,
        env.config.auto_order && env.config.copier_phase_swap,
        &|g| env.copier_phase_order_for(g, State::BlindSelect, &crate::core::Action::SelectBlind),
    )
}

fn forecast_available(env: &EnvCore) -> bool {
    let g = &env.game;
    !env.done
        && env.config.is_v5()
        && g.hand.len() <= env.hand_cap()
        && env.blind_discards.is_empty()
        && g.jokers.len() <= env.joker_cap()
        && g.consumables.len() <= env.cons_cap()
}

fn pack(env: &EnvCore, width: usize) -> Vec<f32> {
    let mut out = vec![0.; width];
    fill(env, None, None, &mut out);
    out
}

fn fill(env: &EnvCore, real: Option<&Masks>, observed: Option<&Masks>, out: &mut [f32]) {
    let (rows, margin) = market_panel(
        env,
        false,
        out.get_mut(WIDTH_V32..WIDTH_V33),
        real,
        observed,
    );
    if let (Some(panel), Some(value)) = (out.get_mut(WIDTH..WIDTH_V32), margin) {
        panel.copy_from_slice(&[1., value]);
    }
    for row in rows {
        let slot = match row[0] as usize {
            A_BUY if row[1] as usize == SHOP_VOUCHER_ROW => 11, // no-seller cell
            A_SELL_JOKER => 11,
            A_PICK_PACK_CARD => row[1] as usize + 6,
            _ => row[1] as usize,
        };
        let offset = (slot * 25 + (row[2] + 1.) as usize) * 13;
        out[offset] = row[0];
        out[offset + 1..offset + 13].copy_from_slice(&row[3..]);
    }
    for row in discard_rows(env, observed) {
        let offset = MARKET_SIZE + row[0] as usize * 19;
        out[offset..offset + 19].copy_from_slice(&row[1..]);
    }
}

pub fn market(env: &EnvCore) -> Vec<[f32; 15]> {
    market_panel(env, true, None, None, None).0
}

fn money(key: &str) -> bool {
    matches!(key, "c_hermit" | "c_temperance")
}

// Consumption only. BUY_AND_USE pays first; storage BUY is not a use.
fn cash_row(env: &EnvCore, verb: usize, slot: usize, key: &str, cost: f64) -> [f32; 15] {
    let facts =
        cash_use(&env.game, key, cost).expect("only deterministic money Tarots reach cash_row");
    let mut row = [0.; 15];
    row[..3].copy_from_slice(&[verb as f32, slot as f32, -1.]);
    row[10..13].copy_from_slice(&facts);
    row
}

fn market_panel(
    env: &EnvCore,
    inventory: bool,
    mut resources: Option<&mut [f32]>,
    real: Option<&Masks>,
    observed: Option<&Masks>,
) -> (Vec<[f32; 15]>, Option<f32>) {
    let mut out = vec![];
    let g = &env.game;
    if env.done
        || !env.config.is_v5()
        || env.n_concealed()
        || g.jokers.len() > env.joker_cap()
        || g.consumables.len() > env.cons_cap()
    {
        return (out, None);
    }
    // Only the sparse interface has an inventory axis. The packed policy
    // calculates inventory proceeds from its visible cash and sale facts.
    if inventory && g.consumables.iter().any(|c| money(&c.key)) {
        let m = env.masks();
        for (i, c) in g.consumables.iter().enumerate() {
            if money(&c.key) && m.consumable_use_at(i) {
                out.push(cash_row(env, A_USE_CONSUMABLE, i, &c.key, 0.));
            }
        }
    }
    if g.state == State::SelectingHand
        && g.hand.len() <= env.hand_cap()
        && env.blind_discards.is_empty()
        && g.blind
            .as_ref()
            .and_then(|b| b.boss.as_ref())
            .is_some_and(|b| !b.disabled && (b.key == "bl_final_leaf" || g.has_joker("j_luchador")))
    {
        let mut cold = None;
        let masks = observed.unwrap_or_else(|| cold.insert(env.obs_masks()));
        let perm = env.hand_perm();
        let plays: Vec<_> = SUBSETS[..rows_for_hand(g.hand.len())]
            .iter()
            .enumerate()
            .filter(|(i, _)| masks.build.allows(*i))
            .map(|(_, s)| {
                if perm.is_identity() {
                    *s
                } else {
                    Subset::from_positions(&perm.real_sorted(&s.to_vec())).unwrap()
                }
            })
            .collect();
        let sellers = (0..g.jokers.len()).filter(|&i| masks.joker_sell_at(i));
        let order_limit = env
            .config
            .auto_order
            .then_some(crate::core::AUTO_ORDER_EXHAUSTIVE);
        for (i, values, changes) in
            boss_sales(g, sellers, &plays, env.config.auto_card_order, order_limit)
        {
            if let Some(tail) = &mut resources {
                tail[i * 4..i * 4 + 4].copy_from_slice(&changes);
            }
            let mut row = [0.; 15];
            row[..3].copy_from_slice(&[A_SELL_JOKER as f32, i as f32, i as f32]);
            row[3..].copy_from_slice(&values);
            out.push(row);
        }
    }
    if super::shop_preview::unavailable(env) {
        return (out, None);
    }
    let pick = g.state == State::PackOpen;
    let mut cold = None;
    let m = real.unwrap_or_else(|| cold.insert(env.masks()));
    let moves = !env.config.auto_order && env.config.move_budget != 0;
    // Arcana packs can deal the entire stock. Legal money effects remain
    // available even when there is no public deal to score.
    let panel = Panel::with_order(g, env.config.auto_order);
    let sellers: Vec<_> = (0..g.jokers.len())
        .filter(|&s| m.joker_sell_at(s))
        .collect();
    let mut emit =
        |verb: usize,
         slot: usize,
         seller: Option<usize>,
         offer: Option<(&GenCard, Option<balatro_engine::card::Seal>)>| {
            if let Some((c, _)) = offer.filter(|(c, _)| money(&c.center_key)) {
                out.push(cash_row(
                    env,
                    verb,
                    slot,
                    &c.center_key,
                    if pick { 0. } else { c.cost as f64 },
                ));
            } else if let Some(values) = panel
                .as_ref()
                .and_then(|p| p.response(seller, offer, pick, moves))
            {
                let mut row = [0.; 15];
                row[..3].copy_from_slice(&[
                    verb as f32,
                    slot as f32,
                    seller.map_or(-1., |s| s as f32),
                ]);
                row[3..].copy_from_slice(&values);
                out.push(row);
            }
        };
    for &s in &sellers {
        emit(A_SELL_JOKER, s, Some(s), None);
    }
    let mut candidate = |slot: usize, c: &GenCard, seal| {
        let kind = center_set(&c.center_key);
        let (verb, legal) = if pick {
            (A_PICK_PACK_CARD, m.pack_pick[slot])
        } else if kind == Some("Planet") || money(&c.center_key) {
            (A_BUY_AND_USE, m.shop_buy_and_use[slot])
        } else {
            (A_BUY, m.shop_buy_at(slot))
        };
        if legal {
            emit(verb, slot, None, Some((c, seal)));
        } else if kind == Some("Joker") && g.jokers.len() as i64 >= g.joker_slots {
            for &s in &sellers {
                emit(verb, slot, Some(s), Some((c, seal)));
            }
        }
    };
    if pick {
        for (i, item) in g
            .pack
            .as_ref()
            .unwrap()
            .cards
            .iter()
            .take(MAX_PACK)
            .enumerate()
        {
            candidate(i, &item.card, item.seal);
        }
    } else {
        for (i, c) in g
            .shop
            .as_ref()
            .unwrap()
            .jokers
            .iter()
            .take(MAX_SHOP_CARDS)
            .enumerate()
        {
            candidate(i, c, None);
        }
        if let Some(v) = &g.shop.as_ref().unwrap().voucher {
            if m.shop_buy_at(SHOP_VOUCHER_ROW) {
                emit(A_BUY, SHOP_VOUCHER_ROW, None, Some((v, None)));
            }
        }
    }
    (out, panel.as_ref().map(Panel::next_margin))
}

pub fn discards(env: &EnvCore) -> Vec<[f32; 20]> {
    discard_rows(env, None)
}

fn discard_rows(env: &EnvCore, observed: Option<&Masks>) -> Vec<[f32; 20]> {
    let mut out = vec![];
    let g = &env.game;
    if env.done || !env.config.is_v5() || g.state != State::SelectingHand || g.challenge.is_some() {
        return out;
    }
    let perm = env.hand_perm();
    let mut cold = None;
    let m = observed.unwrap_or_else(|| cold.insert(env.masks().obs_space(perm)));
    if !m.action_type[A_DISCARD] {
        return out;
    }
    let [lo, hi] = m.select_bounds[1];
    let n = g.hand.len().min(env.hand_cap());
    let forced: Vec<_> = (0..n).filter(|&i| m.card_forced_at(i)).collect();
    let concealed = env.n_concealed()
        || g.blind
            .as_ref()
            .and_then(|b| b.boss.as_ref())
            .is_some_and(|b| b.key == "bl_final_acorn" && !b.disabled);
    for (i, s) in SUBSETS[..rows_for_hand(n)].iter().enumerate() {
        if !(lo..=hi).contains(&(s.len as i32)) {
            continue;
        }
        let cards = s.to_vec();
        if !cards.iter().all(|&k| k < n && m.card_at(k))
            || !forced.iter().all(|k| cards.contains(k))
        {
            continue;
        }
        let mut row = [0.; 20];
        row[0] = i as f32;
        if !concealed {
            row[1..].copy_from_slice(&discard::response(g, &perm.real_sorted(&cards)));
        }
        out.push(row);
    }
    out
}
