//! On-demand, owned offer responses. Nothing is appended to old packed observations.
use crate::core::{extra_voucher_rows, EnvCore};
use crate::spec::{A_BUY, A_PICK_PACK_CARD, MAX_PACK, MAX_SHOP_CARDS, SHOP_VOUCHER_ROW};
use balatro_engine::game::{shop_preview::ReferenceBoard, State};
use balatro_engine::item_gen::{center_set, GenCard};
use numpy::{IntoPyArray, PyArray2, PyArrayMethods};
use pyo3::prelude::*;

pub const WIDTH: usize = 12;

pub fn market(env: &EnvCore) -> Vec<u8> {
    use balatro_engine::game::shop_preview::market_record;
    if unavailable(env) {
        return Vec::new();
    }
    let g = &env.game;
    let masks = env.masks();
    let mut offers = Vec::new();
    if g.state == State::Shop {
        for (slot, card) in g
            .shop
            .as_ref()
            .unwrap()
            .jokers
            .iter()
            .take(MAX_SHOP_CARDS)
            .enumerate()
        {
            if masks.shop_buy_at(slot) && center_set(&card.center_key) == Some("Joker") {
                offers.push((slot as u8, card));
            }
        }
    } else {
        for (slot, item) in g
            .pack
            .as_ref()
            .unwrap()
            .cards
            .iter()
            .take(MAX_PACK)
            .enumerate()
        {
            if masks.pack_pick[slot] && center_set(&item.card.center_key) == Some("Joker") {
                offers.push((slot as u8, &item.card));
            }
        }
    }
    market_record(g, &offers)
}

pub(crate) fn unavailable(env: &EnvCore) -> bool {
    let g = &env.game;
    env.done
        || !env.config.is_v5()
        || !matches!(g.state, State::Shop | State::PackOpen)
        || g.jokers.len() > env.joker_cap()
        || g.consumables.len() > env.cons_cap()
        || g.hand.len() > env.hand_cap()
        || !env.blind_discards.is_empty()
}

pub fn append(env: &EnvCore, lane: usize, out: &mut Vec<f64>) {
    if unavailable(env) {
        return;
    }
    let g = &env.game;
    let m = env.masks();
    let pick = g.state == State::PackOpen;
    let verb = if pick { A_PICK_PACK_CARD } else { A_BUY };
    let full = !pick && g.jokers.len() as i64 >= g.joker_slots && m.any_joker_sell();
    if !m.action_type[verb] && !full {
        return;
    }
    let Some(board) = ReferenceBoard::new(g) else {
        return;
    };
    let mut emit = |slot: usize, card: &GenCard, sold: Option<usize>| {
        if let Some(r) = board.offer(card, pick, sold) {
            out.extend_from_slice(&[
                lane as f64,
                verb as f64,
                slot as f64,
                sold.map_or(-1., |s| s as f64),
                f64::from(r.valid),
                r.dollars,
                r.joker_room as f64,
                r.consumable_room as f64,
            ]);
            out.extend_from_slice(&r.scores);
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
            if m.pack_pick[i] {
                emit(i, &item.card, None);
            }
        }
    } else {
        let shop = g.shop.as_ref().unwrap();
        for (i, c) in shop.jokers.iter().take(MAX_SHOP_CARDS).enumerate() {
            if m.shop_buy_at(i) {
                emit(i, c, None);
            }
            if full && center_set(&c.center_key) == Some("Joker") {
                for s in 0..g.jokers.len() {
                    if m.joker_sell_at(s) {
                        emit(i, c, Some(s));
                    }
                }
            }
        }
        for (i, c) in shop
            .voucher
            .iter()
            .map(|v| (SHOP_VOUCHER_ROW, v))
            .chain(extra_voucher_rows(shop, env.voucher_cap()))
        {
            if m.shop_buy_at(i) {
                emit(i, c, None);
            }
        }
    }
}

pub(crate) fn array<'py, 'a>(
    py: Python<'py>,
    lanes: impl Iterator<Item = &'a EnvCore>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut rows = Vec::new();
    for (i, env) in lanes.enumerate() {
        append(env, i, &mut rows);
    }
    let n = rows.len() / WIDTH;
    rows.into_pyarray(py).reshape([n, WIDTH])
}
