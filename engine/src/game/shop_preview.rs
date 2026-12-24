//! Conditional responses, not predictions of the next deal. Never clone the live Game.
use super::{Game, State};
use crate::card::{Card, Enhancement, Seal, Suit};
use crate::hand_eval::HAND_TYPES;
use crate::item_gen::{Edition, GenCard, center_set};
use crate::preview::{Prep, Scratch, Subset};
use crate::rng::BalatroRng;
use std::sync::LazyLock;

// A constant empty workspace. Neither a live RNG nor a private history enters a branch.
static EMPTY: LazyLock<Game> = LazyLock::new(|| {
    let mut g = Game::new_run("REFERENCE");
    g.rng = BalatroRng::new_preview();
    g.item_ctx = crate::item_gen::GameCtx::new();
    g.deck.cards.clear();
    g.state = State::Shop;
    g
});

pub struct ReferenceBoard {
    board: Game,
    base: [f64; 4],
}

#[derive(Debug, Default)]
pub struct Response {
    pub valid: bool,
    pub dollars: f64,
    pub joker_room: i64,
    pub consumable_room: i64,
    pub scores: [f64; 4],
}

mod market;
pub mod v3;
pub mod discard;
pub use market::market_record;

fn scores(g: &Game) -> [f64; 4] {
    probes::<4>(g).map(|p| (1. + p.score).log10())
}

fn probes<const N: usize>(g: &Game) -> [crate::preview::PlayPreview; N] {
    let mut prep = Prep::new(g, None);
    prep.actions = false;
    prep.hands_left = g.round_resets_hands.saturating_sub(1);
    prep.discards_left = g.round_resets_discards;
    let mut scratch = Scratch::new(&prep.levels);
    let mut rng = BalatroRng::new_preview();
    let mut hand = [Card::new(7, Suit::Spades); 5];
    let suits = [
        Suit::Spades,
        Suit::Hearts,
        Suit::Clubs,
        Suit::Diamonds,
        Suit::Spades,
    ];
    let fixed: [&[i32]; 4] = [&[10, 7], &[13, 7], &[10, 13, 10, 13, 7], &[9, 9, 13]];
    std::array::from_fn(|i| {
        let (ranks, flush, played) = if i < 4 {
            (fixed[i], false, fixed[i].len() - 1)
        } else {
            let (ranks, flush) = market::modal(g);
            (ranks, flush, ranks.len())
        };
        for (k, &rank) in ranks.iter().enumerate() {
            hand[k] = Card::new(rank, if flush { Suit::Spades } else { suits[k] });
            hand[k].sort_id = k as u64 + 1;
            hand[k].unique_val = 1. - hand[k].sort_id as f64 / 1603301.;
        }
        if i == 3 {
            hand[2].enhancement = Enhancement::Steel;
            hand[2].seal = Some(Seal::Red);
        }
        let sub = Subset::from_positions(&[0, 1, 2, 3, 4][..played]).unwrap();
        prep.run_on(&hand[..ranks.len()], &mut scratch, &mut rng, &sub, 0)
    })
}

impl ReferenceBoard {
    pub fn new(g: &Game) -> Option<Self> {
        let board = Self::public_board(g)?;
        let base = scores(&board);
        Some(Self { board, base })
    }

    fn public_board(g: &Game) -> Option<Game> {
        if !matches!(g.state, State::Shop | State::PackOpen) { return None; }
        Self::visible_board(g)
    }

    fn visible_board(g: &Game) -> Option<Game> {
        if g.challenge.is_some()
            || g.blind
                .as_ref()
                .and_then(|b| b.boss.as_ref())
                .is_some_and(|b| b.key == "bl_final_acorn")
            || g.hand.iter().any(|c| c.face_down)
        {
            return None;
        }
        let mut b = EMPTY.clone();
        b.jokers.clone_from(&g.jokers);
        b.joker_meta.clone_from(&g.joker_meta);
        b.consumables.clone_from(&g.consumables);
        for (i, j) in b.jokers.iter_mut().enumerate() {
            j.sort_id = i as u64 + 1;
        }
        for (i, c) in b.consumables.iter_mut().enumerate() {
            c.sort_id = i as u64 + 1;
        }
        b.joker_slots = g.joker_slots;
        b.consumable_slots = g.consumable_slots;
        b.dollars = g.dollars;
        b.bankrupt_at = g.bankrupt_at;
        b.no_interest = g.no_interest;
        b.interest_cap = g.interest_cap;
        b.interest_amount = g.interest_amount;
        b.ante = g.ante;
        b.deck_id = g.deck_id;
        b.starting_deck_size = g.starting_deck_size;
        b.round_resets_hands = g.round_resets_hands;
        b.round_resets_discards = g.round_resets_discards;
        b.hands_left = b.round_resets_hands;
        b.discards_left = b.round_resets_discards;
        b.hands_played_total = g.hands_played_total;
        b.skips = g.skips;
        b.prob_normal = g.prob_normal;
        b.tarot_used_total = g.tarot_used_total;
        b.levels = g.levels.clone();
        for h in HAND_TYPES {
            b.levels.get_mut(h).played_this_round = 0;
        }
        b.item_ctx
            .used_vouchers
            .clone_from(&g.item_ctx.used_vouchers);
        b.item_ctx.discount_percent = g.item_ctx.discount_percent;
        // The scorer reads only public full-deck tallies. Construct interchangeable
        // representatives; no rank, suit, order or actual next card survives.
        let mut counts = [0usize; 4];
        for c in g.deck.cards.iter().chain(&g.discard_pile) {
            counts[match c.enhancement {
                Enhancement::None => 0,
                Enhancement::Stone => 1,
                Enhancement::Steel => 2,
                _ => 3,
            }] += 1;
        }
        for (n, e) in counts.into_iter().zip([
            Enhancement::None,
            Enhancement::Stone,
            Enhancement::Steel,
            Enhancement::Bonus,
        ]) {
            let mut c = Card::new(2, Suit::Clubs);
            c.enhancement = e;
            b.deck.cards.extend(std::iter::repeat_n(c, n));
        }
        // A targeted pack response uses the minimum legal prefix of the visible hand.
        for (i, c) in g.hand.iter().enumerate() {
            let mut public = if c.is_stone() {
                Card::new(2, Suit::Clubs)
            } else {
                Card::new(c.id, c.suit)
            };
            public.sort_id = i as u64 + 1;
            public.enhancement = c.enhancement;
            public.edition = c.edition;
            public.seal = c.seal;
            b.hand.push(public);
        }
        b.next_card_index = b.hand.len() as u64;
        // Only targets printed on owned or currently offered Jokers are public.
        let visible = |key: &str| {
            g.jokers.iter().any(|j| j.kind.key() == key)
                || g.shop
                    .as_ref()
                    .is_some_and(|s| s.jokers.iter().any(|c| c.center_key == key))
                || g.pack
                    .as_ref()
                    .is_some_and(|p| p.cards.iter().any(|c| c.card.center_key == key))
        };
        if visible("j_idol") {
            b.idol_card = g.idol_card;
        }
        if visible("j_ancient") {
            b.ancient_suit = g.ancient_suit;
        }
        Some(b)
    }

    /// None means the transaction cannot be completed. Unsupported or random
    /// effects have an explicit invalid row, never a sampled outcome.
    pub fn offer(&self, card: &GenCard, pick: bool, sold: Option<usize>) -> Option<Response> {
        let before = &self.board;
        let mut b = before.clone();
        let key = card.center_key.as_str();
        let kind = center_set(key).unwrap_or("Default");
        if let Some(i) = sold {
            if pick || kind != "Joker" || !b.sell_joker(i) {
                return None;
            }
            if b.rng.preview_draws() > 0 {
                return Some(Response::default());
            }
        }
        let price = if pick { 0. } else { card.cost as f64 };
        if price > b.dollars - b.bankrupt_at && (price > 0. || kind == "Voucher") {
            return None;
        }
        let mut item = card.clone();
        item.seq = b.jokers.len() as u64 + 1;
        match kind {
            "Joker" => {
                let grace = i64::from(item.edition == Some(Edition::Negative));
                if b.jokers.len() as i64 >= b.joker_slots + grace {
                    return None;
                }
                b.add_joker_from_gencard(&item);
            }
            "Voucher" => {
                // No live shop on scratch: Overstock cannot generate future offers.
                b.item_ctx.used_vouchers.insert(key.to_owned());
                b.apply_voucher(key);
            }
            "Tarot" | "Spectral" | "Planet" if pick => {
                let n = match crate::consumables::highlight_limits(key) {
                    Some((_, min)) if min <= b.hand.len() => min,
                    _ if kind == "Planet"
                        || matches!(key, "c_black_hole" | "c_hermit" | "c_temperance") =>
                    {
                        0
                    }
                    _ => return Some(Response::default()),
                };
                b.apply_consumable_use(key, &[0, 1, 2][..n]);
            }
            "Tarot" | "Spectral" | "Planet" => b.add_consumable_card(&item),
            _ => {
                let mut c = Card::new(2, Suit::Clubs);
                c.enhancement = match key {
                    "c_base" => Enhancement::None,
                    "m_stone" => Enhancement::Stone,
                    "m_steel" => Enhancement::Steel,
                    _ => Enhancement::Bonus,
                };
                b.deck.cards.push(c);
                b.dispatch_playing_card_added(1);
            }
        }
        b.dollars -= price;
        let after = scores(&b);
        let delta = std::array::from_fn(|i| after[i] - self.base[i]);
        if !delta.iter().all(|x| x.is_finite()) || b.rng.preview_draws() > 0 {
            return Some(Response::default());
        }
        Some(Response {
            valid: true,
            dollars: b.dollars - before.dollars,
            joker_room: b.joker_slots - before.joker_slots + before.jokers.len() as i64
                - b.jokers.len() as i64,
            consumable_room: b.consumable_slots as i64 - before.consumable_slots as i64
                + before.consumables.len() as i64
                - b.consumables.len() as i64,
            scores: delta,
        })
    }
}
