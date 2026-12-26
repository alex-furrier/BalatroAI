//! Public opportunities at settled action boundaries, not predictions of the next draw.
//! Shelf [6,8] in native order, only for affordable Tarot/Spectral BUY or BUY_USE:
//! 0 immediate Hermit/Temperance payout /20 (BUY_USE only); 1 signed Hanged Man
//! removal ceiling or Cryptid additions /2; 2..=4 independent presence of enhanced,
//! edition, sealed donors (Death/Cryptid; not necessarily the same card or drawable);
//! 5 Strength peak rank gain ceiling /8, base suit gain ceiling /owned, unenhanced
//! or unsealed target fraction, or Emperor/Priestess immediate spawn capacity /2;
//! 6 BUY_USE legal; 7 BUY legal. Hanged Man may also remove only one card.
//! Pool [4]: mean direct payout /20 (no sale), frequencies of Strength/Death/Hanged
//! and enhancement Tarots, free slots /4. Fool identity stays in Tier C history.
use crate::{
    core::{EnvCore, Masks},
    spec::{A_BUY, A_BUY_AND_USE, MAX_PACK, MAX_SHOP_CARDS},
};
use balatro_engine::{
    card::{Enhancement, Suit},
    consumables::{consumable_set, ConsumableSet},
    game::{Game, State},
    item_gen::visit_tarot_pool,
};

pub const SHOP_WIDTH: usize = MAX_SHOP_CARDS * 8;
pub const POOL_WIDTH: usize = 4;

fn enhances(key: &str) -> bool {
    matches!(
        key,
        "c_magician"
            | "c_empress"
            | "c_heirophant"
            | "c_lovers"
            | "c_chariot"
            | "c_justice"
            | "c_devil"
            | "c_tower"
    )
}

fn temperance(g: &Game) -> f64 {
    (0..g.joker_meta.len().min(g.jokers.len()))
        .map(|i| g.joker_sell_value(i))
        .sum::<f64>()
        .min(50.)
}

fn pool_facts(g: &Game, sales: f64, pool: &mut [f32]) {
    let showman = g.joker_meta.iter().any(|m| m.key == "j_ring_master");
    // Removing a duplicate can clear the mark even while a shelf copy remains.
    // Never treat an unobserved mark (e.g. a future pack) as a blocker.
    let pack = g.pack.as_ref().filter(|_| g.state == State::PackOpen);
    let shelf = g
        .shop
        .as_ref()
        .filter(|_| g.state == State::Shop || pack.is_some_and(|p| p.interrupt == State::Shop));
    let blocked = |key: &str| {
        if showman {
            return false;
        }
        if g.consumables.iter().any(|c| c.key == key) {
            return true;
        }
        let visible = shelf.is_some_and(|s| {
            s.jokers
                .iter()
                .take(MAX_SHOP_CARDS)
                .any(|c| c.center_key == key)
        }) || pack.is_some_and(|p| {
            p.cards
                .iter()
                .take(MAX_PACK)
                .any(|c| c.card.center_key == key)
        });
        visible && g.item_ctx.used_jokers.contains(key)
    };
    let mut count = 0.;
    visit_tarot_pool(&g.item_ctx, blocked, |key| {
        count += 1.;
        match key {
            "c_hermit" => pool[0] += g.dollars.clamp(0., 20.) as f32 / 20.,
            "c_temperance" => pool[0] += sales as f32 / 20.,
            "c_death" | "c_hanged_man" | "c_strength" => pool[1] += 1.,
            _ if enhances(key) => pool[2] += 1.,
            _ => (),
        }
    });
    for x in &mut pool[..3] {
        *x /= count;
    }
}

#[derive(Default)]
struct Deck {
    n: usize,
    enhanced: usize,
    edition: bool,
    sealed: usize,
    ranks: [usize; 13],
    suits: [usize; 4],
}

impl Deck {
    fn owned(g: &Game) -> Self {
        let mut d = Self::default();
        for c in g.deck.cards.iter().chain(&g.hand).chain(&g.discard_pile) {
            d.n += 1;
            d.enhanced += usize::from(c.enhancement != Enhancement::None);
            d.edition |= c.edition.is_some();
            d.sealed += usize::from(c.seal.is_some());
            if !c.is_stone() {
                d.ranks[(c.id - 2) as usize] += 1;
                d.suits[c.suit as usize] += 1;
            }
        }
        d
    }

    fn opportunity(&self, key: &str) -> f32 {
        let n = self.n.max(1) as f32;
        let suit = match key {
            "c_star" => Suit::Diamonds,
            "c_moon" => Suit::Clubs,
            "c_sun" => Suit::Hearts,
            "c_world" => Suit::Spades,
            "c_strength" => {
                let peak = *self.ranks.iter().max().unwrap();
                let promoted = self
                    .ranks
                    .iter()
                    .enumerate()
                    .map(|(i, &r)| self.ranks[(i + 1) % 13] + r.min(2))
                    .max()
                    .unwrap();
                return (promoted - peak) as f32 / 8.;
            }
            "c_talisman" | "c_deja_vu" | "c_trance" | "c_medium" => {
                return (self.n - self.sealed) as f32 / n
            }
            _ if enhances(key) => return (self.n - self.enhanced) as f32 / n,
            _ => return 0.,
        };
        (self.suits.iter().sum::<usize>() - self.suits[suit as usize]).min(3) as f32 / n
    }
}

pub fn fill_masked(env: &EnvCore, real: &Masks, shop: &mut [f32], pool: &mut [f32]) {
    assert_eq!(shop.len(), SHOP_WIDTH);
    assert_eq!(pool.len(), POOL_WIDTH);
    shop.fill(0.);
    pool.fill(0.);
    let g = &env.game;
    if env.done
        || !env.config.is_v5()
        || env.config.build.is_some()
        || env.n_concealed()
        || g.consumables.len() > env.cons_cap()
        || g.jokers.len() > env.joker_cap()
    {
        return;
    }
    // No pending creators survive an action boundary. A shelf source is not
    // in the tray; owned Negative slots are already included in the live limit.
    let free = g.consumable_slots.saturating_sub(g.consumables.len());
    pool[3] = free as f32 / 4.;
    let sales = temperance(g);
    pool_facts(g, sales, pool);
    let Some(shelf) = g.shop.as_ref().filter(|_| g.state == State::Shop) else {
        return;
    };
    let mut owned = None;
    for (i, (c, row)) in shelf
        .jokers
        .iter()
        .zip(shop.chunks_exact_mut(8))
        .enumerate()
    {
        let buy = real.action_type[A_BUY] && real.shop_buy[i];
        let use_now = real.action_type[A_BUY_AND_USE] && real.shop_buy_and_use[i];
        let key = c.center_key.as_str();
        if !(buy || use_now)
            || !matches!(
                consumable_set(key),
                Some(ConsumableSet::Tarot | ConsumableSet::Spectral)
            )
        {
            continue;
        }
        row[6] = u8::from(use_now) as f32;
        row[7] = u8::from(buy) as f32;
        match key {
            "c_hermit" if use_now => {
                row[0] = (g.dollars - c.cost as f64).clamp(0., 20.) as f32 / 20.
            }
            "c_temperance" if use_now => {
                // Inflation reprices Jokers before the use resolves.
                let payout = if g.challenge_rule("inflation") {
                    let mut paid = g.clone();
                    paid.item_ctx.inflation += 1.;
                    temperance(&paid)
                } else {
                    sales
                };
                row[0] = payout as f32 / 20.;
            }
            "c_emperor" | "c_high_priestess" if use_now => row[5] = free.min(2) as f32 / 2.,
            _ if buy => {
                let d = owned.get_or_insert_with(|| Deck::owned(g));
                match key {
                    "c_hanged_man" => row[1] = -(d.n.min(2) as f32) / 2.,
                    "c_death" | "c_cryptid" if d.n > usize::from(key == "c_death") => {
                        row[1] = u8::from(key == "c_cryptid") as f32;
                        row[2] = u8::from(d.enhanced > 0) as f32;
                        row[3] = u8::from(d.edition) as f32;
                        row[4] = u8::from(d.sealed > 0) as f32;
                    }
                    _ => row[5] = d.opportunity(key),
                }
            }
            _ => (),
        }
    }
}
