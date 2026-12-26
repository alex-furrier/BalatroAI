//! Five common public deals. Each probe scores one natural play, never a rollout.
use super::*;
use crate::game::State;
use crate::preview::{SUBSET_SLOTS, SUBSETS, rows_for_hand};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Mutex;

const N: usize = 5;

#[derive(Default)]
pub struct ForecastCache(Mutex<Option<(u64, [f32; 14])>>);

// A snapshot or what-if world owns a fresh slot, not the source lane's lock.
impl Clone for ForecastCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

// Fingerprint only the canonical board. In particular, never key on the live
// Game's RNG, sort IDs, order of the draw pile, or unrevealed targets.
// The posted resource voucher affects cols 8–9. Other offers, affordability
// and reroll eligibility are action facts, not inputs to either projection.
fn fingerprint(
    b: &Game,
    goals: [f64; 3],
    voucher: Option<&str>,
    order: Option<&[usize]>,
    paired: bool,
) -> u64 {
    let mut h = DefaultHasher::new();
    paired.hash(&mut h);
    order.hash(&mut h);
    goals.map(f64::to_bits).hash(&mut h);
    voucher.hash(&mut h);
    b.boss.hash(&mut h);
    (
        b.blind_on_deck as u8,
        b.ante,
        b.deck_id,
        b.starting_deck_size,
        b.hand_size,
        b.round_resets_hands,
        b.round_resets_discards,
        b.joker_slots,
        b.consumable_slots,
    )
        .hash(&mut h);
    (
        b.dollars.to_bits(),
        b.prob_normal.to_bits(),
        b.tarot_used_total,
        b.skips,
        b.hands_played_total,
        b.idol_card,
        b.ancient_suit,
    )
        .hash(&mut h);
    let mut vouchers: Vec<_> = b.item_ctx.used_vouchers.iter().collect();
    vouchers.sort_unstable();
    vouchers.hash(&mut h);
    (b.consumables.len(), b.jokers.len(), b.deck.cards.len()).hash(&mut h);
    for c in &b.consumables {
        c.key.hash(&mut h);
    }
    for (i, j) in b.jokers.iter().enumerate() {
        (
            j.kind.key(),
            j.edition.map(|e| e as u8),
            j.eternal,
            j.perishable,
            j.rental,
            j.perish_tally,
            j.debuff,
            j.hand_type,
            j.hands_played_at_create,
            j.to_do_hand,
            j.invis_rounds,
            j.pinned,
        )
            .hash(&mut h);
        [
            j.mult,
            j.t_mult,
            j.t_chips,
            j.x_mult,
            j.chips,
            j.extra,
            b.joker_sell_value(i),
        ]
        .map(f64::to_bits)
        .hash(&mut h);
    }
    for t in HAND_TYPES {
        let l = b.levels.get(t);
        (l.level, l.played, l.visible).hash(&mut h);
        [l.chips, l.mult, l.s_chips, l.s_mult, l.l_chips, l.l_mult]
            .map(f64::to_bits)
            .hash(&mut h);
    }
    for c in &b.deck.cards {
        identity(c).hash(&mut h);
    }
    h.finish()
}

impl ForecastCache {
    pub fn panel(&self, g: &Game, order: Option<&[usize]>) -> Option<[f32; 10]> {
        self.compute(g, order, false)
            .map(|r| std::array::from_fn(|i| r[i]))
    }

    pub fn panel_v34(&self, g: &Game, order: Option<&[usize]>) -> Option<[f32; 14]> {
        self.compute(g, order, true)
    }

    fn compute(&self, g: &Game, order: Option<&[usize]>, paired: bool) -> Option<[f32; 14]> {
        if !matches!(g.state, State::BlindSelect | State::Shop | State::PackOpen)
            || g.hand_limit() == 0
        {
            return None;
        }
        let mut b = ReferenceBoard::visible_board(g)?;
        // A pack's visible hand rejoins the stock before the next blind.
        b.hand.clear();
        canonical_deck(
            &mut b,
            g.deck
                .cards
                .iter()
                .chain(&g.discard_pile)
                .chain(&g.hand)
                .map(public_card),
        )?;
        b.hand_size = g.hand_size;
        b.blind_on_deck = g.compute_blind_on_deck();
        let req = g.blind_requirements();
        b.boss.clear();
        if req.boss_known
            && crate::content::BLINDS
                .iter()
                .any(|p| p.key == g.boss && (!paired || p.boss))
        {
            b.boss.clone_from(&g.boss);
        }
        let voucher = g
            .shop
            .as_ref()
            .filter(|_| g.state == State::Shop)
            .and_then(|s| s.voucher.as_ref())
            .map(|v| v.center_key.as_str());
        let key = fingerprint(&b, req.chips, voucher, order, paired);
        let mut cached = self.0.lock().ok()?;
        if let Some((k, row)) = *cached
            && k == key
        {
            return Some(row);
        }
        let mut row = [0.; 14];
        row[6] = b.round_resets_hands as f32;
        row[7] = b.round_resets_discards as f32;
        let next = b.blind_on_deck;
        if next != BlindKind::Boss {
            let small_or_big = project(&mut b, req.chips[next as usize], Probe::Next, order);
            row[..3].copy_from_slice(&small_or_big.row);
        }
        if !b.boss.is_empty() {
            // Active debuffs mutate the stock. Fork before either probe runs.
            let clean = (paired && !b.has_joker("j_chicot")).then(|| b.clone());
            let mode = if paired {
                Probe::Boss
            } else {
                Probe::LegacyBoss
            };
            let boss = project(&mut b, req.chips[2], mode, order);
            row[3..6].copy_from_slice(&boss.row);
            if next == BlindKind::Boss {
                row[..3].copy_from_slice(&boss.row);
            }
            if paired && boss.row[0] != 0. {
                let neutral = match clean {
                    Some(mut board) => project(&mut board, req.chips[2], Probe::Disabled, order),
                    None => boss, // Chicot already disabled it.
                };
                if neutral.row[0] != 0. {
                    row[10] = neutral.row[1];
                    row[11] = (neutral.row[1] - boss.row[1]).clamp(0., 16.) / 8.;
                    let loss = boss.total < boss.goal;
                    row[12] = f32::from(loss && neutral.total >= neutral.goal);
                    row[13] = f32::from(loss && boss.total >= boss.goal * 0.25);
                }
            }
        }
        if let Some(
            v @ ("v_hieroglyph" | "v_petroglyph" | "v_grabber" | "v_nacho_tong" | "v_wasteful"
            | "v_recyclomancy"),
        ) = voucher
        {
            b.apply_voucher(v);
            row[8] = b.round_resets_hands as f32 - row[6];
            row[9] = b.round_resets_discards as f32 - row[7];
        }
        *cached = Some((key, row));
        Some(row)
    }
}

// Rank natural groups by printed base chips × mult before the one full scorer call.
fn natural(b: &Game, hand: &[Card], five: bool) -> Subset {
    let ctx = b.eval_ctx();
    let mut best = SUBSETS[0];
    let mut value = -1.;
    for &sub in &SUBSETS[..rows_for_hand(hand.len())] {
        if sub.mask() >= 1 << hand.len() || (five && sub.len < 5) {
            continue;
        }
        let mut cards = [hand[0]; 5];
        let cards = &mut cards[..sub.len as usize];
        for (c, &i) in cards.iter_mut().zip(&sub.idx) {
            *c = hand[i as usize];
        }
        let eval = fast_eval(cards, ctx);
        let level = b.levels.get(eval.top);
        let mut chips = level.chips;
        for (i, c) in cards.iter().enumerate() {
            if !c.debuff && (c.is_stone() || eval.top_mask() & (1 << i) != 0) {
                chips += if c.is_stone() {
                    50.
                } else {
                    c.nominal() + c.perma_bonus
                };
            }
        }
        if chips * level.mult > value {
            value = chips * level.mult;
            best = sub;
        }
    }
    best
}

#[derive(Clone, Copy, PartialEq)]
enum Probe {
    Next,
    LegacyBoss,
    Boss,
    Disabled,
}

#[derive(Clone, Copy, Default)]
struct Projection {
    row: [f32; 3],
    total: f64,
    goal: f64,
}

fn project(b: &mut Game, mut goal: f64, mode: Probe, order: Option<&[usize]>) -> Projection {
    let boss = mode != Probe::Next;
    b.hands_left = b.round_resets_hands.max(1);
    b.discards_left = b.round_resets_discards;
    let active = boss && mode != Probe::Disabled && !b.has_joker("j_chicot");
    if active {
        match b.boss.as_str() {
            // Live selection subtracts (unclamped base - 1) after the max(1) reset.
            "bl_needle" => b.hands_left = b.hands_left - b.round_resets_hands + 1,
            "bl_water" => b.discards_left = 0,
            _ => (),
        }
        b.blind = Some(CurrentBlind {
            kind: BlindKind::Boss,
            key: b.boss.clone(),
            chips: goal,
            dollars: 0.,
            mult: 1.,
            boss: Some(BossState::new(&b.boss)),
        });
        b.debuff_playing_cards();
    } else if boss {
        goal /= match b.boss.as_str() {
            "bl_wall" => 2.,
            "bl_final_vessel" => 3.,
            _ => 1.,
        };
    }
    if b.has_joker("j_burglar") {
        // Only carry resources back: phase seating is temporary and the forecast
        // must not deal from a stock changed by setting-blind creations.
        let mut selection = b.clone();
        if let Some(order) = order
            && !(boss && b.boss == "bl_final_acorn")
        {
            selection.apply_joker_order(order);
        }
        selection.dispatch_setting_blind(boss);
        b.hands_left = selection.hands_left;
        b.discards_left = selection.discards_left;
    }
    // Disable occurs after the setting-blind pass, even if Burglar consumed
    // all available discards before Water returned its subtraction.
    if boss && !active && mode != Probe::LegacyBoss && b.boss == "bl_water" {
        b.discards_left = b.round_resets_discards;
    }
    let full = b.hand_limit().min(SUBSET_SLOTS).min(b.deck.cards.len());
    if mode == Probe::Boss && b.boss == "bl_manacle" {
        // Even Chicot's deferred draw tests the reduced limit first.
        if b.hand_limit() == 1 {
            return Projection::default();
        }
        if active {
            b.hand_size -= 1;
        }
    }
    let mut prep = Prep::new(b, None);
    prep.actions = false;
    let mut scratch = Scratch::new(&prep.levels);
    let mut rng = BalatroRng::new_preview();
    let mut scores = [0.; N];
    let mut plays = [(SUBSETS[0], 0); N];
    let mut counts = [0; 12];
    let mut kinds = [0f64; 12];
    let size = b.hand_limit().min(SUBSET_SLOTS).min(b.deck.cards.len());
    prep.globals.deck_count -= size;
    // Fixed local offsets pair controls even when levels or the boss change.
    let deals = sample_prefix(&b.deck.cards, 0, N, full, size);
    for (i, hand) in deals.iter().enumerate() {
        let sub = natural(b, hand, active && b.boss == "bl_psychic");
        let p = prep.run_on(hand, &mut scratch, &mut rng, &sub, 0);
        plays[i] = (sub, p.hand.index());
        counts[p.hand.index()] += 1;
        scores[i] = p.score;
        kinds[p.hand.index()] = kinds[p.hand.index()].max(p.score);
    }
    let hands = b.hands_left as usize;
    let (total, effective) = if active && b.boss == "bl_eye" {
        kinds.sort_by(|a, z| z.total_cmp(a));
        let distinct = kinds.iter().take(hands).take_while(|&&v| v > 0.).count();
        (kinds[..distinct].iter().sum(), distinct)
    } else if hands > 1 && b.has_joker("j_card_sharp") {
        // Re-score the same plays with one prior match, including native copies.
        for t in HAND_TYPES {
            prep.levels.get_mut(t).played_this_round = 1;
        }
        let mut scratch = Scratch::new(&prep.levels);
        let mut total = 0.;
        for (i, (sub, kind)) in plays.iter().enumerate() {
            let repeat = prep.run_on(&deals[i], &mut scratch, &mut rng, sub, 0).score;
            let p = counts[*kind] as f64 / N as f64;
            // Sum P(no earlier match) = sum (1-p)^i over the available hands.
            let first = (1. - (1. - p).powf(hands as f64)) / p;
            total += scores[i] * first + repeat * (hands as f64 - first);
        }
        (total / N as f64, hands)
    } else {
        (scores.iter().sum::<f64>() * hands as f64 / N as f64, hands)
    };
    let margin = (1. + total).log2() - (1. + goal).log2();
    if !margin.is_finite() || goal <= 0. {
        return Projection::default();
    }
    Projection {
        row: [1., margin as f32, effective as f32],
        total,
        goal,
    }
}
