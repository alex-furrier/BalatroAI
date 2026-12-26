//! Five common public deals. Each probe scores one natural play, never a rollout.
use super::*;
use crate::game::State;
use crate::preview::{SUBSET_SLOTS, SUBSETS, rows_for_hand};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};

const N: usize = 5;

type Deltas = Arc<[Option<f32>]>;
type PhaseOrder<'a> = dyn Fn(&Game) -> Option<Vec<usize>> + 'a;

#[derive(Clone)]
struct Cached {
    key: u64,
    row: [f32; 14],
    moves: Option<(bool, Deltas)>,
}

#[derive(Default)]
pub struct ForecastCache(Mutex<Option<Cached>>);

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
    for i in 0..b.jokers.len() {
        joker_key(b, i).hash(&mut h);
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

fn joker_key(b: &Game, i: usize) -> u64 {
    let mut h = DefaultHasher::new();
    let j = &b.jokers[i];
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
    h.finish()
}

impl ForecastCache {
    pub fn panel(&self, g: &Game, order: Option<&[usize]>) -> Option<[f32; 10]> {
        self.compute(g, order, false, None)
            .map(|r| std::array::from_fn(|i| r.row[i]))
    }

    pub fn panel_v34(&self, g: &Game, order: Option<&[usize]>) -> Option<[f32; 14]> {
        self.compute(g, order, true, None).map(|r| r.row)
    }

    /// Row-major [source, destination] over occupied seats. Only request this
    /// on legal market MOVE ticks; ordinary forecasts never enumerate orders.
    pub fn move_deltas(&self, g: &Game, swap: bool, phase: &PhaseOrder<'_>) -> Option<Deltas> {
        let order = phase(g);
        self.compute(g, order.as_deref(), true, Some((swap, phase)))?
            .moves
            .map(|(_, d)| d)
    }

    fn compute(
        &self,
        g: &Game,
        order: Option<&[usize]>,
        paired: bool,
        moves: Option<(bool, &PhaseOrder<'_>)>,
    ) -> Option<Cached> {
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
        if let Some(hit) = cached.as_ref()
            && hit.key == key
            && moves.is_none_or(|(swap, _)| hit.moves.as_ref().is_some_and(|m| m.0 == swap))
        {
            return Some(hit.clone());
        }
        let mut deltas = moves.map(|_| vec![None; b.jokers.len().pow(2)]);
        let mut probe = moves
            .zip(deltas.as_deref_mut())
            .map(|((_, phase), out)| (phase, out));
        let mut row = [0.; 14];
        row[6] = b.round_resets_hands as f32;
        row[7] = b.round_resets_discards as f32;
        let next = b.blind_on_deck;
        if next != BlindKind::Boss {
            let small_or_big = project(
                &mut b,
                req.chips[next as usize],
                Probe::Next,
                order,
                probe.take(),
            );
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
            let boss = project(&mut b, req.chips[2], mode, order, probe);
            row[3..6].copy_from_slice(&boss.row);
            if next == BlindKind::Boss {
                row[..3].copy_from_slice(&boss.row);
            }
            if paired && boss.row[0] != 0. {
                let neutral = match clean {
                    Some(mut board) => {
                        project(&mut board, req.chips[2], Probe::Disabled, order, None)
                    }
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
        let result = Cached {
            key,
            row,
            moves: moves.zip(deltas).map(|((swap, _), d)| (swap, d.into())),
        };
        *cached = Some(result.clone());
        Some(result)
    }
}

// Sixteen distinct insertions cover any five-seat board. Equivalent drags
// still share evidence after the cap, including drops into the pinned prefix.
fn score_orders(b: &Game, out: &mut [Option<f32>], mut score: impl FnMut(&[usize]) -> Option<f32>) {
    const CAP: usize = 16;
    let n = b.jokers.len();
    let first = b.pinned_count();
    let mut order: Vec<_> = (0..n).collect();
    let mut keys: Vec<_> = (0..n).map(|i| joker_key(b, i)).collect();
    let mut seen = vec![(keys.clone(), Some(0.))];
    for from in first..n {
        for to in 0..n {
            if from == to {
                continue;
            }
            let landed = to.max(first);
            let key = keys.remove(from);
            keys.insert(landed, key);
            let cell = &mut out[from * n + to];
            if let Some((_, value)) = seen.iter().find(|(k, _)| *k == keys) {
                *cell = *value;
            } else if seen.len() <= CAP {
                order.remove(from);
                order.insert(landed, from);
                *cell = score(&order);
                seen.push((keys.clone(), *cell));
                order.remove(landed);
                order.insert(from, from);
            }
            keys.remove(landed);
            keys.insert(from, key);
        }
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

fn project(
    b: &mut Game,
    mut goal: f64,
    mode: Probe,
    order: Option<&[usize]>,
    moves: Option<(&PhaseOrder<'_>, &mut [Option<f32>])>,
) -> Projection {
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
    let pre_selection = (b.hands_left, b.discards_left);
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
    let restore_water = boss && !active && mode != Probe::LegacyBoss && b.boss == "bl_water";
    if restore_water {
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
    if let Some((phase, out)) = moves
        && !(boss && b.boss == "bl_final_acorn")
    {
        let mut moved = Prep::new(b, None);
        moved.actions = false;
        moved.globals.deck_count -= size;
        score_orders(b, out, |order| {
            // Re-seat the refreshed baseline (notably Swashbuckler's sell-value mult).
            moved.set_order(&prep.jokers, order);
            if b.has_joker("j_burglar") {
                // Phase swaps affect setting-blind resources, not scoring seats.
                let mut selection = b.clone();
                (selection.hands_left, selection.discards_left) = pre_selection;
                selection.apply_joker_order(order);
                if let Some(swap) = phase(&selection) {
                    selection.apply_joker_order(&swap);
                }
                selection.dispatch_setting_blind(boss);
                moved.hands_left = selection.hands_left.saturating_sub(1);
                moved.discards_left = if restore_water {
                    b.round_resets_discards
                } else {
                    selection.discards_left
                };
            }
            let mut delta = 0.;
            for (i, hand) in deals.iter().enumerate() {
                let score = moved
                    .run_on(hand, &mut scratch, &mut rng, &plays[i].0, 0)
                    .score;
                delta += score.ln_1p() - scores[i].ln_1p();
            }
            let value = delta * std::f64::consts::LOG2_E / N as f64;
            value.is_finite().then_some(value as f32)
        });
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
