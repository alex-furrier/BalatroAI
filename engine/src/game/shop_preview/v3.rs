//! Best-of-subset responses on common public deals, not a forecast of the real draw.
use super::{Game, ReferenceBoard};
use crate::card::{Card, Seal, Suit};
use crate::game::{BlindKind, CurrentBlind, get_blind_amount};
use crate::hand_eval::{EvalContext, HAND_TYPES};
use crate::hand_fast::fast_eval;
use crate::item_gen::{Edition, GenCard, center_set};
use crate::preview::{Prep, Scratch, Subset, base_subsets};
use crate::rng::BalatroRng;
use crate::scoring::BossState;

mod draw;
pub mod edit;
mod forecast;
pub use forecast::ForecastCache;
mod sale;
pub use sale::boss_sales;
const K: usize = 8;
const WIDTH: usize = 12;

// No sort ID, RNG state, pointer or position in the original deck is a seed input.
fn identity(c: &Card) -> [u64; 6] {
    [
        c.id as u64,
        c.suit as u64,
        c.enhancement as u64,
        c.edition.map_or(0, |v| 1 + v as u64),
        c.seal.map_or(0, |v| 1 + v as u64),
        c.perma_bonus.to_bits(),
    ]
}

fn public_card(c: &Card) -> Card {
    let mut out = if c.is_stone() {
        Card::new(2, Suit::Clubs)
    } else {
        Card::new(c.id, c.suit)
    };
    out.enhancement = c.enhancement;
    out.edition = c.edition;
    out.seal = c.seal;
    out.perma_bonus = c.perma_bonus;
    out
}

fn seed(g: &Game) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for word in g
        .deck
        .cards
        .iter()
        .flat_map(identity)
        .chain(HAND_TYPES.map(|h| g.levels.get(h).level as u64))
        .chain([g.ante as u64, g.blind_on_deck as u64])
        .chain(g.boss.bytes().map(u64::from))
    {
        hash = (hash ^ word).wrapping_mul(0x100000001b3);
    }
    hash
}

// SplitMix64, local to this request. Partial Fisher-Yates resets for each draw.
fn offset(state: &mut u64, len: usize) -> usize {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    ((z as u128 * len as u128) >> 64) as usize
}

fn deals(pool: &[Card], state: u64) -> Vec<Vec<Card>> {
    sample(pool, state, K, 8)
}

fn sample(pool: &[Card], state: u64, count: usize, size: usize) -> Vec<Vec<Card>> {
    sample_prefix(pool, state, count, size, size)
}

// Consume the full deal's offsets even when Manacle keeps a shorter prefix.
fn sample_prefix(
    pool: &[Card],
    mut state: u64,
    count: usize,
    size: usize,
    keep: usize,
) -> Vec<Vec<Card>> {
    let n = pool.len().min(size);
    let mut idx: Vec<_> = (0..pool.len()).collect();
    let mut hands = Vec::with_capacity(count);
    for _ in 0..count {
        for (i, x) in idx.iter_mut().enumerate() {
            *x = i;
        }
        for i in 0..n {
            idx.swap(i, i + offset(&mut state, pool.len() - i));
        }
        let mut hand: Vec<_> = idx[..n.min(keep)].iter().map(|&i| pool[i]).collect();
        crate::deck::sort_hand_desc(&mut hand);
        hands.push(hand);
    }
    hands
}

// Keep every natural scoring group (including singletons). Non-scoring
// kickers can matter through play length, held cards and Splash. Preserve
// alternatives for those effects, not a claim of universal dominance.
#[derive(Default)]
struct Kickers {
    raised: bool,
    black: bool,
    splash: bool,
    four: bool,
    five: bool,
}

fn shortlist(hand: &[Card], contexts: &[EvalContext], rules: &Kickers) -> Vec<Subset> {
    let mut keep = [false; crate::preview::N_SUBSETS_BASE];
    let mut red = 0;
    for (i, c) in hand.iter().enumerate() {
        if c.suit.is_red() && !c.is_stone() {
            red |= 1 << i;
        }
    }
    let mut cards = [hand[0]; 5];
    for &ctx in contexts {
        let mut by_size = [[None; 5]; 12];
        let mut by_group = [[None; 2]; 256];
        for (i, sub) in base_subsets().iter().enumerate() {
            if sub.mask() >= 1 << hand.len() {
                continue;
            }
            let n = sub.len as usize;
            let mut chips = 0.;
            let mut stone = 0u8;
            for (k, c) in cards[..n].iter_mut().enumerate() {
                *c = hand[sub.idx[k] as usize];
                if c.is_stone() {
                    stone |= 1 << k;
                }
                chips += if c.is_stone() {
                    50.
                } else {
                    c.nominal() + c.perma_bonus
                };
            }
            let h = fast_eval(&cards[..n], ctx);
            if (h.top_mask() | stone) == (1 << n) - 1 {
                keep[i] = true;
                continue;
            }
            if rules.splash {
                let best = &mut by_size[h.top.index()][n - 1];
                if best.is_none_or(|(value, _)| chips > value) {
                    *best = Some((chips, i));
                }
            }
            let held = ((1 << hand.len()) - 1) ^ sub.mask();
            if rules.black && held & red == 0 {
                keep[i] = true;
            }
            if rules.raised || (n == 4 && rules.four) || (n == 5 && rules.five) {
                let mut group = 0usize;
                for k in 0..n {
                    if (h.top_mask() | stone) & (1 << k) != 0 {
                        group |= 1 << sub.idx[k];
                    }
                }
                // Prefer shedding low kickers when the weakest held card matters.
                let best = &mut by_group[group][usize::from(n == 4 && rules.four)];
                let value = (
                    if rules.raised {
                        held.leading_zeros()
                    } else {
                        0
                    },
                    n,
                );
                if best.is_none_or(|(old, _)| value > old) {
                    *best = Some((value, i));
                }
            }
        }
        for (_, i) in by_group.into_iter().flatten().flatten() {
            keep[i] = true;
        }
        for (_, i) in by_size.into_iter().flatten().flatten() {
            keep[i] = true;
        }
    }
    base_subsets()
        .iter()
        .zip(keep)
        .filter_map(|(&sub, k)| k.then_some(sub))
        .collect()
}

struct Scores {
    plays: Vec<f64>,
    conditional: Vec<f64>,
    quad: Option<(f64, f64)>,
}
impl Scores {
    fn best(&self) -> f64 {
        let best = self.plays.iter().copied().fold(0., f64::max);
        match self.quad {
            Some((p, score)) => best + p * (score - best).max(0.),
            None => best,
        }
    }
}

fn scores(
    g: &Game,
    hands: &[Vec<Card>],
    lists: &[Vec<Subset>],
    paths: &[Vec<draw::Path>],
    seed: u64,
) -> Vec<Scores> {
    let mut prep = Prep::new(g, None);
    prep.actions = false;
    // The sampled hand still counts towards enhancement tallies, not the draw pile.
    prep.globals.deck_count -= hands[0].len();
    let mut scratch = Scratch::new(&prep.levels);
    let mut rng = BalatroRng::new_preview();
    let deck_count = prep.globals.deck_count;
    hands
        .iter()
        .zip(lists)
        .enumerate()
        .map(|(i, (hand, list))| {
            prep.discards_left = g.discards_left;
            prep.globals.discards_left = g.discards_left;
            prep.globals.discards_used = g.discards_used;
            prep.globals.deck_count = deck_count;
            let mut plays = Vec::with_capacity(list.len() + 6);
            for sub in list {
                let p = prep.run_on(hand, &mut scratch, &mut rng, sub, 0);
                plays.push((1. + p.score).log2());
            }
            let mut conditional = Vec::new();
            let mut quad = None;
            for path in &paths[i] {
                if path.spent > g.discards_left {
                    continue;
                }
                let cards = path.hand.map(|j| g.deck.cards[j]);
                prep.discards_left = g.discards_left - path.spent;
                prep.globals.discards_left = prep.discards_left;
                prep.globals.discards_used = g.discards_used + path.spent;
                prep.globals.deck_count = deck_count - path.drawn;
                let p = prep.run_on(&cards, &mut scratch, &mut rng, &path.play, 0);
                let score = (1. + p.score).log2();
                if let Some(prob) = path.quad_chance {
                    quad = Some((prob[g.discards_left.min(2) as usize - 1], score));
                }
                if path.conditional {
                    conditional.push(score);
                } else {
                    plays.push(score);
                }
                // A luck-dependent draw also gets a paired, public-seeded opportunity
                // probe. Never fold a lucky outcome into the ordinary score moments.
                let witness = if p.luck_dependent {
                    let mut local = BalatroRng::new(&format!("{seed}:{i}"));
                    (1. + prep
                        .run_on(&cards, &mut scratch, &mut local, &path.play, 0)
                        .score)
                        .log2()
                } else {
                    score
                };
                conditional.push(witness);
            }
            Scores {
                plays,
                conditional,
                quad,
            }
        })
        .collect()
}

fn upkeep(g: &Game) -> (f64, f64) {
    upkeep_at(g, g.dollars)
}

fn upkeep_at(g: &Game, cash: f64) -> (f64, f64) {
    let rent = 3. * g.jokers.iter().filter(|j| j.rental).count() as f64;
    let interest = if g.no_interest {
        0.
    } else {
        g.interest_amount
            * ((cash - rent).max(0.) / 5.)
                .floor()
                .min(g.interest_cap / 5.)
    };
    (rent, interest)
}

/// Posted cash, interest change and rent for a deterministic use, not storage.
pub fn cash_use(g: &Game, key: &str, price: f64) -> Option<[f32; 3]> {
    let paid = g.dollars - price;
    let payout = match key {
        "c_hermit" => paid.clamp(0., 20.),
        "c_temperance" => (0..g.joker_meta.len().min(g.jokers.len()))
            .map(|i| g.joker_sell_value(i))
            .sum::<f64>()
            .min(50.),
        _ => return None,
    };
    let cash = paid + payout;
    let (rent, interest) = upkeep_at(g, cash);
    Some([cash, interest - upkeep(g).1, rent].map(|v| v as f32))
}

fn canonical_deck(b: &mut Game, cards: impl Iterator<Item = Card>) -> Option<()> {
    b.deck.cards = cards.collect();
    if b.deck.cards.is_empty() {
        return None;
    }
    b.deck.cards.sort_by_key(identity);
    for (i, c) in b.deck.cards.iter_mut().enumerate() {
        c.sort_id = i as u64 + 1;
        c.unique_val = 1. - c.sort_id as f64 / 1603301.;
    }
    b.next_card_index = b.deck.cards.len() as u64;
    Some(())
}

pub struct Panel {
    board: Game,
    base: Vec<Scores>,
    probes: Vec<(Vec<Card>, Subset)>,
    paths: Vec<Vec<draw::Path>>,
    lists: Vec<Vec<Subset>>,
    seed: u64,
    targets: [f64; 3],
}

impl Panel {
    pub fn new(g: &Game) -> Option<Self> {
        Self::with_order(g, false)
    }

    pub fn with_order(g: &Game, auto_order: bool) -> Option<Self> {
        let mut b = ReferenceBoard::public_board(g)?;
        for (card, visible) in b.hand.iter_mut().zip(&g.hand) {
            card.perma_bonus = visible.perma_bonus;
        }
        canonical_deck(
            &mut b,
            g.deck.cards.iter().chain(&g.discard_pile).map(public_card),
        )?;
        b.scaling = g.scaling;
        b.ante_scaling = g.ante_scaling;
        b.blind_on_deck = g.compute_blind_on_deck();
        let req = g.blind_requirements();
        if req.boss_known {
            b.boss.clone_from(&g.boss);
        } else {
            b.boss.clear();
        }
        let target = |a| {
            if a == b.ante && req.boss_known {
                req.chips[2]
            } else {
                2. * get_blind_amount(a, b.scaling) * b.ante_scaling as f64
            }
        };
        let targets =
            [req.chips[b.blind_on_deck as usize], target(8), target(12)].map(|x| (1. + x).log2());
        let seed = seed(&b);
        let mut ctx = b.eval_ctx();
        let offers: Vec<_> = if g.state == crate::game::State::Shop {
            g.shop
                .as_ref()?
                .jokers
                .iter()
                .map(|c| c.center_key.as_str())
                .collect()
        } else {
            g.pack
                .as_ref()?
                .cards
                .iter()
                .map(|c| c.card.center_key.as_str())
                .collect()
        };
        ctx.four_fingers |= offers.contains(&"j_four_fingers");
        ctx.smeared |= offers.contains(&"j_smeared");
        ctx.shortcut |= offers.contains(&"j_shortcut");
        let mut contexts = vec![];
        for four_fingers in [false, true]
            .into_iter()
            .take(1 + usize::from(ctx.four_fingers))
        {
            for shortcut in [false, true]
                .into_iter()
                .take(1 + usize::from(ctx.shortcut))
            {
                for smeared in [false, true].into_iter().take(1 + usize::from(ctx.smeared)) {
                    contexts.push(EvalContext {
                        four_fingers,
                        shortcut,
                        smeared,
                    });
                }
            }
        }
        let possible = |key| b.has_joker(key) || offers.contains(&key);
        let rules = Kickers {
            raised: possible("j_raised_fist"),
            black: possible("j_blackboard"),
            splash: possible("j_splash"),
            four: possible("j_square"),
            five: b.boss == "bl_psychic",
        };
        let hands = deals(&b.deck.cards, seed);
        let paths = hands
            .iter()
            .enumerate()
            .map(|(i, h)| draw::paths(&b.deck.cards, h, seed ^ i as u64))
            .collect();
        let lists = hands
            .iter()
            .map(|h| shortlist(h, &contexts, &rules))
            .collect();
        let mut panel = Self {
            paths,
            lists,
            board: b,
            base: vec![],
            probes: vec![],
            seed,
            targets,
        };
        panel.base = panel.evaluate(panel.board.clone());
        if auto_order {
            // One natural play per existing sample. Never select a different
            // joker order for each hand, or run the macro for each transaction.
            for (i, hand) in hands.into_iter().enumerate() {
                let list = &panel.lists[i];
                let scores = &panel.base[i].plays;
                let best = (0..list.len())
                    .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                    .unwrap();
                panel.probes.push((hand, list[best]));
            }
        }
        Some(panel)
    }

    // Linear number of placements. Additive Mult benefits from the left
    // endpoint, multiplicative Mult from the right; compare actual effects
    // instead of classifying dynamic jokers by their printed ability.
    fn place(&self, g: &mut Game, bought: bool) {
        use crate::joker_order::is_copier;
        let n = g.jokers.len();
        if self.probes.is_empty() || n < 2 {
            return;
        }
        let copier = g.jokers.iter().rposition(|j| is_copier(j.kind));
        if !bought && copier.is_none() {
            return;
        }
        let plan = g.joker_order_plan();
        let lead = g.jokers.iter().take_while(|j| j.pinned).count();
        let mut prep = Prep::new(g, None);
        prep.actions = false;
        prep.globals.deck_count -= self.probes[0].0.len();
        let base = prep.jokers.clone();
        let mut scratch = Scratch::new(&prep.levels);
        let mut rng = BalatroRng::new_preview();
        let mut value = |order: &[usize]| {
            prep.set_order(&base, order);
            self.probes
                .iter()
                .map(|(hand, sub)| {
                    (1. + prep.run_on(hand, &mut scratch, &mut rng, sub, 0).score).log2()
                })
                .sum::<f64>()
        };
        let identity: Vec<_> = (0..n).collect();
        let mut best = value(&identity);
        let mut winner = None;
        let mut trial = identity.clone();
        let mut consider = |from: usize, to: usize| {
            if from == to || from < lead || to < lead || to >= n {
                return;
            }
            trial.copy_from_slice(&identity);
            let item = trial.remove(from);
            trial.insert(to, item);
            if !plan.permits(&trial) {
                return;
            }
            let v = value(&trial);
            if v > best + 1e-10 {
                best = v;
                winner = Some((from, to));
            }
        };
        if bought {
            consider(n - 1, lead);
        }
        if let Some(i) = copier {
            for partner in 0..n {
                if g.jokers[i].kind.key() == "j_blueprint" {
                    consider(i, partner);
                } else {
                    consider(partner, 0);
                }
            }
        }
        if let Some((from, to)) = winner {
            g.move_joker(from, to);
        }
    }

    /// Pre-transaction margin, even when there are no offer or sale rows.
    pub fn next_margin(&self) -> f32 {
        (self.base.iter().map(Scores::best).sum::<f64>() / K as f64 - self.targets[0]) as f32
    }

    fn evaluate(&self, g: Game) -> Vec<Scores> {
        self.evaluate_boss(g, false)
    }

    fn evaluate_boss(&self, mut g: Game, sacrifice: bool) -> Vec<Scores> {
        // The public ante boss conditions the scoring sample even when Big
        // is next. The margin denominator remains the actual next requirement.
        if !g.boss.is_empty() {
            let mut boss = BossState::new(&g.boss);
            boss.disabled = g.has_joker("j_chicot") || sacrifice;
            if !boss.disabled {
                match g.boss.as_str() {
                    "bl_needle" => g.hands_left = 1,
                    "bl_water" => g.discards_left = 0,
                    _ => (),
                }
            }
            g.blind = Some(CurrentBlind {
                kind: BlindKind::Boss,
                key: g.boss.clone(),
                chips: self.targets[0].exp2() - 1.,
                dollars: 0.,
                mult: 1.,
                boss: Some(boss),
            });
            g.debuff_playing_cards();
        }
        if g.has_joker("j_burglar") {
            g.discards_left = 0;
        }
        let hands = deals(&g.deck.cards, self.seed);
        if g.deck.cards.len() != self.board.deck.cards.len() {
            let lists: Vec<_> = hands
                .iter()
                .map(|h| {
                    shortlist(
                        h,
                        &[g.eval_ctx()],
                        &Kickers {
                            raised: g.has_joker("j_raised_fist"),
                            black: g.has_joker("j_blackboard"),
                            splash: g.has_joker("j_splash"),
                            four: g.has_joker("j_square"),
                            five: g.boss == "bl_psychic",
                        },
                    )
                })
                .collect();
            let paths: Vec<_> = hands
                .iter()
                .enumerate()
                .map(|(i, h)| draw::paths(&g.deck.cards, h, self.seed ^ i as u64))
                .collect();
            scores(&g, &hands, &lists, &paths, self.seed)
        } else {
            scores(&g, &hands, &self.lists, &self.paths, self.seed)
        }
    }

    /// Four paired moments, three log margins, four economy facts and the
    /// largest matched-subset gain (a gain need not change the optimal play).
    pub fn response(
        &self,
        sold: Option<usize>,
        offer: Option<(&GenCard, Option<Seal>)>,
        pick: bool,
        moves: bool,
    ) -> Option<[f32; WIDTH]> {
        // The singleton edit diagnostic can invert the best-play delta. Abstain
        // before cloning or scoring either a shelf purchase or a pack pick.
        if offer.is_some_and(|(card, _)| edit::supported(&card.center_key)) {
            return None;
        }
        let mut b = self.board.clone();
        if let Some(j) = sold
            && !b.sell_joker(j)
        {
            return None;
        }
        let mut life = 0;
        let mut added_card = false;
        if let Some((card, seal)) = offer {
            let price = if pick { 0. } else { card.cost as f64 };
            if price > 0. && price > b.dollars - b.bankrupt_at {
                return None;
            }
            let key = card.center_key.as_str();
            match center_set(key) {
                Some("Joker") => {
                    if b.jokers.len() as i64
                        >= b.joker_slots + i64::from(card.edition == Some(Edition::Negative))
                    {
                        return None;
                    }
                    let mut item = card.clone();
                    item.seq = self.board.jokers.len() as u64 + 1;
                    b.add_joker_from_gencard(&item);
                    let j = b.jokers.last()?;
                    if j.perishable {
                        life = j.perish_tally;
                    }
                }
                Some("Voucher")
                    if !pick
                        && matches!(
                            key,
                            "v_observatory"
                                | "v_grabber"
                                | "v_nacho_tong"
                                | "v_wasteful"
                                | "v_recyclomancy"
                        ) =>
                {
                    b.item_ctx.used_vouchers.insert(key.to_owned());
                    b.apply_voucher(key);
                }
                Some("Planet") => {
                    b.apply_consumable_use(key, &[]);
                }
                _ if card.front_key.is_some() => {
                    let c = b.materialize_playing_card(card, seal);
                    let mut public = public_card(&c);
                    public.sort_id = b.deck.cards.len() as u64 + 1;
                    b.deck.cards.push(public);
                    b.dispatch_playing_card_added(1);
                    added_card = true;
                }
                _ => return None,
            }
            b.dollars -= price;
        }
        if b.rng.preview_draws() != 0 {
            return None;
        }
        let bought = offer.is_some_and(|(c, _)| center_set(&c.center_key) == Some("Joker"));
        if bought || sold.is_some() {
            self.place(&mut b, bought);
        }
        // Luchador's counterplay is the option to sell it at the revealed
        // boss, not a passive disable. Keep posted cash at the purchase price.
        let sacrifice = !b.boss.is_empty()
            && !b.has_joker("j_chicot")
            && offer.is_some_and(|(c, _)| c.center_key == "j_luchador" && !c.eternal);
        let mut projected = b.clone();
        if sacrifice {
            let i = projected.jokers.iter().position(|j| {
                j.sort_id == self.board.jokers.len() as u64 + 1
                    && j.kind.key() == "j_luchador"
                    && !j.debuff
                    && !j.eternal
            })?;
            if !projected.sell_joker(i) || projected.rng.preview_draws() != 0 {
                return None;
            }
        }
        let mut after = self.evaluate_boss(projected, sacrifice);
        // A purchase resets the consecutive move budget. Keep the no-move
        // board plus only boards reachable by one legal copier reposition.
        if moves && offer.is_some() && !sacrifice {
            for from in 0..b.jokers.len() {
                if !matches!(b.jokers[from].kind.key(), "j_blueprint" | "j_brainstorm") {
                    continue;
                }
                for to in 0..b.jokers.len() {
                    let mut reordered = b.clone();
                    if !reordered.move_joker(from, to) {
                        continue;
                    }
                    for (a, other) in after.iter_mut().zip(self.evaluate(reordered)) {
                        if let (Some((_, v)), Some((_, w))) = (&mut a.quad, other.quad) {
                            *v = v.max(w);
                        }
                        for (v, w) in a
                            .plays
                            .iter_mut()
                            .zip(other.plays)
                            .chain(a.conditional.iter_mut().zip(other.conditional))
                        {
                            *v = v.max(w);
                        }
                    }
                }
            }
        }
        let mut delta = [0.; K];
        let mut abs = 0.;
        let mut gain = 0f64;
        for (i, (a, z)) in self.base.iter().zip(&after).enumerate() {
            let best = z.best();
            abs += best / K as f64;
            delta[i] = best - a.best();
            if !added_card {
                for (x, y) in a
                    .plays
                    .iter()
                    .zip(&z.plays)
                    .chain(a.conditional.iter().zip(&z.conditional))
                {
                    gain = gain.max(y - x);
                }
            }
        }
        // Wall/Vessel relief changes the threshold, not the hand score.
        if !self.board.has_joker("j_chicot") && (sacrifice || b.has_joker("j_chicot")) {
            let relief: f64 = match b.boss.as_str() {
                "bl_wall" => 2.,
                "bl_final_vessel" => 3.,
                _ => 1.,
            };
            gain = gain.max(relief.log2());
        }
        Some(self.moments(&b, delta, abs, gain, life))
    }

    fn moments(
        &self,
        b: &Game,
        mut delta: [f64; K],
        abs: f64,
        gain: f64,
        life: u32,
    ) -> [f32; WIDTH] {
        let tail = (K - 1) as f64 * 0.1;
        delta.sort_by(f64::total_cmp);
        let (rent, interest) = upkeep(b);
        let [next, a8, a12] = self.targets.map(|t| abs - t);
        [
            delta.iter().sum::<f64>() / K as f64,
            delta[0] * (1. - tail) + delta[1] * tail,
            delta[K - 2] * tail + delta[K - 1] * (1. - tail),
            abs,
            next,
            a8,
            a12,
            b.dollars,
            interest - upkeep(&self.board).1,
            rent,
            life as f64,
            gain,
        ]
        .map(|x| x as f32)
    }
}
