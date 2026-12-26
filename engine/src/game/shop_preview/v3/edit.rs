//! Visible edit witnesses. Score the same cheap reference policy (play one
//! uniformly selected card) before/after, including effects of cards held.
//! This is neither the best five-card score nor a prediction of the redraw.
use super::{BalatroRng, Card, Game, Prep, ReferenceBoard, Scratch, Subset, public_card};

pub fn supported(key: &str) -> bool {
    matches!(
        key,
        "c_death" | "c_chariot" | "c_hanged_man" | "c_strength" | "c_deja_vu"
    )
}

fn score(g: &Game) -> f64 {
    if g.hand.is_empty() {
        return 0.;
    }
    let mut prep = Prep::new(g, None);
    prep.actions = false;
    let mut scratch = Scratch::new(&prep.levels);
    let mut rng = BalatroRng::new_preview();
    let sum: f64 = (0..g.hand.len())
        .map(|i| {
            let play = Subset::from_positions(&[i]).unwrap();
            (1. + prep.run_on(&g.hand, &mut scratch, &mut rng, &play, 0).score).log2()
        })
        .sum();
    sum / g.hand.len() as f64
}

/// Public workspace for deterministic edits, without the legacy baseline probe.
pub struct EditBoard(Game);

impl EditBoard {
    pub fn new(g: &Game) -> Option<Self> {
        let mut b = ReferenceBoard::visible_board(g)?;
        b.state = g.state;
        b.blind.clone_from(&g.blind);
        b.blind_on_deck = g.blind_on_deck;
        b.levels.clone_from(&g.levels);
        b.hands_left = g.hands_left;
        b.discards_left = g.discards_left;
        b.hands_played_this_round = g.hands_played_this_round;
        b.discards_used = g.discards_used;
        b.hand_size = g.hand_size;
        b.most_played = g.most_played;
        b.chips = g.chips;
        b.psychic_steer = g.psychic_steer;
        b.discard_pile = b.deck.cards.split_off(g.deck.cards.len());
        for (card, live) in b.hand.iter_mut().zip(&g.hand) {
            card.perma_bonus = live.perma_bonus;
            card.forced_selection = live.forced_selection;
            card.debuff = live.debuff;
            // Only the active Pillar's visible debuff reveals this mark.
            card.played_this_ante = live.debuff
                && b.blind
                    .as_ref()
                    .and_then(|bl| bl.boss.as_ref())
                    .is_some_and(|boss| boss.key == "bl_pillar" && !boss.disabled);
        }
        Some(Self(b))
    }

    pub fn before(&self) -> &Game {
        &self.0
    }

    /// Caller supplies masked clicks, destination first. A pack edit describes
    /// the visible cards only; it never resolves pack closure or a subsequent draw.
    pub fn after(&self, pocket: Option<usize>, key: &str, targets: &[usize]) -> Option<Game> {
        use crate::consumables::{highlight_limits, planet_hand};
        let hand = &self.0.hand;
        if let Some((max, min)) = highlight_limits(key) {
            if !(min..=max).contains(&targets.len())
                || targets
                    .iter()
                    .enumerate()
                    .any(|(i, &t)| t >= hand.len() || targets[..i].contains(&t))
                || (key == "c_hanged_man" && targets.len() == hand.len())
            {
                return None;
            }
            // Replacing Stone's enhancement would expose its private rank and suit.
            if crate::consumables::rewrites_cards(key).is_some()
                && targets.iter().any(|&t| hand[t].is_stone())
            {
                return None;
            }
        } else if !targets.is_empty()
            || !(matches!(key, "c_hermit" | "c_temperance" | "c_black_hole")
                || planet_hand(key).is_some())
        {
            return None;
        }
        let mut b = self.0.clone();
        if key == "c_death" && targets[0] > targets[1] {
            b.hand.swap(targets[0], targets[1]);
        }
        if let Some(i) = pocket {
            if b.consumables.get(i)?.key != key {
                return None;
            }
            let item = b.consumables.remove(i);
            if item.negative {
                b.consumable_slots = b.consumable_slots.checked_sub(1)?;
            }
        }
        b.apply_consumable_use(key, targets);
        if pocket.is_some() {
            b.blind_reset_refresh();
        }
        (b.rng.preview_draws() == 0).then_some(b)
    }
}

pub struct Probe {
    board: Game,
    before: f64,
}

impl Probe {
    pub fn new(g: &Game) -> Option<Self> {
        if g.hand.is_empty() || g.hand.len() > 32 {
            return None;
        }
        let mut b = ReferenceBoard::visible_board(g)?;
        b.hand.clone_from(&g.hand);
        for (i, c) in b.hand.iter_mut().enumerate() {
            *c = public_card(c);
            c.sort_id = i as u64 + 1;
        }
        Some(Self::from_board(b))
    }

    fn from_board(board: Game) -> Self {
        Self {
            before: score(&board),
            board,
        }
    }

    // Keep target identity across engine hand sorting. For Death the source
    // must be rightmost; swap the two seats just like ordered_targets.
    pub fn apply(&self, key: &str, targets: &[usize]) -> Option<(f64, [Option<Card>; 2])> {
        if !supported(key) || targets.iter().any(|&i| i >= self.board.hand.len()) {
            return None;
        }
        let (max, min) = crate::consumables::highlight_limits(key)?;
        if !(min..=max).contains(&targets.len()) || (targets.len() == 2 && targets[0] == targets[1])
        {
            return None;
        }
        if key == "c_chariot" && self.board.hand[targets[0]].is_stone() {
            return None;
        }
        let mut b = self.board.clone();
        if key == "c_death" && targets[0] > targets[1] {
            b.hand.swap(targets[0], targets[1]);
        }
        b.apply_consumable_use(key, targets);
        let post = std::array::from_fn(|i| {
            let id = self.board.hand[*targets.get(i)?].sort_id;
            b.hand.iter().find(|c| c.sort_id == id).copied()
        });
        Some((score(&b) - self.before, post))
    }
}
