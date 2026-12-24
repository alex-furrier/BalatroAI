//! Paired draw probes. Sample natural continuations for the score moments.
//! A forced completion is a separate, reachable matched-gain witness only.
use super::{Card, Subset, Suit};

#[derive(Clone, Copy)]
enum Goal {
    Rank(i32),
    Suit(Suit),
    Run(i32),
}

impl Goal {
    fn size(self) -> usize {
        if matches!(self, Self::Rank(_)) { 4 } else { 5 }
    }

    // Keep at most one card per straight rank (including the low Ace).
    fn add(self, card: &Card, seen: &mut u16) -> bool {
        if card.is_stone() {
            return false;
        }
        match self {
            Self::Rank(r) => card.id == r,
            Self::Suit(s) => card.is_suit_flush_calc(s, false),
            Self::Run(low) => {
                let rank = if low == 1 && card.id == 14 {
                    1
                } else {
                    card.id
                };
                let bit = 1 << rank;
                let fits = (low..low + 5).contains(&rank) && *seen & bit == 0;
                *seen |= bit;
                fits
            }
        }
    }

    fn count(self, hand: &[Card]) -> usize {
        let mut seen = 0;
        hand.iter().filter(|c| self.add(c, &mut seen)).count()
    }
}

pub(super) struct Path {
    pub hand: [usize; 8],
    pub play: Subset,
    pub spent: u32,
    pub drawn: usize,
    pub conditional: bool,
    pub quad_chance: Option<[f64; 2]>,
}

fn play(goal: Goal, hand: &[Card], spent: u32, drawn: usize, conditional: bool) -> Option<Path> {
    let mut seen = 0;
    let mut pos = Vec::with_capacity(5);
    for (i, c) in hand.iter().enumerate() {
        if goal.add(c, &mut seen) {
            pos.push(i);
        }
        if pos.len() == goal.size() {
            break;
        }
    }
    if pos.len() < goal.size() && !(matches!(goal, Goal::Rank(_)) && pos.len() == 3 && !conditional)
    {
        return None;
    }
    Some(Path {
        hand: std::array::from_fn(|i| hand[i].sort_id as usize - 1),
        play: Subset::from_positions(&pos)?,
        spent,
        drawn,
        conditional,
        quad_chance: None,
    })
}

pub(super) fn paths(pool: &[Card], initial: &[Card], mut state: u64) -> Vec<Path> {
    if initial.len() != 8 || pool.len() <= 8 {
        return vec![];
    }
    let mut rest: Vec<_> = pool
        .iter()
        .copied()
        .filter(|c| !initial.iter().any(|h| h.sort_id == c.sort_id))
        .collect();
    for i in 0..rest.len().min(10) {
        let j = i + super::offset(&mut state, rest.len() - i);
        rest.swap(i, j);
    }
    let mut out = vec![];
    let strength = |g: &Goal| g.count(initial);
    for goal in [
        (2..=14).map(Goal::Rank).max_by_key(strength).unwrap(),
        [Suit::Spades, Suit::Clubs, Suit::Diamonds, Suit::Hearts]
            .map(Goal::Suit)
            .into_iter()
            .max_by_key(strength)
            .unwrap(),
        (1..=10).map(Goal::Run).max_by_key(strength).unwrap(),
    ] {
        let first = out.len();
        let mut hand = initial.to_vec();
        let mut drawn = 0;
        for spent in 1..=2 {
            let mut seen = 0;
            let mut held = Vec::with_capacity(8);
            let mut loose = Vec::with_capacity(8);
            for c in &hand {
                if goal.add(c, &mut seen) {
                    held.push(*c);
                } else {
                    loose.push(*c);
                }
            }
            if held.len() >= goal.size() || drawn == rest.len() {
                break;
            }
            let n = loose.len().min(5).min(rest.len() - drawn);
            held.extend_from_slice(&loose[..loose.len() - n]);
            hand.clone_from(&held);
            hand.extend_from_slice(&rest[drawn..drawn + n]);
            crate::deck::sort_hand_desc(&mut hand);
            if let Some(p) = play(goal, &hand, spent, drawn + n, false) {
                out.push(p);
            }
            // Stratify a successful completion even for rare hands such as quads.
            // Draw only distinct remaining cards, never discarded ones.
            if spent == 1 && goal.count(&hand) < goal.size() {
                for c in &rest {
                    if goal.add(c, &mut seen) {
                        held.push(*c);
                    }
                    if held.len() == 8 {
                        break;
                    }
                }
                if goal.count(&held) >= goal.size() {
                    for c in &rest {
                        if held.len() == 8 {
                            break;
                        }
                        if !held.iter().any(|h| h.sort_id == c.sort_id) {
                            held.push(*c);
                        }
                    }
                    crate::deck::sort_hand_desc(&mut held);
                    if let Some(p) = play(goal, &held, spent, n, true) {
                        out.push(p);
                    }
                }
            }
            drawn += n;
        }
        // With exactly four copies we need *every* missing copy. Holding
        // at most three leaves room to replace five cards on either draw.
        // Integrate this rare event instead of waiting for a hit in eight
        // samples. Use a single reachable hand for its conditional score.
        if matches!(goal, Goal::Rank(_)) && goal.count(pool) == 4 {
            let need = 4 - goal.count(initial);
            let chance = [5, 10].map(|n| {
                (0..need).fold(1., |p, k| {
                    p * ((n.min(rest.len()) - k) as f64 / (rest.len() - k) as f64)
                })
            });
            for path in &mut out[first..] {
                if path.play.len == 4 {
                    path.conditional = true;
                    if path.spent == 1 {
                        path.quad_chance = Some(chance);
                    }
                }
            }
        }
    }
    out.sort_by_key(|p| p.spent);
    out
}
