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

    pub(super) fn from_board(board: Game) -> Self {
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

    pub(super) fn best(&self, key: &str, shelf: bool) -> Option<f64> {
        let n = self.board.hand.len();
        let (max, min) = crate::consumables::highlight_limits(key)?;
        let mut best = None;
        let mut try_path = |targets: &[usize]| {
            if let Some((d, _)) = self.apply(key, targets) {
                best = Some(best.map_or(d, |v: f64| v.max(d)));
            }
        };
        for i in 0..n {
            if min == 1 {
                try_path(&[i]);
            }
            if max == 2 {
                // No real hand at a shelf. Cover both directions of adjacent
                // pairs in each public sample rather than inventing a target.
                if shelf {
                    if n > 1 && min == 2 {
                        try_path(&[i, (i + 1) % n]);
                        try_path(&[(i + 1) % n, i]);
                    }
                } else {
                    for j in 0..n {
                        if i < j || (min == 2 && i > j) {
                            try_path(&[i, j]);
                        }
                    }
                }
            }
        }
        best
    }
}
