//! Fixed-play counterfactuals. No blind selection, shuffle or live RNG.
use super::{Prep, Scratch, Subset};
use crate::{
    game::{BlindKind, Game},
    rng::BalatroRng,
    scoring::BossState,
};

pub struct Projection {
    pub score: f64,
    pub conditional: bool,
    pub hands: u32,
    pub flint_retention: Option<f64>,
    pub affected: [f32; 6],
}

impl Game {
    /// Replay the same visible cards in hand order. For an upcoming boss,
    /// freeze the build and deal, resetting round-local scoring counters.
    /// An active boss keeps its actual state (including disable and Eye/Mouth).
    pub fn project_boss(&self, sub: &Subset, unseen: impl Fn(&str) -> bool) -> Projection {
        let active = self
            .blind
            .as_ref()
            .is_some_and(|b| b.kind == BlindKind::Boss);
        let mut prep = Prep::new(self, None);
        let mut hand = self.hand.clone();
        let mut hands = self.round_resets_hands.max(1);
        if !active {
            prep.boss = Some(BossState::new(&self.boss));
            prep.hook = self.boss == "bl_hook";
            prep.tooth = self.boss == "bl_tooth";
            prep.levels.reset_played_this_round();
            prep.globals.hands_played_this_round = 0;
            prep.globals.discards_used = 0;
            prep.discards_left = if self.boss == "bl_water" {
                0
            } else {
                self.round_resets_discards
            };
            prep.hands_left = hands - 1;
            for c in &mut hand {
                prep.boss.as_ref().unwrap().debuff_card(
                    c,
                    prep.globals.smeared,
                    prep.globals.pareidolia,
                );
            }
        }
        if prep
            .boss
            .as_ref()
            .is_some_and(|b| !b.disabled && b.key == "bl_needle")
        {
            hands = 1;
            prep.hands_left = 0;
        }
        let mut sc = Scratch::new(&prep.levels);
        let mut rng = BalatroRng::new_preview();
        let pv = prep.run_on(&hand, &mut sc, &mut rng, sub, 0);
        let conditional = pv.luck_dependent
            || pv.pre_scoring_random
            || (!active
                && matches!(
                    self.boss.as_str(),
                    "bl_final_acorn"
                        | "bl_final_heart"
                        | "bl_final_bell"
                        | "bl_manacle"
                        | "bl_house"
                        | "bl_wheel"
                        | "bl_mark"
                ));

        // Compare Flint with a neutral blind, keeping the same build, cards
        // and round counters. Strip any current boss's reversible debuffs.
        for c in &mut hand {
            c.debuff = c.perma_debuff;
        }
        let mut flint_retention = None;
        if unseen("bl_flint") {
            prep.boss = None;
            prep.tooth = false;
            prep.hook = false;
            let base = prep.run_on(&hand, &mut sc, &mut rng, sub, 0).score;
            if base > 0. && base.is_finite() {
                prep.boss = Some(BossState::new("bl_flint"));
                flint_retention = Some(prep.run_on(&hand, &mut sc, &mut rng, sub, 0).score / base);
            }
        }
        let affected = [
            "bl_plant",
            "bl_head",
            "bl_goad",
            "bl_club",
            "bl_window",
            "bl_pillar",
        ]
        .map(|key| {
            if !unseen(key) {
                return 0.;
            }
            let rule = BossState::new(key);
            let mut count = 0;
            for mut card in hand.iter().copied() {
                rule.debuff_card(&mut card, prep.globals.smeared, prep.globals.pareidolia);
                count += usize::from(card.debuff && !card.perma_debuff);
            }
            count as f32 / hand.len() as f32
        });
        Projection {
            score: pv.score,
            conditional,
            hands,
            flint_retention,
            affected,
        }
    }
}
