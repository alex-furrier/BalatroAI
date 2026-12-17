//! Optional immediate changes, indexed by pre-action seat. No generated identities.
use super::*;
use crate::game::BlindKind;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CounterDelta {
    pub valid: bool,
    pub chips: f64,
    pub mult: f64,
    pub x_mult: f64,
    pub extra: f64,
    pub reset: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Transition {
    pub counters: [CounterDelta; 10],
    /// Passes through scoring and held loops, including the initial pass.
    pub activations_valid: bool,
    pub played: u32,
    pub faces: u32,
    pub held: u32,
    pub cash: Option<f64>,
    /// Net occupied consumable slots and playing cards across all zones.
    pub consumables: Option<i32>,
    pub cards: Option<i32>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Events {
    pub played: u32,
    pub faces: u32,
    pub held: u32,
    pub created: u32,
}

pub(super) struct Visibility {
    public: bool,
    ledger: bool,
    boss: bool,
}

impl Visibility {
    pub(super) fn new(g: &Game) -> Self {
        let blind = g.blind.as_ref();
        let public = !blind
            .and_then(|b| b.boss.as_ref())
            .is_some_and(|b| b.key == "bl_final_acorn")
            && !g.hand.iter().any(|c| c.face_down || c.is_stone());
        // The scorer stops before destruction, After, refill and end-round events.
        // Only certify the ledger on boards whose remaining hooks are covered.
        // Activation counts do not need this restriction.
        let ledger = public
            && g.challenge.is_none()
            && g.jokers.len() <= 10
            && g.jokers.iter().all(|j| {
                matches!(
                    j.kind.key(),
                    "j_square"
                        | "j_ride_the_bus"
                        | "j_trousers"
                        | "j_green_joker"
                        | "j_vagabond"
                        | "j_dna"
                        | "j_trading"
                        | "j_campfire"
                        | "j_blueprint"
                        | "j_brainstorm"
                        | "j_photograph"
                        | "j_hanging_chad"
                        | "j_sock_and_buskin"
                        | "j_mime"
                        | "j_baron"
                        | "j_pareidolia"
                        | "j_joker"
                        | "j_wee"
                        | "j_hologram"
                )
            });
        Self {
            public,
            ledger,
            boss: blind.is_some_and(|b| b.kind == BlindKind::Boss),
        }
    }
}

impl Transition {
    fn compare(&mut self, before: &[Joker], after: &[Joker], sold: Option<usize>, scored: bool) {
        for (i, (a, b)) in before.iter().zip(after).enumerate() {
            if Some(i) == sold {
                continue;
            }
            // Bus can reset from zero to zero. Its only other active Before branch adds one.
            let reset = !a.debuff
                && ((scored && a.kind.key() == "j_ride_the_bus" && b.mult == 0.0)
                    || (a.kind.key() == "j_campfire" && b.x_mult < a.x_mult));
            self.counters[i] = CounterDelta {
                valid: true,
                chips: b.chips - a.chips,
                mult: b.mult - a.mult,
                x_mult: b.x_mult - a.x_mult,
                extra: b.extra - a.extra,
                reset,
            };
        }
    }
}

impl Prep {
    pub(super) fn transition(
        &self,
        p: &PlayPreview,
        events: Events,
        sc: &mut Scratch,
        hand: &[Card],
        n: usize,
        drop_held: u32,
    ) -> Transition {
        if !self.visibility.public
            || drop_held != 0
            || p.played_face_down
            || p.held_face_down
            || self.hook
            || p.luck_dependent
            || hand.iter().any(|c| c.is_stone())
        {
            return Transition::default();
        }
        let mut t = Transition {
            activations_valid: true,
            played: events.played,
            faces: events.faces,
            held: events.held,
            ..Transition::default()
        };
        if !self.visibility.ledger {
            return t;
        }
        // Game::round_lost_or_saved passes the boss flag even on a loss.
        let exhausted =
            self.hands_left == 0 || (sc.held.is_empty() && self.globals.deck_count == 0);
        if (p.clears_blind || exhausted) && self.visibility.boss {
            let mut rng = BalatroRng::new_preview();
            for j in &mut sc.jokers {
                j.calculate_joker(
                    &JokerContext::EndOfRound {
                        game_over: !p.clears_blind,
                        boss_defeated: true,
                    },
                    &self.globals,
                    &mut rng,
                );
            }
        }
        t.compare(&self.jokers, &sc.jokers, None, !p.debuffed_hand);
        if !p.clears_blind
            || (!self.jokers.iter().any(|j| j.rental)
                && !sc.held.iter().any(|c| c.enhancement == Enhancement::Gold))
        {
            t.cash = Some(
                p.dollars
                    - if p.ox_zeroes_dollars {
                        self.globals.dollars
                    } else {
                        p.tooth_cost
                    },
            );
        }
        if !p.clears_blind || !sc.held.iter().any(|c| c.seal == Some(Seal::Blue)) {
            t.consumables = Some(events.created as i32);
        }
        if !hand.iter().any(|c| c.enhancement == Enhancement::Glass) {
            t.cards = Some((sc.held.len() + n) as i32 - hand.len() as i32);
        }
        t
    }
}

impl Game {
    /// Real hand slots. Do not draw replacements or instantiate generated cards.
    pub fn preview_discard_transition(&self, positions: &[usize]) -> Transition {
        let mut t = Transition::default();
        let Some(s) = Subset::from_positions(positions) else {
            return t;
        };
        if self.state != State::SelectingHand
            || self.discards_left == 0
            || self.blind.is_none()
            || !Visibility::new(self).ledger
            || positions.iter().any(|&i| i >= self.hand.len())
            || self
                .hand
                .iter()
                .enumerate()
                .any(|(i, c)| c.forced_selection && !positions.contains(&i))
        {
            return t;
        }
        let full: Vec<_> = s.to_vec().iter().map(|&i| self.hand[i]).collect();
        let mut js = self.jokers.clone();
        let mut rng = BalatroRng::new_preview();
        let mut g = JokerGlobals {
            discards_used: self.discards_used,
            dollars: self.dollars,
            joker_count: js.len(),
            ..Default::default()
        };
        let mut created = 0;
        let mut removed = 0;
        for (i, card) in full.iter().enumerate() {
            if !card.debuff
                && card.seal == Some(Seal::Purple)
                && self.consumables.len() + created < self.consumable_slots
            {
                created += 1;
            }
            let ctx = JokerContext::Discard {
                full_hand: &full,
                other_card: card,
                is_last: i + 1 == full.len(),
            };
            let mut destroy = false;
            for j in 0..js.len() {
                if let Some(e) = calculate_joker_at(&mut js, j, &ctx, &g, &mut rng) {
                    g.dollars += e.dollars;
                    destroy |= e.remove_card;
                }
            }
            removed += i32::from(destroy);
        }
        if full.len() == self.hand.len()
            && self.deck.cards.is_empty()
            && self
                .blind
                .as_ref()
                .is_some_and(|b| b.kind == BlindKind::Boss)
        {
            for j in &mut js {
                j.calculate_joker(
                    &JokerContext::EndOfRound {
                        game_over: true,
                        boss_defeated: true,
                    },
                    &g,
                    &mut rng,
                );
            }
        }
        t.compare(&self.jokers, &js, None, false);
        t.cash = Some(g.dollars - self.dollars);
        t.consumables = Some(created as i32);
        t.cards = Some(-removed);
        t
    }

    /// Caller gates the verb/slot by the environment mask. `joker=false` sells a consumable.
    pub fn preview_sale_transition(&self, joker: bool, slot: usize) -> Transition {
        let mut t = Transition::default();
        if !Visibility::new(self).ledger || self.state == State::GameOver {
            return t;
        }
        let sold = joker.then_some(slot);
        let price = if joker {
            if slot >= self.joker_meta.len() || self.jokers.get(slot).is_none_or(|j| j.eternal) {
                return t;
            }
            self.joker_sell_value(slot)
        } else {
            if slot >= self.consumables.len() {
                return t;
            }
            self.consumable_sell_value(slot)
        };
        let mut js = self.jokers.clone();
        let mut rng = BalatroRng::new_preview();
        let g = JokerGlobals {
            joker_count: js.len(),
            ..Default::default()
        };
        for i in 0..js.len() {
            if Some(i) != sold {
                calculate_joker_at(&mut js, i, &JokerContext::SellingCard, &g, &mut rng);
            }
        }
        t.compare(&self.jokers, &js, sold, false);
        t.cash = Some(price);
        t.cards = Some(0);
        t.consumables = Some(if joker { 0 } else { -1 });
        t
    }
}
