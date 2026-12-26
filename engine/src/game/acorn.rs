//! Amber Acorn: only retail status text anchored to a physical Joker, never
//! a passive bonus or an inferred copy target. Rows travel with the cards.
use super::{Game, State};
use crate::jokers::{Joker, JokerEffect};

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Popup {
    ever: bool,
    silent: u32,
    pub triggered: bool,
    pub chips: f64,
    pub mult: f64,
    pub log_x: f64,
    pub dollars: f64,
    pub again: bool,
    pub upgrade: bool,
}

impl Popup {
    pub fn xmult(&mut self, factor: f64) {
        self.triggered = true;
        self.log_x += factor.log2();
    }

    pub fn main(&mut self, e: &JokerEffect) {
        self.triggered = true;
        self.chips += e.chip_mod;
        self.mult += e.mult_mod;
        if e.x_mult_mod > 0.0 {
            self.xmult(e.x_mult_mod);
        }
        self.dollars += e.dollars;
        self.upgrade |= e.create_consumable.is_some();
    }

    // card.lua:2757–2872. Message-only effects carry no numeric score
    // changes: use the shown amount, not the difference in Joker state.
    pub fn discard(&mut self, joker: &Joker, e: &JokerEffect) {
        self.triggered = true;
        self.dollars += e.dollars;
        match joker.kind.key() {
            "j_green_joker" => self.mult -= 1.0,
            "j_castle" => self.upgrade = true,
            "j_hit_the_road" | "j_yorick" => self.log_x += joker.x_mult.log2(),
            // Ramen's −0.01 X is a decrement message, not a factor.
            _ => {}
        }
    }
}

impl Game {
    fn acorn_active(&self) -> bool {
        self.state == State::SelectingHand
            && self
                .blind
                .as_ref()
                .and_then(|bl| bl.boss.as_ref())
                .is_some_and(|b| b.key == "bl_final_acorn" && !b.disabled)
    }

    pub(super) fn begin_popups(&mut self) {
        if !self.acorn_active() {
            self.popups.clear();
            return;
        }
        self.popups.resize(self.jokers.len(), Popup::default());
        for row in &mut self.popups {
            *row = Popup {
                ever: row.ever || row.triggered,
                silent: row.silent,
                ..Popup::default()
            };
        }
    }

    /// Row-major [24, 8]. Read-only: previews never start or finalize an event.
    pub fn fill_acorn_obs(&self, out: &mut [f32]) {
        assert_eq!(out.len(), 24 * 8);
        out.fill(0.0);
        if !self.acorn_active() {
            return;
        }
        let signed = |v: f64| (v.signum() * v.abs().ln_1p()) as f32;
        for (dst, p) in out.chunks_exact_mut(8).zip(&self.popups) {
            dst.copy_from_slice(&[
                (p.ever || p.triggered) as u8 as f32,
                p.silent as f32 / 4.0,
                p.triggered as u8 as f32,
                signed(p.chips) / 10.0,
                signed(p.mult) / 8.0,
                p.log_x.max(0.0) as f32 / 4.0,
                signed(p.dollars) / 5.0,
                p.again as u8 as f32 * 0.5 + p.upgrade as u8 as f32,
            ]);
            for value in dst {
                if !value.is_finite() {
                    *value = 0.0;
                }
            }
        }
    }

    pub(super) fn scored_popups(&mut self) {
        for row in &mut self.popups {
            if !row.triggered {
                row.silent += 1;
            }
        }
    }
}
