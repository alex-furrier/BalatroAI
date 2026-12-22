//! v2.1 fixed-width, little-endian records. All branches start from the same public board.
use super::{ReferenceBoard, probes};
use crate::card::{Card, Suit};
use crate::game::{Game, PERISHABLE_ROUNDS, RENTAL_RATE, State};
use crate::hand_eval::{HAND_TYPES, HandKinds, HandType};
use crate::item_gen::GenCard;
use crate::jokers::{HandInfo, Joker, JokerContext, JokerGlobals};
use crate::preview::PlayPreview;
use crate::rng::BalatroRng;

pub(super) fn modal(g: &Game) -> (&'static [i32], bool) {
    use HandType::*;
    // Last maximum breaks ties toward simpler hands (High Card at reset).
    match HAND_TYPES
        .into_iter()
        .max_by_key(|&h| g.levels.get(h).level)
        .unwrap()
    {
        FlushFive => (&[9; 5], true),
        FlushHouse => (&[9, 9, 9, 7, 7], true),
        FiveOfAKind => (&[9; 5], false),
        StraightFlush => (&[5, 6, 7, 8, 9], true),
        FourOfAKind => (&[9; 4], false),
        FullHouse => (&[9, 9, 9, 7, 7], false),
        Flush => (&[2, 4, 6, 8, 10], true),
        Straight => (&[5, 6, 7, 8, 9], false),
        ThreeOfAKind => (&[9; 3], false),
        TwoPair => (&[9, 9, 7, 7], false),
        Pair => (&[9; 2], false),
        HighCard => (&[9], false),
    }
}

fn events(j: &Joker) -> [f32; 9] {
    // Conditional on a matching discard, never the live rebate rank or next draw.
    let globals = JokerGlobals {
        mail_rank: Some(9),
        castle_suit: Some(Suit::Spades),
        ..Default::default()
    };
    let cards = [Card::new(9, Suit::Spades)];
    let hand = HandInfo {
        full_hand: &cards,
        scoring: &[0],
        text: HandType::HighCard,
        results: &HandKinds(1 << HandType::HighCard.index()),
        held: &[],
    };
    use JokerContext::*;
    [
        Before { hand: &hand },
        Discard {
            other_card: &cards[0],
            full_hand: &cards,
            is_last: true,
        },
        UsingConsumable {
            key: "c_mercury",
            set: "Planet",
            hanged_glass: 0,
        },
        UsingConsumable {
            key: "c_hermit",
            set: "Tarot",
            hanged_glass: 0,
        },
        PlayingCardAdded { count: 1 },
        SettingBlind { boss: false },
        EndingShop,
        SkippingBooster,
        SellingCard,
    ]
    .map(|ctx| {
        let mut next = j.clone();
        let mut rng = BalatroRng::new_preview();
        let effect = next.calculate_joker(&ctx, &globals, &mut rng);
        if rng.preview_draws() != 0 {
            return 0.;
        }
        // Fortune Teller reads a global counter incremented by the Tarot event.
        if matches!(ctx, UsingConsumable { set: "Tarot", .. }) && j.kind.key() == "j_fortune_teller"
        {
            return j.extra as f32;
        }
        let payout = effect.map_or(0., |e| {
            e.dollars
                + e.p_dollars
                + f64::from(e.perkeo_copy || e.create_consumable.is_some() || e.create_stone_card)
        });
        [
            next.mult - j.mult,
            next.x_mult - j.x_mult,
            next.chips - j.chips,
            next.extra - j.extra,
            payout,
        ]
        .into_iter()
        .find(|x| *x != 0.)
        .unwrap_or(0.) as f32
    })
}

fn capability(cash_before: f64, after: &Game) -> [f32; 16] {
    let j = after.jokers.last().unwrap();
    let interest = |cash: f64| {
        if after.no_interest {
            0.
        } else {
            (cash.clamp(0., after.interest_cap) / 5.).floor() * after.interest_amount
        }
    };
    let mut row = [0.; 16];
    row[0] = ((after.dollars - cash_before) / 10.) as f32;
    row[1] = (interest(after.dollars) - interest(cash_before)) as f32;
    row[2] = if j.rental { RENTAL_RATE as f32 } else { 0. };
    row[3] = (after.joker_slots - after.jokers.len() as i64) as f32;
    row[4..13].copy_from_slice(&events(j));
    row[13] = f32::from(
        crate::content::JOKERS
            .iter()
            .any(|c| c.key == j.kind.key() && c.blueprint_compat),
    );
    row[14] = j.perish_tally as f32 / PERISHABLE_ROUNDS as f32;
    row[15] = j.invis_rounds.min(2) as f32 / 2.;
    row
}

fn cells(
    out: &mut Vec<u8>,
    verb: u8,
    slot: u8,
    base: &[PlayPreview; 5],
    after: &[PlayPreview; 5],
    ordered: bool,
    supported: bool,
) {
    for (i, (a, b)) in base.iter().zip(after).enumerate() {
        let mut values =
            [(a.score, b.score), (a.chips, b.chips), (a.mult, b.mult)].map(|(x, y)| {
                let before = (1. + x).log2();
                if verb == 255 {
                    before as f32
                } else {
                    (((1. + y).log2() - before) * 0.5).tanh() as f32
                }
            });
        let valid = supported && a.valid && b.valid && values.iter().all(|x| x.is_finite());
        let mut flags = if valid {
            1
        } else {
            values = [0.; 3];
            4
        };
        if a.luck_dependent || b.luck_dependent {
            flags |= 2;
        }
        if ordered {
            flags |= 8;
        }
        if valid && verb != 255 && values == [0.; 3] {
            flags |= 16;
        }
        out.extend([verb, slot, i as u8, flags]);
        for v in values {
            out.extend(v.to_le_bytes());
        }
    }
}

/// Call with the mask-eligible, visible Joker offers in physical slot order.
pub fn market_record(g: &Game, offers: &[(u8, &GenCard)]) -> Vec<u8> {
    let Some((&last, rest)) = offers.split_last() else {
        return Vec::new();
    };
    let Some(board) = ReferenceBoard::public_board(g) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(80 + offers.len() * 144);
    let base = probes::<5>(&board);
    let copier = |key: &str| matches!(key, "j_blueprint" | "j_brainstorm");
    let ordered = board.jokers.iter().any(|j| copier(j.kind.key()));
    cells(&mut out, 255, 255, &base, &base, ordered, true);
    let pick = g.state == State::PackOpen;
    let mut emit = |mut after: Game, (slot, card): (u8, &GenCard)| {
        let cash_before = after.dollars;
        let mut item = card.clone();
        item.seq = after.jokers.len() as u64 + 1;
        after.add_joker_from_gencard(&item);
        if !pick {
            after.dollars -= item.cost as f64;
        }
        let supported =
            !after.joker_meta.last().unwrap().placeholder && after.rng.preview_draws() == 0;
        cells(
            &mut out,
            if pick { 12 } else { 8 },
            slot,
            &base,
            &probes(&after),
            ordered || copier(&item.center_key),
            supported,
        );
        for x in capability(cash_before, &after) {
            out.extend(x.to_le_bytes());
        }
    };
    // Consume the scratch board for the final (often only) offer.
    for &offer in rest {
        emit(board.clone(), offer);
    }
    emit(board, last);
    out
}
