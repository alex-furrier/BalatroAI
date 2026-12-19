use balatro_engine::game::{Game, State};
use balatro_engine::hand_eval::HandType::*;

#[test]
fn todo_uses_the_runtime_order_for_creation_and_reroll() {
    // Bundled Mac LuaJIT, WX000043: draw 9 of 9, then 4 of 8 without Pair.
    let mut g = Game::new_run("WX000043");
    assert!(g.set_todo_order([Pair; 12]).is_err());
    g.set_todo_order([
        HighCard,
        StraightFlush,
        Straight,
        TwoPair,
        FlushFive,
        FiveOfAKind,
        ThreeOfAKind,
        FourOfAKind,
        FlushHouse,
        FullHouse,
        Flush,
        Pair,
    ])
    .unwrap();
    g.debug_add_joker("j_todo_list", None);
    assert_eq!(g.jokers[0].to_do_hand, Some(Pair));
    g.select_blind();
    g.end_round();
    assert_eq!(g.jokers[0].to_do_hand, Some(TwoPair));
}

#[test]
fn expiring_stuntman_restores_slots_without_drawing_during_cleanup() {
    let mut g = Game::new_run("WX000008");
    g.debug_add_joker("j_stuntman", None);
    g.jokers[0].perishable = true;
    g.jokers[0].perish_tally = 1;
    g.select_blind();
    let undrawn: Vec<_> = g.deck.cards.iter().map(|c| (c.suit, c.id)).collect();
    g.blind.as_mut().unwrap().chips = 1.0;
    g.play(vec![0]);
    assert_eq!(g.state, State::RoundEval);
    assert_eq!(g.hand_size, 8);
    assert!(g.jokers[0].debuff);
    let deck: Vec<_> = g.deck.cards.iter().map(|c| (c.suit, c.id)).collect();
    assert!(deck.ends_with(&undrawn));
}

#[test]
fn needle_reverses_a_negative_hand_delta_when_disabled() {
    let mut g = Game::new_run_forced_boss("NEEDLE", Some("bl_needle"));
    g.skip_blind();
    g.skip_blind();
    g.round_resets_hands = 0;
    g.select_blind();
    assert_eq!(g.hands_left, 2);
    g.disable_boss();
    assert_eq!(g.hands_left, 1);
}

#[test]
fn crimson_heart_debuff_survives_only_the_win_overlay() {
    for win_ante in [1, 8] {
        let mut g = Game::new_run_forced_boss("WX000026", Some("bl_final_heart"));
        g.win_ante = win_ante;
        g.skip_blind();
        g.skip_blind();
        g.debug_add_joker("j_mr_bones", None);
        g.select_blind();
        assert!(g.jokers[0].debuff);
        g.blind.as_mut().unwrap().chips = 1.0;
        g.play(vec![0]);
        assert_eq!(g.state, State::RoundEval);
        assert_eq!(g.jokers[0].debuff, win_ante == 1);
        g.cash_out();
        assert!(!g.jokers[0].debuff);
    }
}
