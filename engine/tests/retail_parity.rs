use balatro_engine::card::{Card, Suit};
use balatro_engine::game::{BlindState, Game, State};

fn boss_round(seed: &str, ante: i32, boss: &str) -> Game {
    let mut g = Game::new_run(seed);
    g.ante = ante;
    g.boss = boss.into();
    g.blind_states = [BlindState::Skipped, BlindState::Skipped, BlindState::Select];
    g.select_blind();
    g
}

fn king_of_clubs(c: &Card) -> bool {
    c.suit == Suit::Clubs && c.id == 13
}

#[test]
fn mercury_after_plant_does_not_redebuff_arcana_hand() {
    let mut g = boss_round("GOLD0001", 7, "bl_plant");
    g.debug_add_consumable("c_mercury");
    assert!(
        g.hand
            .iter()
            .chain(&g.deck.cards)
            .find(|c| king_of_clubs(c))
            .unwrap()
            .debuff
    );
    g.chips = g.blind.as_ref().unwrap().chips;
    g.end_round();
    let king = g.deck.cards.iter().position(king_of_clubs).unwrap();
    assert!(!g.deck.cards[king].debuff);
    assert!(g.use_consumable(0, vec![]));
    assert!(!g.deck.cards[king].debuff);
    g.cash_out();
    g.shop.as_mut().unwrap().boosters[1].center_key = "p_arcana_jumbo_1".into();
    g.dollars = 69.0;
    // Put the affected card on top without replaying the preceding seven antes.
    let king = g.deck.cards.iter().position(king_of_clubs).unwrap();
    let top = g.deck.cards.len() - 1;
    g.deck.cards.swap(king, top);
    assert!(g.buy_pack(1));
    assert!(!g.hand.iter().find(|c| king_of_clubs(c)).unwrap().debuff);
}

#[test]
fn losing_showdown_sets_retail_flag_but_is_not_a_win() {
    let mut g = boss_round("VL18P82N", 8, "bl_final_vessel");
    g.hands_left = 1;
    g.play(vec![0, 3, 4]);
    assert_eq!(g.state, State::GameOver);
    assert!(g.retail_won);
    assert!(!g.won);
}

#[test]
fn retail_flag_requires_win_ante_boss_and_survives_cash_out() {
    let mut g = boss_round("VL18P82N", 7, "bl_plant");
    g.hands_left = 1;
    g.play(vec![0]);
    assert_eq!(g.state, State::GameOver);
    assert!(!g.retail_won);

    let mut g = boss_round("F57VSZ8J", 8, "bl_final_vessel");
    g.chips = g.blind.as_ref().unwrap().chips;
    g.end_round();
    assert!(g.won && g.retail_won);
    g.cash_out();
    assert!(g.won && g.retail_won);
}
