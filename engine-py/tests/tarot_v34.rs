#![cfg(feature = "shop-preview")]
use balatro_engine::{
    card::{Card, Edition, Enhancement, Seal, Suit},
    game::{PackItem, PackState, State},
    item_gen::{self, get_current_pool, mark_card_created, PoolType},
    rng::BalatroRng,
};
use balatro_env::{
    core::{Action, EnvConfig, EnvCore},
    tarot::fill_masked,
    whatif,
};

fn shelf(keys: &[&str]) -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("AX000001");
    e.build_shop_rung(
        &["j_joker".into()],
        &[],
        &vec!["j_joker".into(); keys.len()],
        8,
        7.,
        "bl_final_acorn",
        1,
    )
    .unwrap();
    for (c, key) in e.game.shop.as_mut().unwrap().jokers.iter_mut().zip(keys) {
        c.center_key = key.to_string();
        c.cost = 3;
        mark_card_created(&mut e.game.item_ctx, key);
    }
    e
}

fn facts(e: &EnvCore) -> ([f32; 48], [f32; 4]) {
    let mut shop = [f32::NAN; 48];
    let mut pool = [f32::NAN; 4];
    fill_masked(e, &e.masks(), &mut shop, &mut pool);
    assert!(shop.iter().chain(&pool).all(|x| x.is_finite()));
    (shop, pool)
}

#[test]
fn owned_donors_ignore_order_private_ids_and_stone_substrate() {
    let mut e = shelf(&[
        "c_death",
        "c_cryptid",
        "c_strength",
        "c_star",
        "c_chariot",
        "c_medium",
    ]);
    assert!(e.game.hand.is_empty());
    assert_eq!(&facts(&e).0[2..5], &[0.; 3]);
    let mut donor = Card::new(14, Suit::Spades);
    donor.seal = Some(Seal::Red);
    donor.enhancement = Enhancement::Steel;
    e.game.deck.cards.push(donor);
    assert_eq!(&facts(&e).0[2..5], &[1., 0., 1.]);
    let mut stone = Card::new(2, Suit::Diamonds);
    stone.enhancement = Enhancement::Stone;
    stone.edition = Some(Edition::Foil);
    e.game.discard_pile.push(stone);
    let expected = facts(&e);
    assert_eq!(&expected.0[..8], &[0., 0., 1., 1., 1., 0., 0., 1.]);
    assert_eq!(&expected.0[9..13], &[1., 1., 1., 1.]);
    assert_eq!(expected.0[21], 2. / 8.);
    assert_eq!(expected.0[29], 3. / 54.);
    assert_eq!(expected.0[37], 52. / 54.);
    assert_eq!(expected.0[45], 53. / 54.);
    for seed in 0..64 {
        let mut w = whatif::world(&e, seed);
        for c in w.game.deck.cards.iter_mut().chain(&mut w.game.discard_pile) {
            c.sort_id = seed;
            if c.is_stone() {
                c.id = 14;
                c.suit = Suit::Hearts;
            }
        }
        assert_eq!(facts(&w), expected);
    }
}

#[test]
fn edit_ceilings_respect_small_decks_ace_wrap_and_stones() {
    let mut e = shelf(&["c_hanged_man", "c_strength", "c_star", "c_ouija"]);
    e.game.deck.cards = vec![Card::new(14, Suit::Spades)];
    assert_eq!(facts(&e).0[1], -0.5);
    e.game.deck.cards.push(Card::new(2, Suit::Diamonds));
    let mut stone = Card::new(14, Suit::Spades);
    stone.enhancement = Enhancement::Stone;
    e.game.deck.cards.push(stone);
    let (shop, _) = facts(&e);
    assert_eq!(shop[1], -1.);
    assert_eq!(shop[13], 1. / 8.);
    assert_eq!(shop[21], 1. / 3.);
    assert_eq!(shop[29], 0.);
}

#[test]
fn buy_use_pays_after_price_and_never_for_hold() {
    for key in ["c_hermit", "c_temperance"] {
        for cash in [7., 100.] {
            let mut e = shelf(&[key, "j_joker", "c_pluto"]);
            e.game.dollars = cash;
            if cash > 50. {
                e.game.joker_meta[0].extra_value = 60.;
            }
            let (mut shop, mut pool) = facts(&e);
            assert_eq!(&shop[6..8], &[1., 1.]);
            assert_eq!(&shop[8..], &[0.; 40]);
            let gain = shop[0];
            let mut masks = e.masks();
            masks.shop_buy_and_use[0] = false;
            fill_masked(&e, &masks, &mut shop, &mut pool);
            assert_eq!(&shop[..8], &[0., 0., 0., 0., 0., 0., 0., 1.]);
            e.step(&Action::BuyAndUse(0)).unwrap();
            assert_eq!(gain, (e.game.dollars - cash + 3.) as f32 / 20.);
        }
    }
    use balatro_engine::challenge::{challenge_by_id, ChallengeRules};
    let mut e = shelf(&["c_temperance"]);
    e.game.challenge = Some(ChallengeRules::parse(
        challenge_by_id("c_inflation_1").unwrap(),
    ));
    e.game.joker_meta[0].base_cost = 5;
    assert_eq!(facts(&e).0[0], 3. / 20.);
    e.step(&Action::BuyAndUse(0)).unwrap();
    assert_eq!(e.game.dollars, 7.);

    let mut e = shelf(&["c_hermit"]);
    e.game.dollars = 2.;
    assert_eq!(facts(&e).0, [0.; 48]);
    e.game.bankrupt_at = -20.;
    assert_eq!(&facts(&e).0[..8], &[0., 0., 0., 0., 0., 0., 1., 1.]);
}

#[test]
fn capacity_tracks_negative_removal_full_tray_and_actual_spawns() {
    let mut e = shelf(&["c_emperor", "c_high_priestess", "c_death", "c_hermit"]);
    e.game.shop.as_mut().unwrap().jokers[2].edition = Some(item_gen::Edition::Negative);
    assert_eq!(facts(&e).0[5], 1.);
    e.game.debug_add_consumable("c_pluto");
    let (shop, pool) = facts(&e);
    assert_eq!((shop[5], shop[13], pool[3]), (0.5, 0.5, 0.25));
    e.step(&Action::BuyAndUse(0)).unwrap();
    let (shop, pool) = facts(&e);
    assert_eq!(pool[3], 0.);
    assert_eq!(&shop[..16], &[0.; 16]);
    assert_eq!(&shop[22..24], &[1., 0.]);
    e.game.consumables[0].negative = true;
    e.game.consumable_slots += 1;
    assert_eq!(facts(&e).1[3], 0.25);
    assert!(e.game.sell_consumable(0));
    assert_eq!(facts(&e).1[3], 0.25);
}

fn check_pool(e: &EnvCore) {
    let (native, _) = get_current_pool(
        &mut BalatroRng::new_preview(),
        &e.game.item_ctx,
        PoolType::Tarot,
        None,
        false,
        "",
    );
    let keys: Vec<_> = native.into_iter().flatten().collect();
    let n = keys.len() as f32;
    let p = facts(e).1;
    let cash = if keys.contains(&"c_hermit") {
        e.game.dollars.clamp(0., 20.) as f32
    } else {
        0.
    } + if keys.contains(&"c_temperance") {
        (0..e.game.jokers.len())
            .map(|i| e.game.joker_sell_value(i))
            .sum::<f64>() as f32
    } else {
        0.
    };
    assert!((p[0] - cash / 20. / n).abs() < 1e-6);
    assert_eq!(
        p[1],
        keys.iter()
            .filter(|k| matches!(**k, "c_death" | "c_strength" | "c_hanged_man"))
            .count() as f32
            / n
    );
    assert_eq!(
        p[2],
        keys.iter()
            .filter(|k| matches!(
                **k,
                "c_magician"
                    | "c_empress"
                    | "c_heirophant"
                    | "c_lovers"
                    | "c_chariot"
                    | "c_justice"
                    | "c_devil"
                    | "c_tower"
            ))
            .count() as f32
            / n
    );
}

#[test]
fn public_blockers_follow_native_removal_showman_bans_and_fallback() {
    let mut e = shelf(&["c_hermit", "c_death"]);
    e.game.debug_add_consumable("c_death");
    e.game.debug_add_consumable("c_death");
    check_pool(&e);
    assert!(e.game.sell_consumable(0));
    check_pool(&e);
    assert!(e.game.sell_consumable(0));
    check_pool(&e); // last owned removal clears even the remaining shelf mark
    let before = facts(&e);
    mark_card_created(&mut e.game.item_ctx, "c_empress");
    assert_eq!(facts(&e), before); // unobserved mark is not a public pack
    let mut card = e.game.shop.as_ref().unwrap().jokers[0].clone();
    card.center_key = "c_empress".into();
    e.game.state = State::PackOpen;
    e.game.pack = Some(PackState {
        key: "p_arcana_normal_1".into(),
        kind: "Arcana",
        choices_left: 1,
        cards: vec![PackItem { card, seal: None }],
        hand_dealt: true,
        interrupt: State::Shop,
    });
    assert_eq!(facts(&e).0, [0.; 48]);
    check_pool(&e);
    e.game.debug_add_joker("j_ring_master", None);
    check_pool(&e);
    assert_eq!(facts(&e).1[1], 3. / 22.);
    for c in balatro_engine::content::TAROTS {
        e.game.item_ctx.banned_keys.insert(c.key.into());
    }
    check_pool(&e);
    assert_eq!(&facts(&e).1[..3], &[0., 1., 0.]);
}

#[test]
fn acorn_does_not_read_private_seats() {
    let mut e = shelf(&[]);
    e.game.debug_add_joker("j_ring_master", None);
    e.step(&Action::EndShop).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    for _ in 0..2 {
        assert_eq!(facts(&e), ([0.; 48], [0.; 4]));
        e.game.jokers.reverse();
        e.game.joker_meta.reverse();
    }
}
