#![cfg(feature = "shop-preview")]
use balatro_engine::game::shop_preview::v3::Panel;
use balatro_env::core::{EnvConfig, EnvCore};

fn shop() -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("PUBLIC");
    e.build_shop_rung(
        &[],
        &[],
        &[
            "j_tribe",
            "j_family",
            "j_order",
            "j_trio",
            "j_bloodstone",
            "j_duo",
        ]
        .map(String::from),
        3,
        30.,
        "bl_wall",
        1,
    )
    .unwrap();
    e.set_hand_levels(&[("Pair".into(), 5)]).unwrap();
    assert_eq!(e.game.deck.cards.len(), 52);
    e
}

fn rows(e: &EnvCore, discards: u32) -> Vec<[f32; 12]> {
    let mut g = e.game.clone();
    g.round_resets_discards = discards;
    let panel = Panel::new(&g).unwrap();
    g.shop
        .as_ref()
        .unwrap()
        .jokers
        .iter()
        .map(|c| panel.response(None, Some((c, None)), false, false).unwrap())
        .collect()
}

#[test]
fn leveled_pair_does_not_hide_reachable_draws() {
    let e = shop();
    let raw = rows(&e, 0);
    let draw = rows(&e, 3);
    println!("raw {raw:?}\ndraw {draw:?}");
    assert_eq!(draw, rows(&e, 2));
    for (card, r) in e.game.shop.as_ref().unwrap().jokers.iter().zip(&draw) {
        assert!(r[11] > 0.25, "{}: {r:?}", card.center_key);
    }
    for i in 0..3 {
        assert_eq!(raw[i][0], 0.);
        assert!(draw[i][0] > 0., "{i}: {:?}", draw[i]);
    }
    let one = rows(&e, 1);
    assert!(one[1][0] > 0. && one[1][0] < draw[1][0]);
    for (row, expected) in balatro_env::preview_v3::market(&e).iter().zip(&draw) {
        assert_eq!(&row[3..], expected);
    }
}

#[test]
fn targeted_shelf_offers_stay_legal_but_have_no_actor_response() {
    let mut e = shop();
    let s = e.game.shop.as_mut().unwrap();
    for (c, key) in s.jokers.iter_mut().zip([
        "c_chariot",
        "c_death",
        "c_hanged_man",
        "c_strength",
        "c_deja_vu",
    ]) {
        c.center_key = key.into();
        c.cost = 3;
    }
    let offered = balatro_env::preview_v3::market(&e);
    for slot in 0..5 {
        e.validate(&balatro_env::core::Action::Buy(slot)).unwrap();
    }
    assert_eq!(offered.len(), 1);
    assert_eq!(&offered[0][..3], &[8., 5., -1.]); // unrelated Joker survives
    let panel = Panel::new(&e.game).unwrap();
    for c in &e.game.shop.as_ref().unwrap().jokers[..5] {
        assert!(panel
            .response(None, Some((c, None)), false, false)
            .is_none());
    }
    let packed = balatro_env::preview_v3::packed_v32(&e);
    assert!(packed[..5 * 25 * 13].iter().all(|&v| v == 0.));
}

#[test]
fn public_draws_do_not_read_the_hidden_future() {
    let mut e = shop();
    let expected = rows(&e, 2);
    for n in 0..64 {
        e.game.deck.cards.rotate_left(n % 52);
        e.game.deck.cards.reverse();
        e.game.rng = balatro_engine::rng::BalatroRng::new(&format!("TWIN{n}"));
        assert_eq!(rows(&e, 2), expected);
    }
    e.game.boss = "bl_water".into();
    assert_eq!(rows(&e, 3), rows(&e, 0));
    e.game.boss = "bl_wall".into();
    e.set_jokers(&["j_burglar".into()]).unwrap();
    assert_eq!(rows(&e, 3), rows(&e, 0));
    e.set_jokers(&[]).unwrap();
    e.game.deck.cards.truncate(8);
    assert_eq!(rows(&e, 3), rows(&e, 0));
}
