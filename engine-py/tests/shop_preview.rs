#![cfg(feature = "shop-preview")]
use balatro_engine::card::{Card, Enhancement, Seal, Suit};
use balatro_engine::game::{Game, PackItem, PackState, State};
use balatro_engine::item_gen::{Edition, GenCard};
use balatro_engine::rng::BalatroRng;
use balatro_env::core::{EnvConfig, EnvCore};
use balatro_env::shop_preview::{append, WIDTH};

fn shop() -> EnvCore {
    let mut env = EnvCore::new(EnvConfig::default().with_obs_version(5));
    env.reset("PUBLIC");
    env.build_shop_rung(
        &["j_hanging_chad".into()],
        &[],
        &["j_photograph".into()],
        1,
        20.,
        "bl_wall",
        1,
    )
    .unwrap();
    env
}

fn read(e: &EnvCore) -> Vec<f64> {
    let mut data = Vec::new();
    append(e, 7, &mut data);
    data
}

fn item(key: &str, cost: i64) -> GenCard {
    GenCard {
        center_key: key.into(),
        cost,
        front_key: None,
        edition: None,
        todo_pick: None,
        eternal: false,
        perishable: false,
        rental: false,
        seq: 100,
        couponed: false,
    }
}

// Independent oracle: play the actual cards through Game::play, not preview_play.
fn actual(g: &Game) -> [f64; 4] {
    let probes: [&[i32]; 4] = [&[10, 7], &[13, 7], &[10, 13, 10, 13, 7], &[9, 9, 13]];
    std::array::from_fn(|i| {
        let mut game = Game::new_run("PROBES");
        game.select_blind();
        game.blind.as_mut().unwrap().chips = 1e12;
        game.levels = g.levels.clone();
        game.jokers = g.jokers.clone();
        game.joker_meta = g.joker_meta.clone();
        game.dollars = g.dollars;
        game.hand = probes[i]
            .iter()
            .enumerate()
            .map(|(k, &rank)| {
                let mut c = Card::new(
                    rank,
                    [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][k % 4],
                );
                c.sort_id = k as u64 + 1;
                c.unique_val = 1. - c.sort_id as f64 / 1603301.;
                c
            })
            .collect();
        if i == 3 {
            game.hand[2].enhancement = Enhancement::Steel;
            game.hand[2].seal = Some(Seal::Red);
        }
        (1. + game.play((0..probes[i].len() - 1).collect()).score).log10()
    })
}

fn verify(row: &[f64], before: &Game, after: &Game) {
    assert_eq!(row[4], 1.);
    assert_eq!(row[5], after.dollars - before.dollars);
    let a = actual(before);
    let b = actual(after);
    assert_eq!(&row[8..], &std::array::from_fn::<_, 4, _>(|i| b[i] - a[i]));
}

#[test]
fn actual_direct_and_swap_preserve_order_price_and_capacity() {
    let mut e = shop();
    let direct = read(&e);
    assert_eq!(&direct[..8], &[7., 8., 0., -1., 1., -5., -1., 0.]);
    assert_eq!(direct[8], 0.);
    assert!(direct[9] > 0.);
    let mut g = e.game.clone();
    assert!(g.buy_joker(0));
    verify(&direct, &e.game, &g);
    e.game.joker_slots = 1;
    e.game.dollars = 3.;
    let swap = read(&e);
    assert_eq!(swap.len(), WIDTH);
    assert_eq!(&swap[3..8], &[0., 1., -3., 0., 0.]);
    let mut g = e.game.clone();
    assert!(g.sell_joker(0) && g.buy_joker(0));
    verify(&swap, &e.game, &g);
    e.game.dollars = 2.;
    assert!(read(&e).is_empty());
    e.game.dollars = 20.;
    e.game.jokers[0].eternal = true;
    assert!(read(&e).is_empty());
    e.game.shop.as_mut().unwrap().jokers[0].edition = Some(Edition::Negative);
    assert_eq!(&read(&e)[3..7], &[-1., 1., -5., 0.]);
}

#[test]
fn voucher_card_consumable_and_revealed_planet() {
    let mut e = shop();
    let s = e.game.shop.as_mut().unwrap();
    s.voucher = Some(item("v_antimatter", 10));
    s.extra_vouchers.push(item("v_crystal_ball", 10));
    s.jokers = vec![item("c_mercury", 3), item("m_steel", 2)];
    s.jokers[1].front_key = Some("S_9".into());
    let rows = read(&e);
    assert_eq!(rows.len(), WIDTH * 4);
    for (r, expected) in rows.chunks_exact(WIDTH).zip([
        (0., -3., 0., -1.),
        (1., -2., 0., 0.),
        (6., -10., 1., 0.),
        (4., -10., 0., 1.),
    ]) {
        assert_eq!((r[2], r[5], r[6], r[7]), expected);
    }
    e.game.state = State::PackOpen;
    e.game.pack = Some(PackState {
        key: "p_celestial_normal_1".into(),
        kind: "Celestial",
        choices_left: 1,
        cards: vec![PackItem {
            card: item("c_mercury", 3),
            seal: None,
        }],
        hand_dealt: false,
        interrupt: State::Shop,
    });
    let pick = read(&e);
    assert_eq!(&pick[..8], &[7., 12., 0., -1., 1., 0., 0., 0.]);
    assert!(pick[11] > 0.);
    let mut g = e.game.clone();
    assert!(g.pack_pick(0, vec![]));
    verify(&pick, &e.game, &g);
}

#[test]
fn hidden_twins_are_identical_and_concealment_abstains() {
    let mut e = shop();
    e.game.debug_add_joker("j_blueprint", None);
    let original = e.obs();
    let digest = e.game.rng.digest();
    let first = read(&e);
    assert!(!first.is_empty());
    assert_eq!(e.game.rng.digest(), digest);
    assert_eq!(e.obs().sub_play, original.sub_play);
    for k in 0..24 {
        e.game.deck.cards.rotate_left(1);
        e.game.rng = BalatroRng::new(&format!("FUTURE{k}"));
        e.game.voucher = format!("PRIVATE{k}");
        assert_eq!(first, read(&e));
    }
    e.game.shop.as_mut().unwrap().jokers[0].edition = Some(Edition::Foil);
    assert_ne!(first, read(&e));
    e.reset("ACORN");
    e.set_jokers(&["j_joker".into(), "j_blueprint".into()])
        .unwrap();
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    assert!(read(&e).is_empty());
    // Also exercise the firewall independently of the ordinary phase guard.
    e.game.state = State::Shop;
    e.game.shop = shop().game.shop;
    e.game.dollars = 20.;
    assert!(e.masks().shop_buy_at(0));
    for _ in 0..2 {
        assert!(read(&e).is_empty());
        e.game.jokers.swap(0, 1);
        e.game.joker_meta.swap(0, 1);
    }
}
