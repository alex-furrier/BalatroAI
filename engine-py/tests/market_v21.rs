#![cfg(feature = "shop-preview")]
use balatro_engine::card::{Card, Enhancement, Seal, Suit};
use balatro_engine::game::{Game, PackItem, PackState, State};
use balatro_engine::hand_eval::HandType;
use balatro_engine::preview::PreviewMode;
use balatro_engine::rng::BalatroRng;
use balatro_env::core::{EnvConfig, EnvCore};
use balatro_env::shop_preview::market;
use balatro_env::spec::{JX_INVIS_READY, JX_INVIS_ROUNDS};

fn shop(keys: &[&str]) -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("V21SHOP");
    e.build_shop_rung(
        &["j_hanging_chad".into()],
        &[],
        &keys.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        1,
        30.,
        "bl_wall",
        0,
    )
    .unwrap();
    e
}
fn value(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap())
}

// A fresh real purchase followed by a separate luck-free engine call per probe.
fn oracle(g: &Game, i: usize) -> [f64; 3] {
    let hands: [&[i32]; 5] = [
        &[10, 7],
        &[13, 7],
        &[10, 13, 10, 13, 7],
        &[9, 9, 13],
        &[9, 9, 9],
    ];
    let mut live = g.clone();
    let mut round = Game::new_run("PROBE");
    round.select_blind();
    live.blind = round.blind;
    live.state = State::SelectingHand;
    live.hands_left = live.round_resets_hands;
    live.discards_left = live.round_resets_discards;
    live.hand = hands[i]
        .iter()
        .enumerate()
        .map(|(k, &r)| {
            Card::new(
                r,
                [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds][k % 4],
            )
        })
        .collect();
    if i == 3 {
        live.hand[2].enhancement = Enhancement::Steel;
        live.hand[2].seal = Some(Seal::Red);
    }
    let p = live.preview_play(
        &(0..hands[i].len() - usize::from(i != 4)).collect::<Vec<_>>(),
        PreviewMode::LuckFree,
    );
    assert!(p.valid);
    [p.score, p.chips, p.mult].map(|x| (1. + x).log2())
}

#[test]
fn thirty_cells_and_hidden_worlds() {
    for key in [
        "j_photograph",
        "j_blueprint",
        "j_joker",
        "j_bootstraps",
        "j_hologram",
        "j_green_joker",
    ] {
        let mut e = shop(&[key]);
        e.game.levels.level_up(HandType::ThreeOfAKind, 3);
        let digest = e.game.rng.digest();
        let data = market(&e);
        assert_eq!(data.len(), 224);
        assert_eq!(digest, e.game.rng.digest());
        let mut after = e.game.clone();
        assert!(after.buy_joker(0));
        for i in 0..5 {
            let base = oracle(&e.game, i);
            let changed = oracle(&after, i);
            assert_eq!(&data[i * 16..i * 16 + 3], &[255, 255, i as u8]);
            let pos = 80 + i * 16;
            assert_eq!(&data[pos..pos + 3], &[8, 0, i as u8]);
            assert_eq!(data[pos + 3] & 1, 1);
            for k in 0..3 {
                let expected = ((changed[k] - base[k]) / 2.).tanh();
                assert!((value(&data, i * 16 + 4 + k * 4) as f64 - base[k]).abs() < 1e-6);
                assert!(
                    (value(&data, pos + 4 + k * 4) as f64 - expected).abs() < 1e-6,
                    "{key} probe {i} field {k}"
                );
            }
        }
        for seed in 0..32 {
            e.game.deck.cards.rotate_left(1);
            e.game.rng = BalatroRng::new(&format!("OTHER{seed}"));
            assert_eq!(data, market(&e));
        }
        e.game.levels.level_up(HandType::Pair, 10);
        assert_ne!(data, market(&e));
    }
}

#[test]
fn ledger_lifecycle_and_pack_price() {
    let mut e = shop(&["j_invisible"]);
    let c = &mut e.game.shop.as_mut().unwrap().jokers[0];
    c.rental = true;
    c.perishable = true;
    c.cost = 7;
    let data = market(&e);
    assert_eq!(value(&data, 160), -0.7);
    assert_eq!(value(&data, 164), -1.);
    assert_eq!(value(&data, 168), 3.);
    assert_eq!(value(&data, 172), 3.);
    assert_eq!(value(&data, 216), 1.);
    assert_eq!(value(&data, 220), 0.);
    let card = e.game.shop.as_mut().unwrap().jokers.remove(0);
    e.game.state = State::PackOpen;
    e.game.pack = Some(PackState {
        key: "p_buffoon_normal_1".into(),
        kind: "Buffoon",
        choices_left: 1,
        cards: vec![PackItem { card, seal: None }],
        hand_dealt: false,
        interrupt: State::Shop,
    });
    let pack = market(&e);
    assert_eq!(pack[80], 12);
    assert_eq!(value(&pack, 160), 0.);
    assert_eq!(value(&pack, 164), 0.);
    e.set_jokers(&["j_invisible".into()]).unwrap();
    for rounds in [1, 2] {
        e.game.jokers[0].invis_rounds = rounds;
        let obs = e.obs();
        assert_eq!(obs.jokers_x[JX_INVIS_ROUNDS], rounds as f32 / 2.);
        assert_eq!(obs.jokers_x[JX_INVIS_READY], f32::from(rounds == 2));
    }
}
