#![cfg(feature = "shop-preview")]
use balatro_engine::game::{PackItem, PackState, State};
use balatro_engine::preview::SUBSETS;
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::{edits, moves, preview_v3, refill, spec::*};

fn shop(boss: &str) -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(5));
    e.reset("AX000001");
    e.build_shop_rung(
        &["j_joker".into(), "j_blueprint".into()],
        &[],
        &["j_bull".into()],
        8,
        50.,
        boss,
        1,
    )
    .unwrap();
    e
}

fn check(e: &EnvCore) {
    let real = e.masks();
    let observed = real.obs_space(e.hand_perm());
    let roles = &e.obs().roles;
    let compare = |cold: Vec<f32>, fill: &dyn Fn(&mut [f32])| {
        let mut out = vec![f32::NAN; cold.len()];
        fill(&mut out);
        for (i, (a, b)) in out.iter().zip(cold).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "column {i}");
        }
    };
    compare(refill::packed_v33(e, roles), &|out| {
        refill::fill_v33_masked(e, roles, &observed, out)
    });
    compare(moves::packed(e, roles), &|out| {
        moves::fill_masked(e, roles, &real, out)
    });
    compare(edits::packed_v33(e), &|out| {
        edits::fill_v33_masked(e, &real, out)
    });
    compare(preview_v3::packed_v33(e), &|out| {
        preview_v3::fill_v33_masked(e, &real, &observed, out)
    });
}

#[test]
fn bell_and_reach_keep_legal_discards_in_window_space() {
    let mut e = shop("bl_final_bell");
    e.step(&Action::EndShop).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    e.game.hand.extend(e.game.deck.cards.drain(..4));
    for c in &mut e.game.hand {
        c.forced_selection = false;
    }
    e.game.hand[HAND_WINDOW].forced_selection = true;
    e.step(&Action::Reach(HAND_WINDOW + 1, 0)).unwrap();
    let perm = e.hand_perm();
    assert_eq!(perm.map(0), HAND_WINDOW + 1);
    assert_eq!(perm.map(HAND_WINDOW - 1), HAND_WINDOW);
    let rows = preview_v3::discards(&e);
    assert!(!rows.is_empty());
    assert!(rows
        .iter()
        .all(|r| SUBSETS[r[0] as usize].mask() & (1 << (HAND_WINDOW - 1)) != 0));
    check(&e);
}

#[test]
fn active_leaf_sales_and_edits_match_cold() {
    let mut e = shop("bl_final_leaf");
    e.step(&Action::EndShop).unwrap();
    e.step(&Action::SelectBlind).unwrap();
    e.set_consumables(&["c_strength".into()]).unwrap();
    assert!(e.masks().action_type[A_MOVE_JOKER]);
    assert!(!preview_v3::market(&e).is_empty());
    assert!(edits::packed_v33(&e).contains(&1.));
    check(&e);
}

#[test]
fn shop_and_pack_cash_match_cold() {
    let mut e = shop("bl_wall");
    let mut card = e.game.shop.as_ref().unwrap().jokers[0].clone();
    card.center_key = "c_hermit".into();
    e.game.shop.as_mut().unwrap().jokers[0] = card.clone();
    assert!(e.masks().shop_buy_and_use[0]);
    check(&e);
    e.game.state = State::PackOpen;
    e.game.hand = e.game.deck.cards.drain(..8).collect();
    e.game.pack = Some(PackState {
        key: "p_arcana_normal_1".into(),
        kind: "Arcana",
        choices_left: 1,
        cards: vec![PackItem { card, seal: None }],
        hand_dealt: true,
        interrupt: State::Shop,
    });
    assert!(e.masks().pack_pick[0]);
    check(&e);
}
