//! Qualification fixtures for frozen upstream v5. Synthetic seeds and accelerated
//! public scores exercise engine transitions. These are not natural game outcomes.
use balatro_engine::game::State;
use balatro_env::core::{Action, EnvConfig, EnvCore, Masks};
use balatro_env::packed::{MASK_B, MASK_I, OBS_F, OBS_F_FIELDS, OBS_I};
use balatro_env::spec::SHOP_VOUCHER_ROW;
use balatro_env::whatif::world;
use std::{fs, path::Path};

fn view(e: &EnvCore) -> (Vec<f32>, Vec<i64>, Masks) {
    let mut f = vec![0.; OBS_F];
    let mut i = vec![0; OBS_I];
    e.obs_into(&mut f, &mut i);
    (f, i, e.masks())
}

fn advance(e: &mut EnvCore) {
    let action = match e.game.state {
        State::BlindSelect => Action::SelectBlind,
        State::SelectingHand => {
            e.game.chips = e.game.blind.as_ref().unwrap().chips - 1.;
            e.legal_actions()
                .into_iter()
                .find(|a| matches!(a, Action::Play(_)))
                .unwrap()
        }
        State::RoundEval => Action::CashOut,
        State::Shop => Action::EndShop,
        _ => panic!("unexpected fixture state"),
    };
    e.step(&action)
        .expect("public fixture action must be legal");
}

fn shop() -> EnvCore {
    for seed in 1..64 {
        let mut config = EnvConfig::default().with_obs_version(5);
        config.stake = 8;
        config.auto_order = true;
        config.force_boss = Some("bl_wall".into());
        let mut e = EnvCore::new(config);
        e.reset(&format!("SFX{seed:05}"));
        for _ in 0..80 {
            if e.game.state == State::Shop
                && e.next_ante_hidden()
                && e.game.ante == 3
                && e.game.tag_small != "tag_orbital"
                && e.game.tag_big != "tag_orbital"
            {
                return e;
            }
            if e.done {
                break;
            }
            advance(&mut e);
        }
    }
    panic!("no assisted fixture anchor");
}

#[test]
#[ignore = "stock v5 diagnostic; run explicitly to reproduce the privacy witnesses"]
fn hidden_orbital_reaches_a_later_public_shop() {
    for cached in [false, true] {
        orbital_witness(cached);
    }
}

fn orbital_witness(cached: bool) {
    let mut anchor = shop();
    // Identical visible voucher and cash on both sides. Its native purchase
    // reopens an earlier ante, allowing the normal boss cash-out to revisit 3.
    anchor.game.dollars = 30.;
    anchor.game.voucher = "v_hieroglyph".into();
    anchor
        .game
        .shop
        .as_mut()
        .unwrap()
        .voucher
        .as_mut()
        .unwrap()
        .center_key = "v_hieroglyph".into();
    let mut other = anchor.clone();
    let face = anchor.game.orbital_choices_shown()[0];
    let changed = (1..64).any(|key| {
        other.game.rng.reseed_for_determinization(key);
        other.game.orbital_choices_shown()[0] != face
    });
    assert!(changed && view(&anchor) == view(&other));
    let mut visible = anchor.clone();
    visible.game.tag_small = "tag_orbital".into();
    for key in 1..5 {
        assert!(view(&visible) == view(&world(&visible, key)));
        assert_eq!(
            visible.game.orbital_choices_shown()[0],
            world(&visible, key).game.orbital_choices_shown()[0]
        );
    }
    if cached {
        anchor = world(&anchor, 999);
        other = world(&other, 999);
        for e in [&mut anchor, &mut other] {
            e.step(&Action::EndShop).unwrap();
            while e.game.state != State::Shop {
                advance(e);
            }
        }
        assert!(view(&anchor) == view(&other));
    }
    for key in 1..256 {
        let mut a = world(&anchor, key);
        let mut b = world(&other, key);
        assert!(view(&a) == view(&b));
        for e in [&mut a, &mut b] {
            e.step(&Action::Buy(SHOP_VOUCHER_ROW)).unwrap();
            assert_eq!(e.game.ante, 2);
            for _ in 0..48 {
                if e.game.ante == 3 && e.game.state == State::Shop {
                    break;
                }
                advance(e);
            }
            assert!(e.game.ante == 3 && e.game.state == State::Shop);
        }
        assert_eq!(a.game.tag_small, b.game.tag_small);
        if a.game.tag_small == "tag_orbital" {
            let (af, ai, am) = view(&a);
            let (bf, bi, bm) = view(&b);
            let n = af.iter().zip(&bf).filter(|(a, b)| a != b).count();
            assert!(n > 0 && ai == bi && am == bm);
            assert_ne!(
                a.game.orbital_choices_shown()[0],
                b.game.orbital_choices_shown()[0]
            );
            let ah = a.game.orbital_choices_shown()[0];
            let bh = b.game.orbital_choices_shown()[0];
            for e in [&mut a, &mut b] {
                e.step(&Action::EndShop).unwrap();
            }
            let base = [a.game.levels.get(ah).level, b.game.levels.get(bh).level];
            for e in [&mut a, &mut b] {
                e.step(&Action::SkipBlind).unwrap();
            }
            assert_eq!(a.game.levels.get(ah).level, base[0] + 3);
            assert_eq!(b.game.levels.get(bh).level, base[1] + 3);
            println!("ORBITAL cached={cached} common_world={key} unequal_public_floats={n} left={ah:?} right={bh:?} legal_rewind=true native_skip_levels=3");
            return;
        }
    }
    panic!("no native revisit with an Orbital Small tag");
}

#[test]
#[ignore = "stock v5 diagnostic; run explicitly to reproduce the privacy witnesses"]
fn marble_born_stone_front_enters_shop_features() {
    let mut a = shop();
    a.game.debug_add_joker("j_marble", None);
    a.step(&Action::EndShop).unwrap();
    a.step(&Action::SelectBlind).unwrap();
    while a.game.state != State::Shop {
        advance(&mut a);
    }
    let mut b = a.clone();
    let stone = b
        .game
        .deck
        .cards
        .iter_mut()
        .find(|c| c.is_stone())
        .expect("native Marble addition");
    // Change only the private front beneath the never-exposed Stone.
    stone.id = if stone.id == 14 { 2 } else { 14 };
    // Keep suit, creation index and every other card unchanged.
    for key in [0u64, 1, 2, 3] {
        let (af, ai, am) = view(&world(&a, key));
        let (bf, bi, bm) = view(&world(&b, key));
        assert!(ai == bi && am == bm);
        let mut counts = Vec::new();
        for field in &OBS_F_FIELDS {
            let end = field.offset + field.len;
            let n = af[field.offset..end]
                .iter()
                .zip(&bf[field.offset..end])
                .filter(|(x, y)| x != y)
                .count();
            if n > 0 {
                counts.push((field.name, n));
            }
        }
        assert!(counts.iter().any(|(name, _)| *name == "deck_remaining"));
        assert!(counts.iter().any(|(name, _)| *name == "deck_mods"));
        if key == 0 {
            export_obs("marble-a", &af, &ai, &am);
            export_obs("marble-b", &bf, &bi, &bm);
        }
        println!(
            "STONE common_world={key} identical_masks_and_ids=true differing_fields={counts:?}"
        );
    }
}

fn export_obs(name: &str, floats: &[f32], ids: &[i64], masks: &Masks) {
    if let Ok(dir) = std::env::var("SHOP_FIXTURE_OUTPUT") {
        let root = Path::new(&dir);
        let mut bits = vec![0; MASK_B];
        let mut index = vec![0; MASK_I];
        masks.write_into(&mut bits, &mut index);
        fs::write(root.join(format!("{name}.u8")), bits).unwrap();
        fs::write(
            root.join(format!("{name}.i32")),
            index
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        fs::write(
            root.join(format!("{name}.f32")),
            floats
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        fs::write(
            root.join(format!("{name}.i64")),
            ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
    }
}

#[test]
#[ignore = "stock v5 diagnostic; run explicitly to reproduce the privacy witnesses"]
fn offered_stone_front_enters_shop_features() {
    let mut a = shop();
    let card = &mut a.game.shop.as_mut().unwrap().jokers[0];
    card.center_key = "m_stone".into();
    card.front_key = Some("H_7".into());
    let mut b = a.clone();
    b.game.shop.as_mut().unwrap().jokers[0].front_key = Some("H_9".into());
    let (af, ai, am) = view(&world(&a, 9));
    let (bf, bi, bm) = view(&world(&b, 9));
    assert!(ai == bi && am == bm);
    let f = OBS_F_FIELDS.iter().find(|f| f.name == "tok_r5").unwrap();
    let n = af[f.offset..f.offset + f.len]
        .iter()
        .zip(&bf[f.offset..f.offset + f.len])
        .filter(|(x, y)| x != y)
        .count();
    assert_eq!(n, 2);
    export_obs("offer-a", &af, &ai, &am);
    export_obs("offer-b", &bf, &bi, &bm);
    println!("STONE_OFFER same_suit=true differing_tok_r5_floats={n}");
}
