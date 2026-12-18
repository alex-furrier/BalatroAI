#![cfg(feature = "tier-c")]
use balatro_engine::{content, game::Tag};
use balatro_env::{
    catalog::{blind_id, catalog, rarity, tag_index},
    core::{Action, EnvConfig, EnvCore},
    history::{Facts, decode},
    spec::{G_PLANETS_USED, G_TAGS},
};

fn fresh(version: u8) -> EnvCore {
    let mut e = EnvCore::new(EnvConfig::default().with_obs_version(version));
    e.reset("PUBFACTS");
    e
}
fn facts(e: &EnvCore) -> Facts {
    decode(&e.obs().transition).unwrap().0
}
fn tag(key: &str) -> Tag {
    Tag {
        key: key.into(),
        triggered: false,
        orbital_hand: None,
    }
}

#[test]
fn only_witnessed_picks_survive_rerolls() {
    let mut e = fresh(5);
    e.game.item_ctx.used_vouchers.insert("v_retcon".into());
    e.game.dollars = 100.;
    for i in 1..=3 {
        let old = blind_id(&e.game.boss) as u8;
        e.step(&Action::RerollBoss).unwrap();
        let mut twin = fresh(5);
        twin.game.boss = e.game.boss.clone();
        assert_eq!(e.obs().global_ids[0], twin.obs().global_ids[0]);
        assert_ne!(facts(&e).bosses_used, facts(&twin).bosses_used);
        assert_eq!(facts(&e).bosses_used[&old], 1);
        assert_eq!(facts(&e).bosses_used.values().sum::<u32>(), i + 1);
    }
    e.reset("PUBFACTS");
    assert_eq!(facts(&e).bosses_used.values().sum::<u32>(), 1);
    e.game.tags = vec![tag("tag_boss"), tag("tag_boss")];
    e.game.tag_small = "tag_boss".into();
    e.step(&Action::SkipBlind).unwrap();
    assert_eq!(facts(&e).bosses_used.values().sum::<u32>(), 2);
    let before = e.obs().transition;
    e.game.item_ctx.bosses_used.clear();
    assert_eq!(before, e.obs().transition);
    for version in [4, 5] {
        let mut x = fresh(version);
        x.step(&Action::SelectBlind).unwrap();
        x.game.end_round();
        x.game.cash_out();
        x.game.blind_states = [balatro_engine::game::BlindState::Upcoming; 3];
        assert!(x.next_ante_hidden());
        let mut y = x.clone();
        y.game.boss = "bl_final_vessel".into();
        assert_eq!(facts(&x) == facts(&y), version == 4);
    }
}

#[test]
fn first_showdown_and_witnessed_vessel_reroll() {
    let mut e = fresh(5);
    let finishers: Vec<_> = content::BLINDS
        .iter()
        .filter(|b| b.boss_showdown)
        .map(|b| blind_id(b.key) as u8)
        .collect();
    let before = facts(&e);
    assert!(before.history_known);
    assert_eq!(finishers.len(), 5);
    assert!(
        finishers
            .iter()
            .all(|id| !before.bosses_used.contains_key(id))
    );
    e.game.ante = 8;
    e.game.item_ctx.ante = 8;
    e.game.boss = "bl_final_vessel".into();
    *e.game
        .item_ctx
        .bosses_used
        .get_mut("bl_final_vessel")
        .unwrap() = 1;
    let seen = facts(&e);
    let eligible: Vec<_> = finishers
        .into_iter()
        .filter(|id| !seen.bosses_used.contains_key(id))
        .collect();
    assert_eq!(eligible.len(), 4);
    assert!(eligible.contains(&(blind_id("bl_final_leaf") as u8)));
    e.game.item_ctx.used_vouchers.insert("v_retcon".into());
    e.game.dollars = 10.;
    e.step(&Action::RerollBoss).unwrap();
    assert!(eligible.contains(&(blind_id(&e.game.boss) as u8)));
    assert_eq!(
        facts(&e).bosses_used[&(blind_id("bl_final_vessel") as u8)],
        1
    );
    e.last_rung = 0;
    assert!(!facts(&e).history_known);
}

#[test]
fn extinction_is_an_event_not_absence_or_a_private_pool_flag() {
    for version in [4, 5] {
        let mut e = fresh(version);
        e.step(&Action::SelectBlind).unwrap();
        e.game.debug_add_joker("j_gros_michel", None);
        let mut sale = e.clone();
        sale.step(&Action::SellJoker(0)).unwrap();
        sale.game
            .item_ctx
            .pool_flags
            .insert("gros_michel_extinct".into());
        e.game.prob_normal = 1000.;
        e.game.end_round();
        assert!(sale.game.jokers.is_empty() && e.game.jokers.is_empty());
        assert!(!facts(&sale).gros_michel_extinct);
        assert!(facts(&e).gros_michel_extinct);
        e.game.cash_out();
        e.game.debug_add_joker("j_cavendish", None);
        e.step(&Action::SellJoker(0)).unwrap();
        assert!(facts(&e).gros_michel_extinct);
        e.reset("PUBFACTS");
        assert!(!facts(&e).gros_michel_extinct);
    }
}

#[test]
fn equal_count_different_planets_and_fool_keys() {
    for version in [4, 5] {
        let mut results = Vec::new();
        for key in ["c_mercury", "c_venus"] {
            let mut e = fresh(version);
            e.step(&Action::SelectBlind).unwrap();
            let bit = 1 << content::PLANETS.iter().position(|p| p.key == key).unwrap();
            for target in [key, key, "c_hermit"] {
                e.game.debug_add_consumable(target);
                e.step(&Action::UseConsumable(0, vec![])).unwrap();
                let f = facts(&e);
                assert_eq!(f.planets, bit);
                assert_eq!(f.last_fool as i64, catalog().id(target));
                if target == key {
                    results.push((e.obs().global[G_PLANETS_USED], f));
                }
            }
            e.game.debug_add_consumable("c_fool");
            e.step(&Action::UseConsumable(0, vec![])).unwrap();
            assert_eq!((facts(&e).last_fool, facts(&e).planets), (0, bit));
            e.reset("PUBFACTS");
            assert_eq!((facts(&e).last_fool, facts(&e).planets), (0, 0));
        }
        assert_eq!(results[0].0, results[2].0);
        assert_ne!(results[0].1.planets, results[2].1.planets);
        assert_ne!(results[0].1.last_fool, results[2].1.last_fool);
    }
}

#[test]
fn equal_histogram_different_forced_slot_and_duplicate_consumption() {
    for version in [4, 5] {
        let mut hist = Vec::new();
        for (first, second, r) in [
            ("tag_rare", "tag_uncommon", 3),
            ("tag_uncommon", "tag_rare", 2),
        ] {
            let mut e = fresh(version);
            e.step(&Action::SelectBlind).unwrap();
            e.game.tags = vec![tag(first), tag(second), tag(first)];
            let a = tag_index(first).unwrap() as u8;
            let b = tag_index(second).unwrap() as u8;
            assert_eq!(facts(&e).pending_tags, [a, b, a]);
            e.game.tags.pop();
            hist.push(e.obs().global[G_TAGS..G_TAGS + 24].to_vec());
            assert_eq!(facts(&e).pending_tags, [a, b]);
            e.game.tags.push(tag(first));
            e.game.end_round();
            e.game.cash_out();
            assert_eq!(
                rarity(&e.game.shop.as_ref().unwrap().jokers[0].center_key),
                r
            );
            assert_eq!(facts(&e).pending_tags, [a]);
            e.reset("PUBFACTS");
            assert!(facts(&e).pending_tags.is_empty());
        }
        assert_eq!(hist[0], hist[1]);
    }
}
