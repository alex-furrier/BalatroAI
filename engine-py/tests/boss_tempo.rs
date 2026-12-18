#![cfg(feature = "tier-c")]
use balatro_engine::{
    card::{Card, Suit},
    content,
    game::{BlindKind, get_blind_amount},
    hand_eval::HandType,
    rng::BalatroRng,
};
use balatro_env::{
    core::{Action, EnvConfig, EnvCore},
    history,
    tempo::Tempo,
};

fn gold() -> EnvCore {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.stake = 8;
    let mut e = EnvCore::new(cfg);
    e.reset("BOSSABI3");
    e
}
fn hand() -> EnvCore {
    let mut e = gold();
    e.step(&Action::SelectBlind).unwrap();
    e.game.hand = vec![Card::new(13, Suit::Diamonds)];
    e
}
fn tempo(e: &EnvCore) -> Tempo {
    let bytes = e.obs().transition;
    let t = history::decode(&bytes).unwrap().0.tempo;
    assert!(t.iter().all(|v| v.is_finite()));
    assert!(t[3] > 0.);
    t
}

#[test]
fn revealed_rules_rescore_the_same_king() {
    let mut e = hand();
    for b in content::BLINDS.iter().filter(|b| b.boss) {
        e.game.boss = b.key.into();
        e.game.ante = if b.boss_showdown { 8 } else { 6 };
        let t = tempo(&e);
        let score = match b.key {
            "bl_plant" | "bl_window" | "bl_final_leaf" => 5.,
            "bl_flint" => 13.,
            "bl_psychic" => 0.,
            _ => 15.,
        };
        let target = get_blind_amount(e.game.ante, e.game.scaling) * b.mult;
        assert_eq!(t[5], score as f32, "{}", b.key);
        assert_eq!(t[6], target as f32);
        assert_eq!(t[7], (score / target) as f32);
        assert_eq!(t[8], if b.key == "bl_needle" { 1. } else { 4. });
        assert_eq!(t[9], t[5] * t[8]);
    }
    e.game.boss = "bl_pillar".into();
    e.game.hand[0].played_this_ante = true;
    assert_eq!(tempo(&e)[5], 5.);
    e.game.boss = "bl_plant".into();
    e.game.debug_add_joker("j_joker", None);
    e.game.levels.level_up(HandType::HighCard, 1);
    assert_eq!(tempo(&e)[5], 90.); // (5+10) * (1+1+4)
}

#[test]
fn public_pool_and_hidden_twins() {
    let mut e = hand();
    e.game.boss = "bl_house".into();
    let t = tempo(&e);
    assert_eq!(t[10], 1.);
    assert_eq!(t[14], 1.);
    assert_eq!(t[17], 13. / 15.);
    assert_eq!(&t[18..21], &[0.25, 2., 3.]);
    let bytes = e.obs().transition;
    e.game.item_ctx.bosses_used.insert("bl_plant", 99);
    e.game.rng = BalatroRng::new("UNSEEN");
    e.game.deck.cards.reverse();
    assert_eq!(bytes, e.obs().transition);
    e.game.ante = 7;
    let t = tempo(&e);
    assert_eq!(t[1], 0.);
    assert_eq!(t[2], 31.);
    assert_eq!(t[10], 0.);
    e.game.ante = 8;
    assert_eq!(tempo(&e)[2], 0.);

    let mut used = gold();
    used.game.boss = "bl_plant".into();
    used.game.item_ctx.used_vouchers.insert("v_retcon".into());
    used.game.dollars = 100.;
    used.step(&Action::RerollBoss).unwrap();
    assert_ne!(used.game.boss, "bl_plant");
    used.step(&Action::SelectBlind).unwrap();
    used.game.hand = vec![Card::new(13, Suit::Diamonds)];
    let t = tempo(&used);
    assert_eq!(t[1] as u32 & (1 << 15), 0);
    assert_eq!(t[10], 0.);
}

#[test]
fn gold_wall_three_blinds_and_boss_ladder() {
    let mut e = hand();
    e.game.ante = 4;
    e.game.boss = "bl_wall".into();
    let base = |a| get_blind_amount(a, e.game.scaling);
    assert_eq!(base(8) * 2., 400000.);
    let targets = [base(4), base(4) * 1.5, base(4) * 4., base(5), base(5) * 1.5];
    let margin = |chips: f64| (60f64.ln_1p() - chips.ln_1p()) as f32;
    for kind in [BlindKind::Small, BlindKind::Big, BlindKind::Boss] {
        let blind = e.game.blind.as_mut().unwrap();
        blind.kind = kind;
        blind.chips = targets[kind as usize];
        let t = tempo(&e);
        assert_eq!(
            &t[21..24],
            &targets.map(margin)[kind as usize..kind as usize + 3]
        );
        assert_eq!(&t[24..27], &[0.; 3]);
        assert_eq!(t[27], margin(base(4) * 4.));
        for a in 5..=8 {
            assert_eq!(t[23 + a], margin(base(a as i32) * 2.));
        }
    }
}
