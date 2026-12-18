#![cfg(feature = "tier-c")]
use balatro_engine::card::Enhancement;
use balatro_engine::preview::SUBSETS;
use balatro_engine::scoring::BossState;
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::packed::{OBS_F, OBS_F_FIELDS, OBS_I};
use balatro_env::spec::{F_TRANSITION, MAX_JOKERS, N_SUB};

fn both(e: &EnvCore) -> Vec<f32> {
    let mut f = vec![f32::NAN; OBS_F];
    let mut ids = vec![0; OBS_I];
    let packed = e.obs_into(&mut f, &mut ids);
    let obs = e.obs();
    assert_eq!(packed, obs.transition);
    assert_eq!(OBS_F_FIELDS.last().unwrap().name, "g_build");
    let mut dense = vec![0.; 1300 * F_TRANSITION]; // test oracle only
    let (_, actions) = balatro_env::history::decode(&packed).unwrap();
    balatro_engine::compact::decode(actions, |i, row| {
        dense[i * F_TRANSITION..(i + 1) * F_TRANSITION].copy_from_slice(&row);
    })
    .unwrap();
    dense
}

#[test]
fn fish_hidden_discard_swap_preserves_transition_bytes() {
    for version in [4, 5] {
        let mut e = EnvCore::new(EnvConfig::default().with_obs_version(version));
        e.reset("DISCARD1");
        e.build_boss_round("bl_fish", 8).unwrap();
        e.game.blind.as_mut().unwrap().chips = 1e300;
        e.step(&Action::Play(vec![0])).unwrap();
        let fd = e.game.hand.iter().position(|c| c.face_down).unwrap();
        let up = e.game.hand.iter().position(|c| !c.face_down).unwrap();
        let mut twin = e.clone();
        let other = twin
            .game
            .deck
            .cards
            .iter_mut()
            .find(|c| c.suit != e.game.hand[fd].suit)
            .unwrap();
        std::mem::swap(&mut other.suit, &mut twin.game.hand[fd].suit);
        std::mem::swap(&mut other.id, &mut twin.game.hand[fd].id);
        for x in [&mut e, &mut twin] {
            x.step(&Action::Discard(vec![fd.min(up), fd.max(up)]))
                .unwrap();
            assert!(x.game.hand.iter().all(|c| !c.face_down));
            assert!(x.game.discards_left > 0 && x.game.hands_left > 0);
            assert!(balatro_env::history::completion_odds(x).is_none());
        }
        assert_eq!(e.obs().transition, twin.obs().transition);
        e.game.discards_left = 0;
        assert_eq!(balatro_env::history::completion_odds(&e).unwrap().0, 0);
        e.game.blind.as_mut().unwrap().chips = 0.;
        e.step(&Action::Play(vec![0])).unwrap();
        assert!(e.blind_discards.is_empty());
    }
}

#[test]
fn shuffled_modified_deck_has_identical_completion_bits() {
    for version in [4, 5] {
        let mut e = EnvCore::new(EnvConfig::default().with_obs_version(version));
        e.reset("ODDSTWIN");
        e.step(&Action::SelectBlind).unwrap();
        e.game.deck.cards[0].enhancement = Enhancement::Wild;
        e.game.deck.cards[1].enhancement = Enhancement::Stone;
        let bytes = e.obs().transition;
        let (facts, _) = balatro_env::history::decode(&bytes).unwrap();
        if version == 4 {
            assert!(facts.completion.is_none());
            e.game.deck.cards[0].debuff = true;
            assert_eq!(bytes, e.obs().transition);
            continue;
        }
        let (k, odds) = facts.completion.unwrap();
        assert_eq!(k, 2);
        assert!(odds.iter().any(|&p| p > 0. && p < 1.));
        for _ in 0..24 {
            e.game.deck.shuffle(&mut e.game.rng, "twin");
            let twin = e.obs().transition;
            assert_eq!(bytes, twin);
        }
    }
}

#[test]
fn packed_reference_public_twins_and_legal_rows() {
    for version in [4, 5] {
        for auto in [false, true] {
            let mut cfg = EnvConfig::default().with_obs_version(version);
            cfg.auto_card_order = auto;
            let mut e = EnvCore::new(cfg);
            e.reset("TIERCPU");
            e.step(&Action::SelectBlind).unwrap();
            e.game.debug_add_joker("j_square", None);
            e.game.debug_add_joker("j_trading", None);
            e.game.debug_add_joker("j_campfire", None);
            e.game.debug_add_consumable("c_fool");
            let t = both(&e);
            let four = SUBSETS.iter().position(|s| s.len == 4).unwrap();
            assert_eq!(t[four * F_TRANSITION + 12], 4.);
            assert_eq!(t[N_SUB * F_TRANSITION + 6], 3.);
            assert_eq!(
                t[(2 * N_SUB + MAX_JOKERS) * F_TRANSITION + 11 + 2 * 6 + 3],
                0.25
            );
            e.game.deck.cards.reverse();
            assert_eq!(both(&e), t);
            let bytes = e.obs().transition;
            let (facts, _) = balatro_env::history::decode(&bytes).unwrap();
            let (k, odds) = facts.completion.unwrap();
            assert_eq!(k, 2);
            assert!(odds.iter().any(|&p| p > 0. && p < 1.));
            assert!(balatro_env::history::decode(&bytes[..64]).is_err());
            let mut twin = e.clone();
            for k in 0..24 {
                twin.game.deck.cards.rotate_left(1);
                twin.game.rng = balatro_engine::rng::BalatroRng::new(&format!("DECK{k}"));
                assert_eq!(bytes, twin.obs().transition);
            }
            twin.game.jokers[0].debuff = true;
            assert_ne!(bytes, twin.obs().transition);
            let mut bell = e.clone();
            bell.game.blind.as_mut().unwrap().boss = Some(BossState::new("bl_final_bell"));
            while bell.game.hand.len() < 11 {
                bell.game.hand.push(bell.game.deck.cards.pop().unwrap());
            }
            bell.game.hand[10].forced_selection = true;
            let k = bell.hand_perm().unmap(10);
            assert!(k < 10);
            let forced = both(&bell);
            for (i, s) in SUBSETS.iter().enumerate().filter(|(_, s)| s.len == 1) {
                let selected = s.idx[0] as usize == k;
                let offset = i * F_TRANSITION;
                assert_eq!(
                    forced[offset + 1],
                    if selected { (1u32 << k) as f32 } else { 0. }
                );
                assert_eq!(
                    forced[N_SUB * F_TRANSITION + offset + 6],
                    if selected { 3. } else { 0. }
                );
            }
            e.game.discards_left = 0;
            let (k, odds) = balatro_env::history::completion_odds(&e).unwrap();
            assert_eq!(k, 0);
            assert!(odds.iter().all(|&p| p == 0. || p == 1.));
            assert!(both(&e)[N_SUB * F_TRANSITION..2 * N_SUB * F_TRANSITION]
                .iter()
                .all(|&x| x == 0.));
            e.game.hands_left = 0;
            assert!(both(&e)[..N_SUB * F_TRANSITION].iter().all(|&x| x == 0.));
            e.game.hands_left = 2;
            e.game.discards_left = 2;
            for mode in 0..3 {
                let mut x = e.clone();
                match mode {
                    0 => x.game.hand[0].face_down = true,
                    1 => x.game.hand[0].enhancement = Enhancement::Stone,
                    _ => {
                        x.game.debug_add_joker("j_dna", None);
                        x.game.blind.as_mut().unwrap().boss = Some(BossState::new("bl_final_acorn"))
                    }
                }
                let masked = both(&x);
                assert!(masked.iter().all(|&v| v == 0.));
                let bytes = x.obs().transition;
                let (facts, _) = balatro_env::history::decode(&bytes).unwrap();
                assert_eq!(facts.completion.is_some(), mode == 1);
                let original = x.clone();
                for k in 0..24usize {
                    x.game.deck.cards.rotate_left(1);
                    x.game.rng = balatro_engine::rng::BalatroRng::new(&format!("TWIN{k}"));
                    if mode == 2 {
                        x.game.jokers.clone_from(&original.game.jokers);
                        x.game.joker_meta.clone_from(&original.game.joker_meta);
                        let mut permutation = k;
                        for n in (2..=4).rev() {
                            let i = permutation % n;
                            x.game.jokers.swap(n - 1, i);
                            x.game.joker_meta.swap(n - 1, i);
                            permutation /= n;
                        }
                    } else {
                        x.game.hand[0].id = 2 + (k % 13) as i32;
                        x.game.hand[0].suit = x.game.deck.cards[0].suit;
                    }
                    assert_eq!(bytes, x.obs().transition);
                }
            }
            e.config.preview = false;
            assert!(both(&e).iter().all(|&x| x == 0.));
        }
    }
}
