#![cfg(feature = "shop-preview")]
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::packed::{OBS_F, OBS_I};
use balatro_env::{moves, spec::*};

fn acorn(keys: &[&str], auto: bool) -> EnvCore {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.auto_order = auto;
    cfg.auto_card_order = auto;
    cfg.copier_phase_swap = auto;
    let mut e = EnvCore::new(cfg);
    e.reset("ACORN034");
    e.set_jokers(&keys.iter().map(|s| s.to_string()).collect::<Vec<_>>())
        .unwrap();
    e.build_boss_round("bl_final_acorn", 8).unwrap();
    e.game.blind.as_mut().unwrap().chips = 1e12;
    e
}

fn check_masks(e: &EnvCore, enabled: bool) {
    let n = e.game.jokers.len();
    let m = e.masks();
    assert_eq!(m.action_type[A_MOVE_JOKER], enabled);
    assert!(!m.action_type[A_SELL_JOKER]);
    assert!(m.joker_sell.iter().chain(&m.joker_sell_x).all(|&v| !v));
    for (i, &v) in m.joker_move.iter().chain(&m.joker_move_x).enumerate() {
        assert_eq!(v, enabled && i < n);
    }
    let actions = e.legal_actions();
    assert!(!actions.iter().any(|a| matches!(a, Action::SellJoker(_))));
    let moves = actions
        .iter()
        .filter(|a| matches!(a, Action::MoveJoker(..)))
        .count();
    assert_eq!(moves, if enabled { n * (n - 1) } else { 0 });
    assert!(e.validate(&Action::SellJoker(0)).is_err());
    assert!(e.validate(&Action::MoveJoker(0, 0)).is_err());
    assert!(e.validate(&Action::MoveJoker(0, n)).is_err());
    assert_eq!(e.validate(&Action::MoveJoker(0, 1)).is_ok(), enabled);
}

#[test]
fn occupancy_and_drag_are_public_but_preview_and_sales_are_not() {
    for n in [0, 1, 2, MAX_JOKERS + 1, MAX_JOKERS_R5, MAX_JOKERS_R5 + 1] {
        let mut e = acorn(&vec!["j_joker"; n], true);
        let enabled = (2..=MAX_JOKERS_R5).contains(&n);
        for j in &mut e.game.jokers {
            j.eternal = true;
        }
        check_masks(&e, enabled);
        let o = e.obs();
        assert!(o
            .jokers_id
            .iter()
            .chain(&o.x5_id[X5I_JOKERS..X5I_CONS])
            .all(|&v| v == 0));
        assert!(o
            .jokers_x
            .iter()
            .chain(&o.x5[X5_JOKERS_X..X5_CONS])
            .all(|&v| v == 0.));
        for (i, row) in o
            .jokers
            .chunks_exact(F_JOKER)
            .chain(o.x5[X5_JOKERS..X5_JOKERS_X].chunks_exact(F_JOKER))
            .enumerate()
        {
            let mut expected = [0.; F_JOKER];
            expected[J_PRESENT] = f32::from(i < n);
            assert_eq!(row, expected);
        }
        let mut out = vec![f32::NAN; moves::WIDTH];
        moves::fill_masked(&e, &o.roles, &e.masks(), &mut out);
        assert!(out.iter().all(|&x| x.to_bits() == 0));
        assert_eq!(moves::packed(&e, &o.roles), out);
        if enabled {
            let id = e.game.jokers[n - 1].sort_id;
            e.step(&Action::MoveJoker(n - 1, 0)).unwrap();
            assert_eq!(e.game.jokers[0].sort_id, id);
            e.game.jokers[n - 1].pinned = true;
            check_masks(&e, false);
        }
    }
}

#[test]
fn drag_cap_is_independent_of_auto_order_and_private_copiers() {
    for auto in [true, false] {
        for key in ["j_blueprint", "j_half"] {
            let base = acorn(&["j_joker", key, "j_bull"], auto);
            assert_eq!(base.config.move_budget, 3);
            for (budget, cap) in [(-1, 2), (0, 0), (1, 1), (2, 2), (3, 2)] {
                let mut e = base.clone();
                e.config.move_budget = budget;
                for _ in 0..cap {
                    check_masks(&e, true);
                    e.step(&Action::MoveJoker(2, 0)).unwrap();
                }
                check_masks(&e, false);
                assert!(e.step(&Action::MoveJoker(1, 0)).is_err());
                e.step(&Action::Discard(vec![0])).unwrap();
                check_masks(&e, cap != 0);
            }
        }
    }
}

fn twins(a: &EnvCore, b: &EnvCore) {
    let mut x = vec![0.; OBS_F];
    let mut y = x.clone();
    let mut i = vec![0; OBS_I];
    let mut j = i.clone();
    assert_eq!(a.obs_into(&mut x, &mut i), b.obs_into(&mut y, &mut j));
    assert_eq!(i, j);
    assert!(x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()));
    assert_eq!(a.masks(), b.masks());
    assert_eq!(a.legal_actions(), b.legal_actions());
}

#[test]
fn explicit_order_twins_and_cached_mask_replay_keep_physical_order() {
    let mut base = acorn(
        &["j_jolly", "j_zany", "j_blueprint", "j_mad", "j_crazy"],
        true,
    );
    base.game.jokers[0].eternal = true;
    check_masks(&base, true);
    let prefix = [
        Action::MoveJoker(2, 0),
        Action::Discard(vec![0]),
        Action::MoveJoker(1, 4),
        // A single High Card leaves these conditional Jokers silent in every order.
        Action::Play(vec![0]),
        Action::MoveJoker(2, 0),
    ];
    let mut reference = base.clone();
    for a in &prefix {
        reference.step(a).unwrap();
    }
    for world in 0..64 {
        let mut e = base.clone();
        // Distinct permutations, not just different unseen deck seeds.
        let mut code = world;
        for k in (2..=5).rev() {
            e.game.jokers.swap(k - 1, code % k);
            e.game.joker_meta.swap(k - 1, code % k);
            code /= k;
        }
        twins(&base, &e);
        let mut replay = e.clone();
        let mut masks = replay.masks();
        let mut ids: Vec<_> = e.game.jokers.iter().map(|j| j.sort_id).collect();
        for a in &prefix {
            if let Action::MoveJoker(from, to) = a {
                let moved = ids.remove(*from);
                ids.insert(*to, moved);
            }
            e.step(a).unwrap();
            masks = replay.step_masked(a, Some(&masks)).unwrap().1;
            assert_eq!(masks, e.masks());
            assert!(e
                .game
                .jokers
                .iter()
                .map(|j| j.sort_id)
                .eq(ids.iter().copied()));
            assert!(replay
                .game
                .jokers
                .iter()
                .map(|j| j.sort_id)
                .eq(ids.iter().copied()));
            assert_eq!(e.order_searches, 0);
        }
        twins(&reference, &replay);
    }
}
