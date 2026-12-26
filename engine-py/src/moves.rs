//! Manual drags: matched current-best public subset re-score, not a post-move
//! remax. OrderEval uses the same natural card order and preview RNG on both
//! sides. Shop/Pack instead compare five matched public next-blind plays.
use crate::core::{EnvCore, Masks};
use crate::spec::{A_MOVE_JOKER, BEST_PUBLIC, MAX_JOKERS_R5 as N, N_SUB};
use balatro_engine::joker_order::{active_copy_target, copy_side_effect, is_copier, OrderEval};
use balatro_engine::preview::{Subset, SUBSETS};

pub const WIDTH: usize = N * N * 4;

pub fn packed(env: &EnvCore, roles: &[u16; N_SUB]) -> Vec<f32> {
    let mut out = vec![0.; WIDTH];
    fill(env, roles, &mut out);
    out
}

pub fn fill(env: &EnvCore, roles: &[u16; N_SUB], out: &mut [f32]) {
    fill_if(env, roles, || env.masks().action_type[A_MOVE_JOKER], out);
}

pub fn fill_masked(env: &EnvCore, roles: &[u16; N_SUB], real: &Masks, out: &mut [f32]) {
    fill_if(env, roles, || real.action_type[A_MOVE_JOKER], out);
}

fn fill_if(env: &EnvCore, roles: &[u16; N_SUB], can_move: impl FnOnce() -> bool, out: &mut [f32]) {
    out.fill(0.);
    let g = &env.game;
    let n = g.jokers.len();
    if n < 2
        || n > N
        || !env.config.is_v5()
        || env.n_concealed()
        || g.hand.iter().any(|c| c.face_down)
        || !can_move()
    {
        return;
    }
    let market = crate::preview_v3::market_move_deltas(env);
    let mut play = roles
        .iter()
        .position(|r| r & BEST_PUBLIC != 0)
        .filter(|_| g.state == balatro_engine::game::State::SelectingHand)
        .and_then(|i| {
            let perm = env.hand_perm();
            let sub = if perm.is_identity() {
                SUBSETS[i]
            } else {
                Subset::from_positions(&perm.real_sorted(&SUBSETS[i].to_vec()))?
            };
            let mut eval = OrderEval::new(g)?;
            let base = eval.run(&sub).score.ln_1p();
            Some((eval, sub, base))
        });
    // Game::move_joker repins the already sorted pinned prefix after a
    // drop. A movable source dropped anywhere in it lands just after it.
    let first_free = g.pinned_count();
    let mut order: Vec<_> = (0..n).collect();
    let before: Vec<_> = (0..n)
        .map(|i| active_copy_target(&g.jokers, &order, i))
        .collect();
    let side = |target: Option<usize>| {
        f32::from(target.is_some_and(|t| copy_side_effect(g.jokers[t].kind) != 0))
    };
    for from in 0..n {
        if g.jokers[from].pinned {
            continue;
        }
        for to in 0..n {
            if from == to {
                continue;
            }
            let landed = to.max(first_free);
            order.remove(from);
            order.insert(landed, from);
            let start = (from * N + to) * 4;
            let delta = if let Some((e, sub, base)) = &mut play {
                // Adjacent drags in opposite directions give the same board.
                if from == to + 1 && !g.jokers[to].pinned {
                    let prev = (to * N + from) * 4;
                    (out[prev] == 1.).then_some(out[prev + 1])
                } else {
                    e.set_order(&order);
                    let d = (e.run(sub).score.ln_1p() - *base) * std::f64::consts::LOG2_E;
                    d.is_finite().then_some(d as f32)
                }
            } else {
                market.as_ref().and_then(|rows| rows[from * n + to])
            };
            if let Some(d) = delta {
                out[start] = 1.;
                out[start + 1] = d;
            }
            // Compare the same copier across both orders, including when its
            // partner is dragged away. Targets always name original seats.
            let mut priority = 0;
            for (pos, &j) in order.iter().enumerate() {
                if !is_copier(g.jokers[j].kind) {
                    continue;
                }
                let t = active_copy_target(&g.jokers, &order, pos);
                let old = before[j];
                let rank = if j == from {
                    4
                } else if old != t && (old == Some(from) || t == Some(from)) {
                    3
                } else if old != t {
                    2
                } else {
                    1
                };
                if rank > priority {
                    priority = rank;
                    out[start + 2] = (25 * old.map_or(0, |i| i + 1) + t.map_or(0, |i| i + 1)) as f32;
                    out[start + 3] = side(t) - side(old);
                }
            }
            order.remove(landed);
            order.insert(from, from);
        }
    }
}
