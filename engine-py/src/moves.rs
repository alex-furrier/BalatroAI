//! Manual drags: matched current-best public subset re-score, not a post-move
//! remax. OrderEval uses the same natural card order and preview RNG on both
//! sides. Without a visible play (e.g. SHOP) only target facts are available.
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
    let mut play = roles
        .iter()
        .position(|r| r & BEST_PUBLIC != 0)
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
            out[start] = 1.;
            if let Some((e, sub, base)) = &mut play {
                // Adjacent drags in opposite directions give the same board.
                out[start + 1] = if from == to + 1 && !g.jokers[to].pinned {
                    out[(to * N + from) * 4 + 1]
                } else {
                    e.set_order(&order);
                    let delta = (e.run(sub).score.ln_1p() - *base) * std::f64::consts::LOG2_E;
                    if delta.is_finite() {
                        delta as f32
                    } else {
                        0.
                    }
                };
            }
            // A partner drag can also change a copy. Prefer the moved copier,
            // then a copier now executing the moved partner, then the first.
            let mut target = None;
            for (pos, &j) in order.iter().enumerate() {
                if !is_copier(g.jokers[j].kind) {
                    continue;
                }
                let t = active_copy_target(&g.jokers, &order, pos);
                if j == from {
                    target = t;
                    break;
                }
                if t == Some(from) || target.is_none() {
                    target = t;
                }
            }
            if let Some(t) = target {
                out[start + 2] = (t + 1) as f32;
                out[start + 3] = f32::from(copy_side_effect(g.jokers[t].kind) != 0);
            }
            order.remove(landed);
            order.insert(from, from);
        }
    }
}
