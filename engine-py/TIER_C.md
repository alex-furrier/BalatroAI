# Tier C: experimental public action facts

Off by default. From `engine-py`, use `cargo test --locked --features tier-c --test tier_c` or `maturin build --locked --release --features tier-c --out /tmp/tier-c-wheels`. Build in a disposable checkout/environment, not with `maturin develop`. The feature changes the packed width; do not install this build over a training wheel. Default builds have no new key or offset change. A consumer must explicitly recognize the new `env_spec()["PACKED"]` field, allocate its new width and carry it through replay; existing checkpoints and replay files are not migrated.

The allocating, vector and packed observations append `transition[1300,71]` (f32). With preview disabled or observation version below 4 it is zero. Rows 0–636 are plays, 637–1273 discards, then 10 owned Joker sales and 16 consumable sales. Subsets use the same window order as `sub_play`. No buy, use, move or future action is implied. The separate offline shop matrix is not an observation.

| Columns | Meaning |
|---|---|
| 0–4 | Activation validity, scoring membership bitset in window slots, played passes, scoring-face passes, held passes. Membership precedes blind rejection. Pass counts include the initial iteration, not only retriggers. |
| 5–10 | Three `(valid, delta)` pairs: dollars, occupied consumable slots, playing cards across all zones. A copy or removal is not a draw prediction. |
| 11 + 6i | Pre-action Joker seat i: `(valid, Δchips, Δmult, Δx_mult, Δextra, reset)`. Subtract the live pre-action value, not its log encoding. A sold seat is invalid. Reset is an event, not a negative delta; a scoring face can reset Bus from zero. |

Unknown is **not zero change**. Ignore values unless their own validity bit is set. Float conversion with loss invalidates the component. No generated card identities, draw order, random stream or future offers are exported. Acorn, any face-down or Stone in hand, Hook plays and scoring draws are conservatively masked. Glass masks card-count changes; on clears held Blue masks slots, and Gold or rent masks cash. The ledger is intentionally limited to the non-challenge board families audited in `engine/src/preview/transitions.rs` (up to ten seats); unmodeled post-score hooks invalidate the ledger, not independent activation counts. Do not interpret this prototype as all-Joker coverage. The test-only real-RNG mode is not an observation source.

From `engine` run `cargo test --locked --features tier-c --test tier_c --test tier_c_shop` and repeat `cargo test --locked --release --test tier_c -- --ignored --nocapture` with and without `--features tier-c` before `--`. For the offline matrix use `cargo test --locked --release --features tier-c --test tier_c_shop -- --ignored --nocapture`. Each response is conditional on the specified public hand, levels and seating, not an expected score, a legal atomic swap or a recommendation.
