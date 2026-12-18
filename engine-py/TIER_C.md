# Tier C: experimental public action facts

Off by default. From `engine-py`, use `cargo test --locked --features tier-c --test tier_c` or `maturin build --locked --release --features tier-c --out /tmp/tier-c-wheels`. Build in a disposable checkout/environment, not with `maturin develop`. The feature leaves the packed width unchanged. Require `env_spec()["TIER_C_ABI"] == 3`; do not install this build over a training wheel. Default builds have no new keys. The old dense prototype is not wire-compatible.

Scalar observations carry `transition` (u8). Vector observations carry concatenated `transition` and `transition_offsets` (u32, N+1 entries). For the packed API call `transition_arrays()` **after** `reset_arrays` or `step_arrays` for an owned snapshot of both fields. Store only the bytes and offsets. Empty lanes mean no observation (terminal or pre-v4); disabling preview retains history but no action rows. Rust `EnvCore::obs_into` returns the lane bytes; `OutBufs.transition` holds current lanes. Decode only the decision needed with `balatro_env::history::decode`, then `balatro_engine::compact::decode` on the remainder. The callback receives `(index, [f32;71])`; absent rows are +0, not a legality mask. Continue to use the original action masks.

Set `facts_only: true` only for consumers that ignore action rows. This keeps score previews and the full public prefix, followed by an empty action dictionary. The default still emits all transitions. `bind_buffers(buffers, obs_tail=k)` accepts a caller-owned contiguous `obs_f` of shape `(N, OBS_F + k)` and leaves the final `k` floats of each row untouched.

## Completion prefix (ABI 3 retains the ABI 2 prefix)

Every nonempty lane starts with one byte: `0x80` means unavailable (no floats), `0x81 + k` means 16 little-endian f32 probabilities follow. In Rust use `history::decode(lane)?.0.completion`. In Python, given one nonempty lane sliced using the offsets:

```python
tag = int(lane[0])
assert tag in range(0x80, 0x84)
if tag != 0x80:
    k = tag - 0x81
    p = np.frombuffer(lane, dtype="<f4", offset=1, count=16)
    odds = dict(zip(env_spec()["COMPLETION_FIELDS"], p, strict=True))
```

Order is `HAND_TYPES` (Flush Five, Flush House, Five of a Kind, Straight Flush, Four of a Kind, Full House, Flush, Straight, Three of a Kind, Two Pair, Pair, High Card), then Spades, Hearts, Clubs, Diamonds. Events overlap. Each asks whether **any subset of one to five cards** from the visible hand plus a uniform unordered draw of `k` physical cards contains the pattern. With both hands and discards remaining, `k = min(2, draw pile size)`; otherwise `k = 0`. This is a fixed two-card opportunity, not a discard recommendation, replacement simulation, eventual win rate or forecast of boss effects. It ignores hand slot limits, forced selections, scoring, future debuff changes and draw triggers. No existing cards are removed. A made hand remains certain.

Stone has no rank or suit but can play High Card. Wild keeps its rank and matches every suit unless debuffed (then its printed suit applies). Active Smeared merges black suits and red suits. Shortcut permits one missing rank between successive straight ranks. Four Fingers lowers flush and straight to four, and their witnesses need only fit together in one five-card play. Odds use current public status only. The prefix is unavailable outside hand selection, on Acorn, for face-down or clipped hands or clipped Joker lists, and when drawing with a clipped modified deck list or unseen Wild in R4 (no public deck debuff column). R4 and R5 also mask `k > 0` while any face-down discard remains unknown. Visible `k = 0` stays available. Unavailable is not zero. Do not mix ABI versions.

## Boss and tempo block (ABI 3)

After the completion prefix comes `0x93` and 32 little-endian f32 values (129 bytes total). Rust: `history::decode(lane)?.0.tempo`. Python:

```python
start = 1 if tag == 0x80 else 65
assert lane[start] == 0x93
values = np.frombuffer(lane, dtype="<f4", offset=start + 1, count=32)
tempo = dict(zip(env_spec()["BOSS_TEMPO_FIELDS"], values, strict=True))
```

- 0–2: public history available, unseen regular bits, unseen terminal bits. Bit 0 is the first key in `BOSS_POOL_KEYS[:23]` or `[23:]`, respectively. These integers fit exactly in f32. Take the union of eligible, unbanned bosses over strictly later Antes through 8, excluding witnessed picks (including the revealed boss). This is not a roll probability or a claim about unwitnessed rerolls. Unknown history masks pool fields.
- 3–9: one plus the highest-scoring legal current preview row (first tie), conditional flag, projected hand score, revealed target, score/target, nominal hands, projected round score. Zero row masks all play-dependent values. Requires visible unclipped hand and Jokers, preview on, no Stone, Acorn concealment or unknown discards, valid targets and finite score. Replay that subset in current hand order, even when auto-order ranked candidates. This is not a new search for the best play under the boss.
- For an upcoming boss, freeze the visible deal, build and Joker order. Apply its card debuffs and score hooks, round resets, Water and Needle; for a live boss retain current state and actual target. Use the engine's luck-free preview, not the future random stream. Conditional marks scoring randomness, Hook held discards or upcoming deal/selection/order effects (including Heart, Bell and Acorn). No new deal, setting-blind Joker triggers, random selection or shuffle is simulated. This is an exact fixed-input scoring comparison, not the realized future hand or expected value.
- 10–15: fractions of visible hand newly debuffed by unseen Plant, Head, Goad, Club, Window and Pillar, using current played-this-Ante marks, not predicted future marks. 16–17: unseen Flint validity and same-play score divided by neutral score (positive denominator). 18–20: unseen Needle hand fraction and Wall/Vessel target multiples relative to standard. Used/ineligible classes are zero.
- 21–31: `ln(1 + round_score) - ln(1 + target)` for current and next two blinds, then bosses 1–8 (past Antes zero). Round score repeats the projected score for nominal reset hands (one for active Needle). Current Ante uses revealed requirements; later Antes use stake and deck scaling with standard 1/1.5/2 multipliers. These margins measure capacity, not win probability. Values saturate at finite f32 limits.

## History and action stream

After the tempo block, wire order (little endian): u8 boss-entry count, sorted (u8 1-based blind ID, u32 revealed picks) pairs, u8 flags (bit 0 witnessed Gros Michel extinction, bit 1 history known; ignore history without this bit), u16 last eligible Fool catalog ID (0 none), u16 distinct Planet mask in PLANETS order, u16 queue length and ordered u8 TAGS indices. Only settled `EnvCore` actions update the boss ledger; do not substitute private selection counts or resume from an unrelated game snapshot. R4 omits the unseen post-boss shop pick. No stock or random-stream identity is in this payload.

The action stream starts with a u16 dictionary size. Each tuple has two 9-byte bitmaps (LSB first, column order): literal ones including validity/reset, then raw exceptions followed by their f32 values in column order. Membership is separate. Runs are (u16 first index, u16 length with high bit for a single repeated word), then one word per row or one for the repeated run. Low ten bits are membership; the upper six are tuple ID (63 escapes to a following u16). `history::encode` and `Encoder::finish` return an error on insufficient capacity; observation production fails rather than truncating above 64 KiB/lane. This is an exceptional bound, not a rollout stride or a per-decision 1 KiB limit.

The logical row layout is unchanged. Rows 0–636 are plays, 637–1273 discards, then 10 owned Joker sales and 16 consumable sales. Subsets use the same window order as `sub_play`. No buy, use, move or future action is implied. The separate offline shop matrix is not an observation.

| Columns | Meaning |
|---|---|
| 0–4 | Activation validity, scoring membership bitset in window slots, played passes, scoring-face passes, held passes. Membership precedes blind rejection. Pass counts include the initial iteration, not only retriggers. |
| 5–10 | Three `(valid, delta)` pairs: dollars, occupied consumable slots, playing cards across all zones. A copy or removal is not a draw prediction. |
| 11 + 6i | Pre-action Joker seat i: `(valid, Δchips, Δmult, Δx_mult, Δextra, reset)`. Subtract the live pre-action value, not its log encoding. A sold seat is invalid. Reset is an event, not a negative delta; a scoring face can reset Bus from zero. |

Unknown is **not zero change**. Ignore values unless their own validity bit is set. Float conversion with loss invalidates the component. No generated card identities, draw order, random stream or future offers are exported. Acorn, any face-down or Stone in hand, Hook plays and scoring draws are conservatively masked. Glass masks card-count changes; on clears held Blue masks slots, and Gold or rent masks cash. The ledger is intentionally limited to the non-challenge board families audited in `engine/src/preview/transitions.rs` (up to ten seats); unmodeled post-score hooks invalidate the ledger, not independent activation counts. Do not interpret this prototype as all-Joker coverage. The test-only real-RNG mode is not an observation source.

From `engine` run `cargo test --locked --features tier-c --test tier_c --test tier_c_shop` and repeat `cargo test --locked --release --test tier_c -- --ignored --nocapture` with and without `--features tier-c` before `--`. For the offline matrix use `cargo test --locked --release --features tier-c --test tier_c_shop -- --ignored --nocapture`. Each response is conditional on the specified public hand, levels and seating, not an expected score, a legal atomic swap or a recommendation.
