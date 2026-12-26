# Public reference hands (opt-in)

Build `engine-py` with `shop-preview` and use obs v5. `env.shop_preview()` and `vec.shop_preview()` return an owned `float64[N,12]` array for the current decision, not the last transition. No changes to bound buffers, `env_spec`, legal actions or rewards. Call after reset/step and before the next action. Do not align rows by iteration order.

Columns: lane, verb (8 BUY, 12 PICK), native local pointer, sold Joker pointer (-1 for direct), valid, change in dollars, change in free Joker slots, change in free consumable slots, then four changes in `log10(1 + score)`. The probes are 10 high, King high, tens and Kings (two pair), and a pair of nines holding a red-seal Steel King. No boss, no deal; use the first play of a reference round, current public levels and inventory, append purchased Jokers on the right. Targeted consumables use the minimum visible hand prefix, not an optimized targeting policy. A shop consumable goes into inventory. A revealed pack consumable is used. No unopened contents, next shop or reroll preview.

Absence is not illegality: unsupported phases, challenges, concealed hands, unseen discards, overflow and active Amber Acorn abstain. Unsupported effects (including random pack creation) can return valid=0. A valid zero measures only these hands; it says nothing about growth, future income or run value. Continue using the simulator masks. Never threshold these features, filter candidates, add a greedy logit, or replace the public offer tokens.

## v3.5 preview semantics

Check `balatro_env.PREVIEW_SEMANTICS_VERSION == 35` on a `shop-preview` build. Method suffixes identify layouts, not producer semantics. S2 and S4 change values **in place** on scalar, vector, tuple and buffer paths, including the older layouts that share these surfaces. The v3.4 ABI below is unchanged: 54,485 floats per observation, 40,209 preview floats. For historical v3.4 replay, pin the **`b53c4f54` wheel**; calling a `_v34` method on this build does not select the old producer.

- **S2 — MOVE** (`obs_f[25485:27789]`, `[24,24,4]` per lane). Each `[from,to]` row is `[measured, delta, targets, side_change]`. Column 0 is one only for a measured score comparison. Column 1 is the matched change in `log2(1 + score)`, not a post-move remax. In hand the comparison uses the current best public subset; Shop and Pack use the mean over five public next-blind deals with matched natural plays, capped at 16 distinct changed orders. Unmeasured rows have zero score fields but can still carry target facts. Diagonals, masked moves and concealed orders are all zero.
- In every visible phase, decode column 2 with `before, after = divmod(int(targets), 25)`. Both targets refer to the **same selected copier**, even for a partner drag. Seats are one-based in the original order; zero means no target. Column 3 is the after-minus-before change in the target's side-effect flag, not a predicted trigger. The historical wheel reported only the after target and flag.
- **S4 — edits** (`obs_f[43890:53970]`, `[21,32,15]` per lane). Columns 3 and 4 replace unsigned change flags with signed after-minus-before differences in enhancement + edition and seal respectively. Missing modifiers and removed cards count as zero. Stone counts as 0.5, other enhancements as 1; Foil, Holographic and Polychrome count as 0.75, 1 and 1.5; Red Seal counts as 1.25 and other seals as 1. Equal-tier swaps can be zero. Death ranks donors by total modifier weight before permanent bonus presence and rank. These are public features, not strategic values.

## v3.4 public preview ABI

With `shop-preview`, `vec.all_previews_v34()` returns eight owned C-contiguous `float32[B, width]` arrays in lane order in one parallel pass. Each method below returns the corresponding array on the vector environment or a flat list on a scalar environment. Offsets are in floats from the start of the preview, not the observation.

| Method | Offset | Width | Logical row |
|---|---:|---:|---|
| `refill_preview_v34` | 0 | 11466 | 637 × 18 |
| `move_preview_v32` | 11466 | 2304 | 24 × 24 × 4 |
| `preview_v33` | 13770 | 16101 | unchanged |
| `edit_preview_v33` | 29871 | 10080 | 21 × 32 × 15 |
| `forecast_panel_v34` | 39951 | 14 | 14 |
| `shop_tarot_facts` | 39965 | 48 | 6 × 8 |
| `tarot_pool_ev` | 40013 | 4 | 4 |
| `acorn_obs` | 40017 | 192 | 24 × 8 |

Both fills return `None` and require writable, aligned, C-contiguous NumPy `float32` storage with the exact byte strides below, even for one lane:

- `vec.fill_previews_v34_into(out)`: `[B, 40209]`, `(160836, 4)`, disjoint from every bound buffer.
- `vec.fill_previews_v34_strided_into(obs_f)`: whole `[B, 54485]`, `(217940, 4)`, either the exact bound `obs_f` region or disjoint from every bound buffer. Only `[14019:54228]` changes. The 13417 native floats, 602 intervening floats and 257 trailing floats are untouched.

```python
obs_f = np.empty((len(seeds), 54485), dtype=np.float32)
vec.bind_buffers({'obs_f': obs_f}, obs_tail=41068)
vec.reset_arrays(seeds)
vec.fill_previews_v34_strided_into(obs_f)
previews = obs_f[:, 14019:54228]
```

Refresh after reset, step (including auto-reset) or restore. The caller-owned tail is not refreshed automatically. The fills use native decision data, not caller edits to `obs_f`. While the GIL is released, do not access or resize output storage or its aliases, or use the environment or bound buffers concurrently. Use the separate v33 methods and layout below for older readers.

## v3.3.2 in-place observation previews

`vec.fill_previews_v33_strided_into(obs_f) -> None` takes the **whole** writable, aligned, C-contiguous NumPy `float32[B, 52326]` array (byte strides `(209304, 4)`, even for one lane). Pass either the exact bound `obs_f` storage or an array disjoint from every bound buffer. Partial aliases and overlap with any other bound buffer are rejected. Do not pass a sliced preview view.

```python
obs_f = np.zeros((B, 52326), dtype=np.float32)
vec.bind_buffers({'obs_f': obs_f}, obs_tail=38909)  # 52326 - 13417
vec.reset_arrays(seeds)
vec.fill_previews_v33_strided_into(obs_f)
previews = obs_f[:, 14019:52069]  # read after filling
```

Only columns `[14019:52069]` change, in the tuple order below. The packed observation, 602 intervening floats and final 257 floats are untouched. The fill uses the current decision's roles and masks. Refresh after reset, step (including auto-reset) or restore, before reading: the caller-owned tail can still contain the previous decision. The call releases the GIL; do not access or resize the array or use the vector environment or bound buffers concurrently.

## v3.3.1 public preview ABI

`vec.fill_previews_v33_into(out) -> None` writes one row per lane into a writable, aligned, C-contiguous NumPy `float32[B, 38050]` array. Keep `out` disjoint from all bound buffers. The call releases the GIL: do not access `out`, the vector environment or its bound buffers concurrently.

Offsets and widths are in floats per lane, in `vec.all_previews_v33()` tuple order:

| Surface | Offset | Width |
|---|---:|---:|
| `refill_preview_v33` | 0 | 9555 |
| `move_preview_v32` | 9555 | 2304 |
| `preview_v33` | 11859 | 16101 |
| `edit_preview_v33` | 27960 | 10080 |
| `forecast_panel_v33` | 38040 | 10 |

Columns are zero-based:

- **Edit:** Column 1 is signed rank change / 14; 2 flags suit change; 3–4 are signed modifier differences as of v3.5 (formerly enhancement and seal change flags). Column 10 is the best donor index + 1 from a public heuristic, not an exhaustive search. Column 12 marks validity, 13 is the change in best `log2(1 + score)` and 14 is the change in the clear indicator. The four after-edit attempts are shared across the decision, with one shared baseline.
- **Refill:** Draw estimates use the public unseen pool, including hidden cards kept in hand. Column 6 marks validity, not a disclosure of the play score.
- **Seller:** Column 0 for Verdant Leaf is the signed change in `log2(1 + hands * best)` using public estimates. Otherwise it reports remaining relief. Stochastic sales still abstain.
- **Card Sharp:** Repeat estimates are frequency-weighted and account for the actual phase swap.

## v2.1: public firewall and five-probe Joker records

For Rung 0 build `engine-py` with `--features tier-c,shop-preview,public-firewall` and select `obs_version=5`. `public-firewall` is independent of the reader. It pools surviving unseen discards (including Hook) with face-down hand and draw cards in the histograms and both modified-card tables. `deck_aux[0:3]` still counts physical draw/hand/discard. Known discard count is `round(g_r5[R5_DISCARD_AUX] * 52)`; the unseen pool size is draw + face-down hand count + discard − known discard. Draw composition is exact only when that size equals draw. It also remembers shop visibility until the next ante, enumerates all public Aura clicks (including misses) and invalidates cash-sensitive macro estimates. Legacy observations stay unchanged without the flag.

`env.shop_preview_v21()` returns owned bytes; the vector method returns a list of bytes in lane order. Empty means no eligible direct Joker offer. Otherwise `len(data) == 80 + 144*N`. Decode five baseline cells, then **five cells and one capability record per offer**, in physical order. No sale search: re-read after an actual sale. Keep the existing `shop_preview()` API for the broader legacy candidate set. Never mix these records with a different decision or permute offers without their records.

- Cell: `struct.unpack_from('<BBBBfff', data, offset)` = verb (8 BUY, 12 PICK), native slot, probe id, flags, score, chips, mult. Baseline verb/slot are 255/255 with `log2(1+x)` values. Offer values are `tanh((log2(1+after) - log2(1+before))/2)`. Bits 0–4: valid, RNG requested while scoring, unsupported, copier present, valid all-zero delta. These are deterministic luck-free scores, not predictions. No hidden boss threshold is serialized.
- Probes 0–3 are the four hands above. Probe 4 plays a fixed unenhanced representative of the highest public hand level, ties toward simpler hands. Flush variants use Spades; others cycle suits. See `engine/src/game/shop_preview/market.rs` for the ranks.
- Capability: `<16f` at `160 + 144*i`. Fields 0–3: posted Δcash / 10, change in immediate interest dollars (zero on Green), positive rental cost per round, remaining Joker slots. Fields 4–12: independent play-before (High Card), matching single discard, Mercury, Hermit, one added card, non-boss blind entry, shop exit, skip pack, sale of another card. Each probes a fresh offered Joker; record its first changed Mult, ×Mult, chips or extra counter, otherwise cash or one copy/creation. Fortune Teller reads the global Tarot counter. Random draws and unmodeled effects yield no deterministic response; zero is not a value judgment. These are conditional activations, not forecasts of eligibility, full event payouts or a strategy classification.
- Fields 13–15: Blueprint compatibility, remaining perishable rounds / 5, Invisible maturity capped at 2 / 2. New Invisible offers start at zero. Owned 1/2 vs 2/2 lives in `jokers_x[JX_INVIS_ROUNDS, JX_INVIS_READY]`, not in another offer's row.

Run `cargo test --release --features tier-c,shop-preview,public-firewall --test public_firewall --test market_v21 --test shop_preview`, then `python python/tests/test_shop_preview.py` and `python python/bench_shop_preview.py --v21`. Use the nonempty p95 for the eligible-decision SLA. The first four probe deltas here are not the legacy logarithm base or scale.

## Move 1b adapter

```python
features = np.zeros((B, 8, 24, 11), dtype=np.float32)
for row in rows:
    lane, verb, slot, sold = map(int, row[:4])
    if sold != -1:
        continue  # keep separately by (lane, sold, slot) for a conditional head
    dst = features[lane, PTR_TYPES.index(verb), slot]
    dst[0:2] = (1, row[4])  # present, valid
    if row[4]:
        dst[2] = np.tanh(row[5] / 10)
        dst[3:5] = np.tanh(row[6:8])
        dst[5:9] = np.tanh(row[8:12])
    # 9:11 reserved zero; no strategy labels
```

BUY and PICK use heads 3 and 6 in the current pointer order. Leave all other heads and absent slots zero. Full-inventory SELL→BUY alternatives have two indices; do not pool by max, overwrite direct entries, or pretend BUY is legal before selling. Re-read after an actual sale.

Run `cargo test --release --features tier-c,shop-preview --test shop_preview` in `engine-py`, then `python python/tests/test_shop_preview.py` and `python python/bench_shop_preview.py` against the feature-enabled module. The benchmark times the sidecar call (including NumPy) and packed stepping separately from policy work and this optional adapter.
