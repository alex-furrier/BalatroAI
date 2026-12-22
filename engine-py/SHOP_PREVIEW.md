# Public reference hands (opt-in)

Build `engine-py` with `shop-preview` and use obs v5. `env.shop_preview()` and `vec.shop_preview()` return an owned `float64[N,12]` array for the current decision, not the last transition. No changes to bound buffers, `env_spec`, legal actions or rewards. Call after reset/step and before the next action. Do not align rows by iteration order.

Columns: lane, verb (8 BUY, 12 PICK), native local pointer, sold Joker pointer (-1 for direct), valid, change in dollars, change in free Joker slots, change in free consumable slots, then four changes in `log10(1 + score)`. The probes are 10 high, King high, tens and Kings (two pair), and a pair of nines holding a red-seal Steel King. No boss, no deal; use the first play of a reference round, current public levels and inventory, append purchased Jokers on the right. Targeted consumables use the minimum visible hand prefix, not an optimized targeting policy. A shop consumable goes into inventory. A revealed pack consumable is used. No unopened contents, next shop or reroll preview.

Absence is not illegality: unsupported phases, challenges, concealed hands, unseen discards, overflow and active Amber Acorn abstain. Unsupported effects (including random pack creation) can return valid=0. A valid zero measures only these hands; it says nothing about growth, future income or run value. Continue using the simulator masks. Never threshold these features, filter candidates, add a greedy logit, or replace the public offer tokens.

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
