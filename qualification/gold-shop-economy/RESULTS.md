# Gold shop planning stopped at the public-information gate

**Keep the frozen release. The proposed shop teacher failed source qualification before fitting.** In a controlled native shop, a hidden hand type carried over from the original game changed a later legal skip under the same resampling key. In two other fixtures the release’s action probabilities changed when only the private rank under a Stone card changed. The 192 reserved Gold confirmation roots remain unopened. The study produced zero search labels, optimizer updates, paired outcome games or evidence of a change in win rate. [Independent preflight](PREFLIGHT.md) · [Independent closeout](CLOSEOUT.md) · [Summary receipt](evidence/summary.json)

## Two native counterexamples

**Orbital tags and ante reversals.** The two copies began with identical packed observations, identical legal masks, the same visible voucher and the same cash. A Small Orbital tag was absent, so its underlying hand had never been shown. Both copies received the same fresh world key. Each bought Hieroglyph, revisited the ante and received a newly generated Small Orbital tag. The same legal skip awarded three levels to **Four of a Kind** in one copy and **Two Pair** in the other. This reproduced both before and after the engine had cached the hand. A positive control preserved an Orbital hand that had actually been displayed. The fixture supplied cash and a voucher, fixed the boss and advanced public scores for speed. The native engine generated the later tag and applied the award. [Rust fixtures](../../engine-py/tests/shop_belief.rs) · [Native execution log](evidence/guards/export-fixtures-log.txt)

**Stone cards and the released checkpoint.** Marble Joker created a Stone directly, without a previously visible ordinary card. Changing only its underlying rank, with suit, creation order and other cards fixed, changed two deck-histogram cells and two deck-token cells on every tested world key. A second fixture changed the underlying rank of a freshly offered Stone and changed two shop-token cells. Integer observations and legal masks matched for both fixture pairs. Through the normal FP32 greedy actor, the maximum absolute change in its shared representation was 0.0555 for the Marble Stone and 0.1058 for the offered Stone. The actor still bought the same slot in both pairs, but its action log probability and value changed. Identical inputs produced zero difference; exchanging batch lanes changed a coordinate by at most 0.000004. These tests establish input exposure. They do not quantify how often that exposure changes a game outcome. [Native source](../../engine-py/src/obs_r5.rs) · [Frozen actor outputs](evidence/encoder.json) · [Numerical controls](evidence/encoder-controls.json) · [Fixture inputs](evidence/counterfactual-inputs.zip)

## The close-blind shops the release actually reached

Each of 96 fresh source games received one target ante before play. A shop qualified at its first decision after cash-out if the preceding blind was cleared with at most one spare hand and the visible shop offered an affordable positive-price Joker, Planet or Voucher, a paid legal reroll and an immediate exit. Every originating game counted. Later offers and terminal outcomes played no part in selection. The stock release used the same native Red Deck, Gold, random-unlock and v5 ordering configuration as the preceding run. [Complete registration](evidence/registration.json) · [All roots and decision-time offers](evidence/census.json.gz)

| Assigned ante | Fresh starts | Reached a shop at that ante | Shop entries considered | Admitted roots |
|---|---:|---:|---:|---:|
| 3 | 24 | 19 | 50 | 12 |
| 4 | 24 | 16 | 36 | 7 |
| 5 | 24 | 15 | 34 | 8 |
| 6 | 24 | 11 | 19 | 7 |
| **Total** | **96** | **61** | **139** | **34** |

Thirty-five games ended before their assigned ante. Of 139 considered shop entries, 95 followed an easier blind, 27 offered a free reroll and eight lacked an affordable buy of the required kind. Reasons overlap. Native capacity rules also blocked 132 otherwise affordable Joker offers across 76 shops. The log preserves item IDs, prices, editions, rental, perishable and eternal status, cash, credit and native legality. Those features support a future learned estimate of scaling or survivability once the input path qualifies. [Source ledger](evidence/census.json.gz)

Fourteen admitted shops followed a blind cleared with zero hands spare and 20 with one spare. Yet **all 34 could pay for both the cheapest eligible purchase and the $5 reroll**, with at least $14 of credit-adjusted headroom afterward. Cash ranged from $22 to $62. The frozen actor made nine eligible buys and two rerolls. Its other 23 first actions were 15 pack openings, four buy-and-use actions, three Joker sales and one other buy. A three-choice selector would omit the incumbent’s actual action in more than two-thirds of these shops. This population measures decisions after a close blind. It supplied no examples of an immediate affordability conflict between the cheapest qualifying buy and a reroll. [Native transactions and per-root replay audit](evidence/source-audit.json)

Exactly 18,654 source decisions replayed. On those 96 games, 34 exposed a rank on a Stone in a revealed pack, 26 displayed Stone tokens in a shop’s deck representation, and 18 bought an ante-decreasing voucher. A deck Stone can have a previously known rank if the player transformed an ordinary card. A voucher purchase alone cannot establish that an Orbital disclosure occurred. These are exposure counts, separate from the synthetic causal witnesses. [Replay receipt](evidence/source-audit.json)

## Decision and conditions for a new outcome test

Repair the actor observation and simulator world builder together. Preserve facts the player saw, including a card’s known rank before a visible transformation or an actually shown Orbital hand at a particular ante and blind. For never-revealed fields, represent uncertainty in the actor and independently sample compatible private values for simulation. Check the other hidden-state cases identified in review, including Amber Acorn order and remembered Ancient Joker targets. Qualification requires equal policy inputs for indistinguishable histories, equal later visible effects under a common world key, and a positive control preserving known information. Then remeasure the frozen actor on new source roots. Keep historical simulator replays attributable to their original interface. [Review and proposed gates](CLOSEOUT.md)

Only after that repair should a learned shop selector be tested. Include the stock action even when it opens a pack, sells, or buys and uses an item. Define actual purchase-versus-save pressure prospectively from visible cash, credit, prices and competing affordable investments. Qualify the selector on disjoint source games and independent terminal futures. Any promotion requires more natural Gold wins on untouched paired roots.

For a future rollout design, Yadav et al. distinguish sharing simulated randomness throughout a trajectory from sharing it only after the compared policies have a common continuation. Their variance result uses a finite-horizon Markov model. A pair of Forkei runs can have different public histories after the first purchase and can consume randomness in different orders. Measure variance of the paired *difference* and keep world selection separate from evaluation. Sharing seeds does not correct an invalid public-state sampler. [Yadav et al., sections 2 and 3.1](https://arxiv.org/html/2605.04732v1)

## Reproduction and cost

The core qualification finished in 178.29 seconds. With the additional replay, fixture and numerical checks, 158.99 seconds were spent inside guarded worker processes. The last check finished 5.71 minutes after the original start, within the 40-minute cap. Peak worker footprint was 395 MiB. All stages used the M1 CPU under the ordinary thermal, pressure and disk guards. Cloud spend was $0. [Hardware receipts](evidence/guards) · [Checksums](evidence/SHA256SUMS)

From the repository root in a fresh pinned checkout with its original released weights, run the following command. It recreates the fixtures and the **source-only** population and guards each worker. The normal run refuses to replace existing evidence. The confirmation roots in the registration serve only as a sealed reservation.

```sh
.venv/bin/python qualification/gold_shop_census.py run
```

The raw execution is local under `runs/gold-shop-economy-v1`. The evidence directory includes all three natural command tapes, fixture inputs, source observations and resource receipts. [Source coordinator](../gold_shop_census.py) · [Replay audit](../shop_economy_receipt.py) · [Prior last-discard closeout](../gold-last-discard/RESULTS.md)
