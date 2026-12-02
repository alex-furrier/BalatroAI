# Frozen policy behavior on fresh White and Gold games

The released policy won **28/32 White** (87.5%, Wilson 95% CI 71.9–95.0%) and **13/64 Gold** (20.3%, 12.3–31.7%). At least one observable deck edit occurred on 31/32 White and 51/64 Gold starts. Every winner on both stakes edited the deck. This establishes that deck manipulation is in this policy's native behavior distribution. It does not identify an optimal edit frequency.

The test used the previously registered hash namespace, frozen v5 policy, Red Deck, greedy fp32 CPU and engine ordering. The Rust expert on the same roots won 11/32 White and 0/64 Gold. Policy-minus-expert gains were +53.1 points [34.4, 68.8] and +20.3 [10.9, 31.3] by paired seed bootstrap. On the 32 cross-stake pairs, Gold won 5 vs White's 28, a difference of −71.9 points [−87.5, −56.2]. Every one of the 19,942 native policy decisions replayed with matching packed observations, masks and terminal flags. There were zero truncations, zero policy fallbacks and zero illegal expert actions. The root sets have no overlap with our previous qualification. The publisher's complete training roots are unavailable. [Registration](BEHAVIOR_PROTOCOL.md) · [Root-level outcomes and native tapes](evidence/protected-audit/) · [Earlier separate panel](MIGRATION.md)

| Reached outcome | White, 32 starts | Gold, 64 starts |
|---|---:|---:|
| Cleared boss at Ante 1 or later | 31 | 60 |
| Ante 2 or later | 30 | 52 |
| Ante 3 or later | 30 | 43 |
| Ante 4 or later | 30 | 37 |
| Ante 5 or later | 30 | 26 |
| Ante 6 or later | 30 | 17 |
| Ante 7 or later | 28 | 16 |
| Ante 8 (win) | 28 | 13 |

**Gold losses accumulated through Antes 3–6.** Thirty-five of 51 ended on these four antes, with 11 at Ante 5 and 9 at Ante 6. Thirteen of 51 ended on the Big Blind and seven on the Small Blind. A named boss alone would miss these 20 ordinary-blind deaths. Three of sixteen Gold roots clearing boss seven failed to win. This panel makes midgame score capacity a higher-priority diagnostic than a final-boss-only fix. Blind identities, boss clear events and ante labels come from the native chronology. Ante reduction vouchers can cause more than eight actual boss fights.

| Deck behavior | White | Gold |
|---|---:|---:|
| Starts with observable item action → deck change | 31/32 | 51/64 |
| Confirmed edit decisions, all starts | 365 | 453 |
| Starts with a size-increasing item action | 30/32 | 43/64 |
| Starts with a size-decreasing item action | 7/32 | 8/64 |
| Median last preterminal deck size | 59 (49–72) | 54 (47–83) |
| Wins using at least one confirmed deck edit | 28/28 | 13/13 |
| Losses using at least one confirmed deck edit | 3/4 | 38/51 |

The audit records an edit when an item decision changes total public card count, or when two complete visible composition summaries differ. It combines draw/unknown-hand counts, visible hand rows and known discard composition; the public features conserve rank/suit and enhancement, seal and edition marginals. Equal marginals can hide identity-level exchanges. One Gold item decision had incomplete composition on at least one side. The last observed deck precedes the native auto-reset. Unobserved equal-marginal changes and causal benefits are unknown. [Audit implementation](strategy_audit.py) · [Per-root edits, item offers and outcomes](evidence/protected-audit/behavior.json)

Two independent checks distinguish real edits from card movement. Justice, Chariot and Devil increased their specific Glass, Steel and Gold counts on all 125 eligible targeted uses across both stakes, including 62/62 Gold. None of 3,921 complete pack-opening and reroll transitions changed the deck summary. This guards against counting a temporary draw into the hand as an edit.

Across the Gold panel, 707 Tarot slot selections came from 2,239 legal slot presentations over inventory use, buy-and-use and pack pick. Of those, 142 carried an explicit target and 142 had an observable deck change. Spectrals had 65 selections from 177 legal slot presentations and 55 observable deck changes. Planets had 577 selections from 2,613 presentations and zero deck-composition edits, consistent with their hand-level effects. Offers on successive decisions count again; repeated slots are not independent draws. These inventories, actions and comparisons are recorded for both outcomes. A purchase, sale, legal target, and confirmed deck edit are separate events.

Hologram appeared in the last observed Joker inventory of 9/13 Gold winners and 3/51 losers; Card Sharp appeared in 6/13 winners. Only two winning Gold builds held Stuntman and one held Cavendish. On White, none of the 28 final winning builds contained either. These observations answer the earlier concern about dependence on basic score Jokers and unmodified decks. They do not establish that acquiring Hologram causes a win: surviving longer also gives a policy more opportunities to acquire it.

For a subsequent learning experiment, keep this policy frozen as the comparator. On *new training/development roots*, estimate which midgame shop investments preserve probability of clearing the next two blinds, controlling for ante, cash, existing capacity, legal offers and continuation. Gate on fresh natural Gold outcomes and all-start ante survival. The present protected panel serves as evidence only; no fitting, scoring-rule change or checkpoint selection occurred.
