use super::*;

// Reconstruct only public attributes. Neither Stone substrate nor creation
// order, forced/face-down flags or transient scoring state can break ties.
fn public(c: &Card, visible: bool) -> Card {
    let mut card = if c.is_stone() {
        Card::new(2, SUITS[0])
    } else {
        Card::new(c.id, c.suit)
    };
    card.enhancement = c.enhancement;
    card.edition = c.edition;
    card.seal = c.seal;
    card.perma_bonus = c.perma_bonus;
    card.debuff = c.debuff && (visible || is_modified(c) || c.perma_bonus > 0.);
    card
}

// Calibration, not a prediction of which cards will be held on each row.
// Use a minimal made hand, keeping visible nonparticipants in public order.
// Try no substitutes for a rejected type: missing anchors contribute no gain.
pub(super) fn anchors(
    env: &EnvCore,
    ctx: EvalContext,
    windows: &[u16],
    witness: impl Fn(u32, usize) -> Option<(u32, usize)>,
) -> Vec<(usize, f32, bool)> {
    let g = &env.game;
    let h = g.hand.len();
    let perm = env.hand_perm();
    let mut cards: Vec<_> = (0..h)
        .map(|i| public(&g.hand[perm.map(i)], true))
        .chain(unseen(env).map(|c| public(c, false)))
        .collect();
    cards[h..].sort_unstable_by_key(|c| {
        (
            c.id,
            c.suit as u8,
            c.enhancement as u8,
            c.edition.map(|e| e as u8),
            c.seal.map(|s| s as u8),
            c.perma_bonus.to_bits(),
            c.debuff,
        )
    });
    let mut groups: [Vec<usize>; 13] = Default::default();
    for (i, c) in cards.iter().enumerate() {
        if !c.is_stone() {
            groups[(c.id - 2) as usize].push(i);
        }
    }
    let mut hands = Vec::with_capacity(8);
    let mut try_hand = |kind, indices: &[usize]| {
        let n = indices.len();
        let draws = indices.iter().filter(|&&i| i >= h).count();
        let required = indices
            .iter()
            .filter(|&&i| i < h)
            .fold(0u32, |bits, &i| bits | (1 << i));
        let Some((removed, d)) = witness(required, draws) else {
            return;
        };
        let cap = h - removed.count_ones() as usize + d;
        if cap > MAX_HAND_R5 {
            return;
        }
        let mut hand = Vec::with_capacity(cap);
        hand.extend(indices.iter().map(|&i| cards[i]));
        if fast_eval(&hand, ctx).top != kind {
            return;
        }
        hand.extend(
            (0..h)
                .filter(|&i| (removed | required) & (1 << i) == 0)
                .map(|i| cards[i]),
        );
        hand.extend(
            (h..cards.len())
                .filter(|i| !indices.contains(i))
                .take(d - draws)
                .map(|i| cards[i]),
        );
        hands.push((kind, hand, n));
    };
    // Prefer ranks already visible, then a central rank, then lower rank.
    let mut order: [usize; 13] = std::array::from_fn(|i| i);
    order.sort_unstable_by_key(|&r| (groups[r].first().is_none_or(|&i| i >= h), r.abs_diff(6), r));
    for (kind, n, m) in [
        (HighCard, 1, 0),
        (Pair, 2, 0),
        (TwoPair, 2, 2),
        (ThreeOfAKind, 3, 0),
        (FullHouse, 3, 2),
        (FourOfAKind, 4, 0),
    ] {
        if let Some(&r) = order.iter().find(|&&r| groups[r].len() >= n) {
            let mut ids = groups[r][..n].to_vec();
            if m != 0 {
                let Some(&s) = order.iter().find(|&&s| s != r && groups[s].len() >= m) else {
                    continue;
                };
                ids.extend_from_slice(&groups[s][..m]);
            }
            try_hand(kind, &ids);
        }
    }
    let needed = 5 - ctx.four_fingers as usize;
    let mut available = 0u16;
    let mut visible = 0u16;
    for (r, group) in groups.iter().enumerate() {
        if let Some(&i) = group.first() {
            available |= 1 << r;
            visible |= u16::from(i < h) << r;
        }
    }
    if let Some(&w) = windows
        .iter()
        .filter(|&&w| w & !available == 0)
        .min_by_key(|&&w| (w & !visible).count_ones())
    {
        let mut ids = Vec::with_capacity(needed);
        for (r, group) in groups.iter().enumerate() {
            if w & (1 << r) != 0 {
                // Avoid an accidental straight flush when another suit exists.
                let i = group
                    .iter()
                    .copied()
                    .find(|&i| {
                        ids.first()
                            .is_none_or(|&j: &usize| cards[j].suit != cards[i].suit)
                    })
                    .unwrap_or(group[0]);
                ids.push(i);
            }
        }
        try_hand(Straight, &ids);
    }
    if let Some(suit) = SUITS.into_iter().max_by_key(|&s| {
        cards
            .iter()
            .filter(|c| c.is_suit_flush_calc(s, ctx.smeared))
            .count()
    }) {
        let ids: Vec<_> = (0..cards.len())
            .filter(|&i| cards[i].is_suit_flush_calc(suit, ctx.smeared))
            .take(needed)
            .collect();
        if ids.len() == needed {
            try_hand(Flush, &ids);
        }
    }
    let probes: Vec<_> = hands
        .iter()
        .map(|(_, hand, n)| (hand.as_slice(), *n))
        .collect();
    let mut scores = vec![];
    for ((kind, _, _), p) in hands.iter().zip(g.preview_anchors(&probes)) {
        if p.valid && p.hand == *kind && !p.debuffed_hand && p.score.is_finite() {
            scores.push((
                TYPES.iter().position(|t| t == kind).unwrap(),
                (1. + p.score.max(0.)).log2() as f32,
                p.clears_blind,
            ));
        }
    }
    scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    scores
}
