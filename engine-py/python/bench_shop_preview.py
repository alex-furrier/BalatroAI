"""Offline natural games. Time only packed stepping and optional owned PyO3 reads."""
import argparse
import time

import numpy as np

import balatro_env as be

CONFIG = dict(obs_version=5, stake=8, deck='red', auto_order=True, auto_card_order=True,
              ordered_targets=True, copier_phase_swap=True, endless=False)
LAYOUT = be.env_spec()['PACKED']
if 'TIER_C_ABI' in be.env_spec():
    CONFIG['facts_only'] = True


def view(buf, group, key):
    f = LAYOUT[group][key]
    return buf[group][:, f['offset']:f['offset'] + f['len']].reshape(-1, *f['shape'])


def actions(buf):
    # Deterministic public driver, not a trained policy. No preview sidecar input.
    types = view(buf, 'mask_b', 'action_type_mask')
    n = len(types)
    verb = np.full(n, -1, np.int64)
    pointer = np.zeros(n, np.int64)
    for a in (0, 2, 14, 15, 13):
        verb[types[:, a].astype(bool)] = a
    for a, key in ((8, 'shop_mask'), (11, 'pack_open_mask'), (12, 'pack_mask')):
        mask = view(buf, 'mask_b', key).copy()
        if a == 12:
            # Arcana/Spectral can require extra clicks. Skip those packs.
            mask[view(buf, 'obs_f', 'global')[:, [233, 235]].any(1)] = 0
        use = mask.any(1) & types[:, a].astype(bool)
        verb[use] = a
        pointer[use] = mask[use].argmax(1)
    plays = view(buf, 'obs_f', 'sub_play')
    sub = np.where(plays[:, :, 0] > 0, plays[:, :, 2], -1).argmax(1)
    hidden = ~plays[:, :, 0].any(1)
    sub[hidden] = view(buf, 'mask_b', 'card_forced_mask')[hidden].argmax(1)
    return verb, sub, pointer, np.zeros((n, 3), np.int64), np.zeros(n, np.int64)


def start(seeds, threads):
    vec = be.BalatroVecEnv(len(seeds), CONFIG, threads=threads)
    buf = vec.buffers()
    vec.reset_arrays(seeds)
    vec.set_hold(list(range(len(seeds))))
    return vec, buf


def record(seeds, threads):
    vec, buf = start(seeds, threads)
    active = np.ones(len(seeds), bool)
    tape = []
    while active.any():
        act = actions(buf)
        assert (act[0][active] >= 0).all()
        vec.step_arrays(*act)
        assert not buf['truncated'].any() and not buf['fallback'][active].any()
        tape.append((act, int(active.sum()), buf['terminated'].copy()))
        active &= ~buf['terminated'].astype(bool)
    return tape


def replay(groups, threads, enabled, v21):
    lanes = [(start(seeds, threads), tape) for seeds, tape in groups]
    elapsed = 0
    for k in range(max(len(t) for _, t in lanes)):
        for (vec, buf), tape in lanes:
            if k >= len(tape):
                continue
            act, _, expected = tape[k]
            t = time.perf_counter_ns()
            if enabled:
                vec.shop_preview_v21() if v21 else vec.shop_preview()
            vec.step_arrays(*act)
            elapsed += time.perf_counter_ns() - t
            np.testing.assert_array_equal(buf['terminated'], expected)
    return elapsed / 1e9


def latency(n, v21):
    samples = {3: [], 4: []}
    for i in range(n):
        vec, buf = start([700000 + i], 1)
        while True:
            phase = view(buf, 'obs_f', 'global')[0, :6].argmax()
            act = actions(buf)
            t = time.perf_counter_ns()
            rows = vec.shop_preview_v21()[0] if v21 else vec.shop_preview()
            mid = time.perf_counter_ns()
            vec.step_arrays(*act)
            end = time.perf_counter_ns()
            if phase in samples:
                if v21:
                    count = (len(rows) - 80) // 144 if rows else 0
                    assert not rows or len(rows) == 80 + 144 * count
                    valid = sum(all(rows[83 + 144*i + 16*j] & 1 for j in range(5)) for i in range(count))
                else:
                    count, valid = len(rows), rows[:, 4].sum()
                samples[phase].append(((mid-t)/1000, (end-t)/1000, count, valid))
            assert not buf['truncated'][0] and not buf['fallback'][0]
            if buf['terminated'][0]:
                break
    for phase, data in samples.items():
        x = np.array(data)
        eligible = x[x[:, 2] > 0, 0]
        print('phase', phase, 'n', len(x), 'eligible', len(eligible), 'rows/valid', x[:, 2:].sum(0),
              'us [read,read+step] mean', x[:, :2].mean(0), 'p50/p95', np.percentile(x[:, :2], [50, 95], axis=0),
              'nonempty read p50/p95', np.percentile(eligible, [50, 95]) if len(eligible) else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--games', type=int, default=128)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--v21', action='store_true', help='time the Joker-only five-probe wire')
    args = parser.parse_args()
    groups = []
    for i in (0, 128):
        seeds = list(range(600000+i, 600128+i))
        groups.append((seeds, record(seeds, args.threads)))
    steps = sum(n for _, tape in groups for _, n, _ in tape)
    print('2x128 first terminals, live steps', steps, 'threads per vector', args.threads)
    replay(groups, args.threads, True, args.v21)
    latency(args.games, args.v21)
    times = np.array([replay(groups, args.threads, flag, args.v21) for _ in range(args.reps)
                      for flag in (False, True, True, False)]).reshape(-1, 4)
    print('ABBA seconds', times)
    sps = steps / np.median(times[:, [0, 3, 1, 2]].reshape(-1, 2, 2), axis=(0, 2))
    print('baseline/preview SPS', sps, 'change %', 100 * (sps[1]/sps[0] - 1))


if __name__ == '__main__':
    main()
