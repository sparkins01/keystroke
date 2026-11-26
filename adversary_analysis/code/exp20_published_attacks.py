"""
Experiment 20 (R2 revision): published attacks as comparators (reviewer 2, round 2, point 5).

Adversaries with no data on the victim (A2 level):
  A2_indep           the paper's A2, extended to ten independent draws
  A2_kpp_targeted    Negi et al. (NDSS 2018), Algorithm 1. The pool is other
                     people typing this password. The first try is the mean of the
                     pool; each later try is a pool sample drawn with probability
                     proportional to its squared distance from the nearest earlier
                     try. "Targeted" refers to the password, not to the victim.
  A2_kpp_indisc      Negi et al., Algorithm 2. The pool is 20,000 synthetic samples
                     from two-component Gaussian mixtures per key hold and per
                     release-press digraph, fitted to other people typing OTHER
                     passwords. Tries are then chosen as above.

Adversaries with two weeks of the victim's timings (A4 level):
  A4_sampled         the paper's A4
  A4_kpp             the paper's A4 with its tries diversified as in Algorithm 1
  A4_distance        a simplified model of the idea in Monaco, Ali and Tappert
                     (BTAS 2015): log press-to-press latency is linear in the
                     distance between the keys. Fitted to the victim's leaked
                     typing, with holds drawn from the victim's own. It is NOT a
                     reimplementation of their two-state model.

Differences from Negi et al.: pools come from training-fold participants only;
timing dimensions are clipped at the 1.5 x IQR fence of the pool before distances
are taken, as the paper's feature pipeline does; and thresholds are the paper's
(5% FNMR, leave-one-participant-out) rather than the equal error rate.

Usage:  python exp20_published_attacks.py --mechanisms M1 M2 --folds 0
        python exp20_published_attacks.py --analyse
"""
import argparse
import glob
import os
import time
import warnings
import zlib
from math import comb

import numpy as np
import torch
import pandas as pd
from sklearn.mixture import GaussianMixture

import exp14_rescore as e14
from dataset_cache import load_dataset
from splits import fold_splits
from password_metadata import build_password_metadata
from exp2_transfer import (canonical_keys, per_password_tables, population_profile, victim_profile,
                           forge, sample_timings, to_feature_vector, to_raw_sequence,
                           keyed_rng, K_ENROLLMENT, EARLY_WEEKS)
from exp3_m4 import embed_sequences, score_against_gallery
from exp4_ladder import score_vectors_m2
from lopo import lopo_thresholds

warnings.filterwarnings('ignore')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULT_DIR = os.environ.get('KD_ADVERSARY_RESULT_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'))
OUT = os.path.join(RESULT_DIR, 'exp20_scores')
TRIES = 10
POOL = 20000
MIN_OBS = 20           # fewer observations than this count as unseen
GALLERY = ['fold', 'participant_id', 'password_id', 'enrol_week']
TRIALS = {'M1': 'exp1_trials', 'M2': 'exp3_trials_M2_ShallowML', 'M3': 'exp3_trials_M3_TypeNet',
          'M4': 'exp3_trials_M4_TypeFormer'}
ORDERED = ('A2_kpp_targeted', 'A2_kpp_indisc', 'A4_kpp')

ROWS = [("1234567890-=", 0.0), ("qwertyuiop[]", 0.5), ("asdfghjkl;'#", 0.75), ("\\zxcvbnm,./", 0.25)]
SHIFTED = dict(zip('!"$%^&*()_+{}:@~|<>?', "1245678906=[];'#\\,./"))
POS = {c: (x + off, y) for y, (row, off) in enumerate(ROWS) for x, c in enumerate(row)}


def key_position(k):
    k = k.lower()
    return POS.get(k) or POS.get(SHIFTED.get(k, ''))


def key_distance(a, b):
    p, q = key_position(a), key_position(b)
    return None if p is None or q is None else float(np.hypot(p[0] - q[0], p[1] - q[1]))


def rng_for(*a):
    return np.random.RandomState(zlib.crc32('|'.join(map(str, a)).encode()) % (2 ** 32))


def fence(x):
    q1, q3 = np.percentile(x, [25, 75], axis=0)
    return np.clip(x, q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))


def kmeanspp_tries(X, rng, n=TRIES):
    """Algorithm 1 of Negi et al.: the mean, then D^2-weighted samples of X."""
    tries = [X.mean(axis=0)]
    d2 = ((X - tries[0]) ** 2).sum(axis=1)
    for _ in range(n - 1):
        p = d2 / d2.sum()
        tries.append(X[rng.choice(len(X), p=p)])
        d2 = np.minimum(d2, ((X - tries[-1]) ** 2).sum(axis=1))
    return tries


def from_flight(v, n):
    """(dwells, press-to-press intervals) from [holds, release-to-press flights]."""
    return v[:n], v[:n - 1] + v[n:]


def mixture(values, rng):
    v = np.asarray(values, dtype=float)
    if len(v) > 2000:
        v = v[rng.choice(len(v), 2000, replace=False)]
    k = 2 if len(np.unique(v)) > 10 else 1
    return GaussianMixture(k, reg_covar=1e-8, random_state=0).fit(v[:, None])


def indiscriminate_pool(train_tables, pw, keys, rng):
    """20,000 samples from per-key and per-digraph mixtures, other passwords only."""
    hold, flight = {}, {}
    all_hold, all_flight = [], []
    for tabs in train_tables:
        for w, (h, f) in tabs.items():
            if w == pw:
                continue
            for k, v in h.items():
                hold.setdefault(k, []).extend(v)
            for k, v in f.items():
                flight.setdefault(k, []).extend(v)
    all_hold = [x for v in hold.values() for x in v]
    all_flight = [x for v in flight.values() for x in v]
    n = len(keys)
    X = np.empty((POOL, 2 * n - 1))
    unseen = 0
    for i, k in enumerate(keys):
        src = hold.get(k, [])
        src = src if len(src) >= MIN_OBS else all_hold
        X[:, i] = mixture(src, rng).sample(POOL)[0][rng.permutation(POOL), 0]
    for i, pr in enumerate(zip(keys[:-1], keys[1:])):
        src = flight.get(pr, [])
        if len(src) < MIN_OBS:
            unseen += 1
            src = all_flight
        X[:, n + i] = mixture(src, rng).sample(POOL)[0][rng.permutation(POOL), 0]
    X[:, :n] = np.maximum(X[:, :n], 0)
    return X, unseen


def flight_tables(dataset, participant_ids):
    """Per participant and password: holds per key and release-to-press flights per digraph."""
    want, out = set(participant_ids), {}
    for s in dataset.samples:
        if s.participant_id not in want:
            continue
        keys, d, iv = sample_timings(s)
        if len(keys) < 2:
            continue
        h, f = out.setdefault(s.participant_id, {}).setdefault(s.password_id, ({}, {}))
        for k, x in zip(keys, d):
            h.setdefault(k, []).append(x)
        for a, b, x in zip(keys[:-1], keys[1:], iv - d[:-1]):
            f.setdefault((a, b), []).append(x)
    return list(out.values())


def distance_model(tab, pw):
    """log interval = a + b * distance, from the victim's other passwords; holds as observed."""
    D, L, holds = [], [], []
    for w, (dw, dg) in tab.items():
        if w == pw:
            continue
        for v in dw.values():
            holds.extend(v)
        for (a, b), v in dg.items():
            x = key_distance(a, b)
            if x is not None:
                D += [x] * len(v)
                L += list(np.log(np.maximum(v, 1e-4)))
    if len(L) < 20:
        return None
    D, L = np.array(D), np.array(L)
    b, a = np.polyfit(D, L, 1)
    return a, b, float(np.std(L - a - b * D)), np.array(holds), float(D.mean())


def forge_distance(keys, model, rng):
    a, b, s, holds, mean_d = model
    n = len(keys)
    dist = [key_distance(x, y) for x, y in zip(keys[:-1], keys[1:])]
    dist = np.array([mean_d if x is None else x for x in dist])
    iv = np.exp(a + b * dist + rng.normal(0, s, n - 1))
    return holds[rng.randint(0, len(holds), n)], iv


def build_sets(keys, pop, pw, pid, early, victim_tab, kpp_pool, ind_pool):
    n = len(keys)
    D, I = pop['dwell_pool'], pop['interval_pool']
    sets = {}
    r = rng_for(pid, pw, 'indep')
    sets['A2_indep'] = [(D[r.randint(0, len(D), n), np.arange(n)],
                         I[r.randint(0, len(I), n - 1), np.arange(n - 1)]) for _ in range(TRIES)]
    sets['A2_kpp_targeted'] = [from_flight(v, n) for v in kmeanspp_tries(kpp_pool, rng_for(pid, pw, 'tgt'))]
    sets['A2_kpp_indisc'] = [from_flight(v, n) for v in kmeanspp_tries(ind_pool, rng_for(pid, pw, 'ind'))]
    vp = victim_profile(victim_tab, exclude_pw=pw)
    if np.isfinite(vp['global_dwell']):
        g = keyed_rng(pid, pw, 'early')
        sets['A4_sampled'] = [forge(keys, pop, vp, 'A4_keyed', rng=g) for _ in range(TRIES)]
        g = rng_for(pid, pw, 'kpp4')
        pool = np.array([np.r_[forge(keys, pop, vp, 'A4_keyed', rng=g)] for _ in range(1000)])
        sets['A4_kpp'] = [(v[:n], v[n:]) for v in kmeanspp_tries(fence(pool), rng_for(pid, pw, 'kpp4t'))]
        model = distance_model(victim_tab, pw)
        if model is not None:
            g = rng_for(pid, pw, 'dist')
            sets['A4_distance'] = [forge_distance(keys, model, g) for _ in range(TRIES)]
    return {k: [(np.maximum(d, 1e-4), np.maximum(iv, 1e-4)) for d, iv in v] for k, v in sets.items()}


def run(mechanisms, folds):
    os.makedirs(OUT, exist_ok=True)
    dataset = load_dataset()
    meta = {r['password_id'] for r in build_password_metadata()}
    for fold, train_ids, val_ids, test_ids in fold_splits(dataset.participant_ids):
        if folds is not None and fold not in folds:
            continue
        t0 = time.time()
        train_tables = flight_tables(dataset, train_ids)
        early = per_password_tables(dataset, test_ids, weeks=set(EARLY_WEEKS))
        prepared, unseen = {}, 0
        for pw in dataset.password_ids:
            if pw not in meta:
                continue
            keys = canonical_keys(dataset, pw)
            if len(keys) < 3:
                continue
            pop = population_profile(dataset, train_ids, pw)
            n = len(keys)
            kpp = fence(np.hstack([pop['dwell_pool'], pop['interval_pool'] - pop['dwell_pool'][:, :-1]]))
            ind, u = indiscriminate_pool(train_tables, pw, keys, rng_for(fold, pw, 'pool'))
            unseen += u
            prepared[pw] = (keys, pop, kpp, fence(ind))
        print(f'fold {fold}: pools ready, {unseen} unseen digraphs [{(time.time() - t0) / 60:.1f} min]', flush=True)

        sets_by_unit = {}
        for pid in test_ids:
            for pw, (keys, pop, kpp, ind) in prepared.items():
                if pid in early:
                    sets_by_unit[(pid, pw)] = build_sets(keys, pop, pw, pid, early, early[pid], kpp, ind)
        print(f'fold {fold}: forgeries ready [{(time.time() - t0) / 60:.1f} min]', flush=True)

        for mech in mechanisms:
            path = os.path.join(OUT, f'{mech}_fold{fold}.parquet')
            if os.path.exists(path):
                continue
            t1 = time.time()
            matcher, clipper = e14.build_matcher(mech, dataset, fold, train_ids, DEVICE)
            rows = []
            for (pid, pw), sets in sets_by_unit.items():
                keys = prepared[pw][0]
                flat = [(k, i, d, iv) for k, v in sets.items() for i, (d, iv) in enumerate(v)]
                if mech in ('M3', 'M4'):
                    seqs = [to_raw_sequence(keys, d, iv) for _, _, d, iv in flat]
                    per_model = [embed_sequences(m.model, m.clipper, seqs, DEVICE) for m in matcher.matchers]
                else:
                    vecs = [to_feature_vector(keys, d, iv) for _, _, d, iv in flat]
                    if mech == 'M1':
                        V = np.vstack([clipper.transform(v, pw) for v in vecs])
                sw = {w: dataset.sessions_at_week(pid, pw, w) for w in range(1, 9)}
                for i in sorted(w for w, v in sw.items() if v):
                    pool = dataset.sessions_for(pid, pw, max_week=i)
                    same = [x for x in pool if x in set(sw[i])]
                    reserved = same[-1] if len(same) >= 2 else None
                    cand = [x for x in pool if x != reserved]
                    if not cand:
                        continue
                    gallery = matcher.gallery(dataset, clipper, cand[-K_ENROLLMENT:])
                    if mech in ('M3', 'M4'):
                        sc = score_against_gallery(gallery, per_model)
                    elif mech == 'M1':
                        sc = (-np.abs(V - gallery[0]) / gallery[1]).sum(1)
                    else:
                        sc = score_vectors_m2(matcher, gallery, clipper, vecs, pw)
                    rows += [(fold, pid, pw, i, k, t, float(s)) for (k, t, _, _), s in zip(flat, sc)]
            pd.DataFrame(rows, columns=GALLERY + ['attack', 'variant', 'score']).to_parquet(path, index=False)
            print(f'fold {fold} {mech}: {len(rows):,} scores [{(time.time() - t1) / 60:.1f} min]', flush=True)


def best_of(k, n, q):
    return 1.0 if n - k < q else 1.0 - comb(n - k, q) / comb(n, q)


def analyse():
    lines, rows = [], []

    def emit(s=''):
        print(s)
        lines.append(str(s))

    for mech in TRIALS:
        files = sorted(glob.glob(os.path.join(OUT, f'{mech}_fold*.parquet')))
        if len(files) < 5:
            continue
        sc = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        tr = pd.concat([pd.read_parquet(f) for f in
                        sorted(glob.glob(os.path.join(RESULT_DIR, TRIALS[mech], '*.parquet')))], ignore_index=True)
        for delta in (0, 7):
            g = tr[(tr['role'] == 'genuine') & (tr['delta'] == delta)]
            thr = lopo_thresholds(g, [0.05])[0.05]
            d = sc.merge(g[GALLERY].drop_duplicates(), on=GALLERY)
            t = np.array([thr.get(k, np.nan) for k in zip(d['fold'], d['participant_id'])])
            d = d[~np.isnan(t)].assign(hit=lambda x: x['score'].values >= t[~np.isnan(t)])
            for attack, x in d.groupby('attack'):
                row = {'mechanism': mech, 'delta': delta, 'attack': attack,
                       'galleries': x[GALLERY].drop_duplicates().shape[0]}
                for q in (1, 3, 5, 10):
                    if attack in ORDERED:
                        # the tries have an order, so the first q are used
                        u = x[x['variant'] < q].groupby(GALLERY)['hit'].max()
                        row[f'n{q}'] = float(u.mean())
                    else:
                        c = x.groupby(GALLERY)['hit'].agg(['sum', 'size'])
                        p = {(k, n): best_of(int(k), int(n), q) for k, n in set(map(tuple, c.values))}
                        u = pd.Series([p[tuple(v)] for v in c.values], index=c.index)
                        row[f'n{q}'] = float(u.mean())
                    if q in (3, 10):
                        pv = u.groupby('participant_id').mean()
                        row[f'median_victim_n{q}'] = float(pv.median())
                        row[f'victims_over_half_n{q}'] = float((pv > 0.5).mean())
                rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(RESULT_DIR, 'exp20_published_attacks.csv'), index=False)
    emit('=' * 84)
    emit('EXPERIMENT 20: published attacks as comparators, 5% budget')
    emit('=' * 84)
    for delta in (0, 7):
        for q in (1, 3, 5, 10):
            emit(f'\nsuccess within {q} tries, delta = {delta}')
            emit(tab[tab['delta'] == delta].pivot(index='attack', columns='mechanism', values=f'n{q}')
                 .to_string(float_format=lambda v: f'{v:.3f}'))
    emit('\nshare of victims for whom more than half of their galleries are passed within ten tries, delta = 0')
    emit(tab[tab['delta'] == 0].pivot(index='attack', columns='mechanism', values='victims_over_half_n10')
         .to_string(float_format=lambda v: f'{v:.3f}'))
    with open(os.path.join(RESULT_DIR, 'exp20_summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mechanisms', nargs='+', default=['M1', 'M2', 'M3', 'M4'])
    ap.add_argument('--folds', type=int, nargs='*', default=None)
    ap.add_argument('--analyse', action='store_true')
    a = ap.parse_args()
    if a.analyse:
        analyse()
    else:
        run(a.mechanisms, set(a.folds) if a.folds else None)
