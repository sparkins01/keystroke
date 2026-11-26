"""
Experiment 21 (R2 revision): training size.

Training size (reviewer 2, round 2, point 4). M3 and M4 are trained on 51
participants per fold, with 17 more for validation, so the claim that a more
accurate mechanism does not recover the loss rests on small training sets. Here
M2, M3 and M4 are refitted on nested subsets of 17 and 34 of the same training
participants. Validation and test participants, galleries, forgeries, seeds and
thresholds are unchanged, so any difference is due to the training size.

Usage:
    python exp21_retrain.py --configs size17 size34
    python exp21_retrain.py --analyse
"""
import argparse
import dataclasses
import glob
import os
import time

import numpy as np
import pandas as pd
import torch

import exp14_rescore as e14
from dataset_cache import load_dataset
from embedding_models import (EmbeddingConfig, EmbeddingMatcher, EnsembleEmbeddingMatcher,
                              SequenceClipper, train_embedding_model)
from exp2_transfer import (build_forgeries, canonical_keys, per_password_tables, population_profile,
                           to_feature_vector, to_raw_sequence, EARLY_WEEKS, K_ENROLLMENT)
from exp3_m4 import embed_sequences, score_against_gallery
from exp4_ladder import score_vectors_m2
from features import IQRClipper
from lopo import lopo_thresholds, fmr
from metrics import compute_eer
from password_metadata import build_password_metadata
from protocol_adversary import generate_trials, trials_to_frame
from splits import fold_splits

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULT_DIR = os.environ.get('KD_ADVERSARY_RESULT_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'))
OUT = os.path.join(RESULT_DIR, 'exp21_scores')
MODELS = os.path.join(RESULT_DIR, 'exp21_models')
GALLERY = ['fold', 'participant_id', 'password_id', 'enrol_week']
N_SEEDS = 3
KEEP = {'A2_sampled': 'A2', 'A4_global_sampled_early': 'A3 2-week', 'A4_keyed_sampled_early': 'A4 2-week'}
CONFIGS = {'size17': 17, 'size34': 34}
SOURCES = {'M1': ('exp1_trials', None),
           'M2': ('exp3_trials_M2_ShallowML', 'exp3_forgeries_M2_ShallowML'),
           'M3': ('exp3_trials_M3_TypeNet', 'exp3_forgeries_M3_TypeNet'),
           'M4': ('exp3_trials_M4_TypeFormer', 'exp3_forgeries_M4_TypeFormer')}


def get_encoder(config, mech, ds, fold, seed, train_ids, val_ids, clipper):
    path = os.path.join(MODELS, f'{config}_{mech}_fold{fold}_seed{seed}.pt')
    arch = 'lstm' if mech == 'M3' else 'transformer'
    cfg = dataclasses.replace(EmbeddingConfig(), seed=seed)
    if os.path.exists(path):
        model = (e14.LSTMEncoder if mech == 'M3' else e14.TransformerEncoder)(cfg).to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
    else:
        t0 = time.time()
        model = train_embedding_model(arch, ds, train_ids, val_ids, clipper, cfg, device=DEVICE, verbose=False)
        torch.save(model.state_dict(), path)
        print(f'  {config} {mech} fold {fold} seed {seed}: trained in {(time.time() - t0) / 60:.1f} min', flush=True)
    model.eval()
    return model


def build(config, mech, ds, fold, train_ids, val_ids):
    ids = set(train_ids)
    if mech in ('M1', 'M2'):
        feats = {pw: [ds.feature_vectors[i] for i in ds.by_password[pw]
                      if ds.samples[i].participant_id in ids] for pw in ds.password_ids}
        clipper = IQRClipper().fit(feats)
        matcher = e14.M1Manhattan() if mech == 'M1' else e14.M2ShallowML(seed=0)
        matcher.fit(ds, train_ids, clipper)
        return matcher, clipper
    clipper = SequenceClipper().fit([ds.raw_sequences[i][:, 0] for i in range(len(ds.samples))
                                     if ds.samples[i].participant_id in ids])
    members = []
    for seed in range(N_SEEDS):
        m = EmbeddingMatcher(f'{mech}_seed{seed}',
                             get_encoder(config, mech, ds, fold, seed, train_ids, val_ids, clipper),
                             clipper, device=DEVICE)
        m.precompute_all(ds)
        members.append(m)
    return EnsembleEmbeddingMatcher(mech, members), clipper


def forgery_scores(config, mech, matcher, clipper, ds, fold, train_ids, test_ids, meta, keys_by_pw):
    """The main analysis's forgeries, from the full training fold, scored by this matcher."""
    pop = {pw: population_profile(ds, train_ids, pw) for pw in ds.password_ids}
    horizons = {'full': per_password_tables(ds, test_ids, weeks=None),
                'early': per_password_tables(ds, test_ids, weeks=set(EARLY_WEEKS))}
    rows = []
    for pid in test_ids:
        for pw in ds.password_ids:
            keys = keys_by_pw[pw]
            if pw not in meta or pop.get(pw) is None or len(keys) < 3:
                continue
            fo = build_forgeries(keys, pop[pw], horizons, pid, pw)
            flat = [(k, i, d, iv) for k in KEEP for i, (d, iv) in enumerate(fo.get(k, []))]
            if not flat:
                continue
            if mech in ('M3', 'M4'):
                seqs = [to_raw_sequence(keys, d, iv) for _, _, d, iv in flat]
                per_model = [embed_sequences(m.model, m.clipper, seqs, DEVICE) for m in matcher.matchers]
            else:
                vecs = [to_feature_vector(keys, d, iv) for _, _, d, iv in flat]
                if mech == 'M1':
                    V = np.vstack([clipper.transform(v, pw) for v in vecs])
            sw = {w: ds.sessions_at_week(pid, pw, w) for w in range(1, 9)}
            for i in sorted(w for w, v in sw.items() if v):
                pool = ds.sessions_for(pid, pw, max_week=i)
                same = [x for x in pool if x in set(sw[i])]
                reserved = same[-1] if len(same) >= 2 else None
                cand = [x for x in pool if x != reserved]
                if not cand:
                    continue
                g = matcher.gallery(ds, clipper, cand[-K_ENROLLMENT:])
                if mech in ('M3', 'M4'):
                    sc = score_against_gallery(g, per_model)
                elif mech == 'M1':
                    sc = (-np.abs(V - g[0]) / g[1]).sum(1)
                else:
                    sc = score_vectors_m2(matcher, g, clipper, vecs, pw)
                rows += [(fold, pid, pw, i, k, t, float(s)) for (k, t, _, _), s in zip(flat, sc)]
    return pd.DataFrame(rows, columns=GALLERY + ['attack', 'variant', 'score'])


def run(configs, folds):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)
    base = load_dataset()
    meta = {r['password_id']: r for r in build_password_metadata()}
    keys_by_pw = {pw: canonical_keys(base, pw) for pw in base.password_ids}
    for config in configs:
        ds = base
        mechs = ('M2', 'M3', 'M4')
        for fold, train_ids, val_ids, test_ids in fold_splits(base.participant_ids):
            if folds is not None and fold not in folds:
                continue
            n = CONFIGS[config]
            # nested subsets: a fixed shuffle per fold, first n participants
            order = list(np.random.RandomState(1000 + fold).permutation(sorted(train_ids)))
            sub = sorted(int(x) for x in (order if n is None else order[:n]))
            assert not set(sub) & set(test_ids)
            for mech in mechs:
                tp = os.path.join(OUT, f'{config}_{mech}_fold{fold}_trials.parquet')
                fp = os.path.join(OUT, f'{config}_{mech}_fold{fold}_forg.parquet')
                if os.path.exists(tp) and os.path.exists(fp):
                    continue
                t0 = time.time()
                matcher, clipper = build(config, mech, ds, fold, sub, val_ids)
                t = trials_to_frame(generate_trials(ds, matcher, clipper, test_ids, meta, mech, fold,
                                                    'clipped', k_enrollment=K_ENROLLMENT))
                t = t[(t['role'] == 'genuine') | (t['imp_practice'] == 0) | (t['imp_week'] == 8)]
                f = forgery_scores(config, mech, matcher, clipper, ds, fold, train_ids, test_ids, meta, keys_by_pw)
                t.to_parquet(tp, index=False)
                f.to_parquet(fp, index=False)
                print(f'{config} {mech} fold {fold}: n={len(sub)} {len(t):,} trials, {len(f):,} forgeries '
                      f'[{(time.time() - t0) / 60:.1f} min]', flush=True)


def load(config, mech):
    if config == 'full':
        tn, fn = SOURCES[mech]
        rd = lambda d: pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(os.path.join(RESULT_DIR, d, '*.parquet')))],
                                 ignore_index=True)
        return rd(tn), (pd.read_parquet(os.path.join(RESULT_DIR, 'exp2_forgery_scores.parquet')) if fn is None else rd(fn))
    get = lambda k: sorted(glob.glob(os.path.join(OUT, f'{config}_{mech}_fold*_{k}.parquet')))
    if len(get('forg')) < 5:
        return None
    return tuple(pd.concat([pd.read_parquet(x) for x in get(k)], ignore_index=True) for k in ('trials', 'forg'))


def analyse():
    rows = []
    for config in ('size17', 'size34', 'full'):
        for mech in SOURCES:
            data = load(config, mech)
            if data is None:
                continue
            t, f = data
            for delta in (0, 7):
                g = t[(t['role'] == 'genuine') & (t['delta'] == delta)]
                gal = g[GALLERY].drop_duplicates()
                im = t[t['role'] == 'impostor'].merge(gal, on=GALLERY)
                fo = f.merge(gal, on=GALLERY)
                thr = lopo_thresholds(g, [0.05])[0.05]
                adv = {'A0': im[im['imp_practice'] == 0], 'A1': im[im['imp_week'] == 8],
                       **{v: fo[fo['attack'] == k] for k, v in KEEP.items()}}
                a1 = adv['A1']['score'].values
                eer, _ = compute_eer(np.r_[np.ones(len(g)), np.zeros(len(a1))], np.r_[g['score'].values, a1])
                for a, d in adv.items():
                    x = fmr(d, thr)
                    rows.append((config, mech, delta, a, x, -np.log2(x), eer))
    tab = pd.DataFrame(rows, columns=['config', 'mechanism', 'delta', 'adversary', 'fmr', 'bits', 'eer_A1'])
    tab.to_csv(os.path.join(RESULT_DIR, 'exp21_retrain.csv'), index=False)
    lines = []

    def emit(s=''):
        print(s)
        lines.append(str(s))

    emit('=' * 84)
    emit('EXPERIMENT 21: training size, 5% budget')
    emit('=' * 84)
    for delta in (0, 7):
        for col in ('bits', 'fmr'):
            emit(f'\n{col}, delta = {delta}')
            emit(tab[tab['delta'] == delta].pivot(index=['mechanism', 'config'], columns='adversary', values=col)
                 .to_string(float_format=lambda v: f'{v:.3f}'))
    emit('\nEER against a practised human, delta = 0')
    emit(tab[(tab['delta'] == 0) & (tab['adversary'] == 'A1')].pivot(index='mechanism', columns='config', values='eer_A1')
         .to_string(float_format=lambda v: f'{v:.3f}'))
    with open(os.path.join(RESULT_DIR, 'exp21_summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', default=['size17', 'size34'], choices=sorted(CONFIGS))
    ap.add_argument('--folds', type=int, nargs='*', default=None)
    ap.add_argument('--analyse', action='store_true')
    a = ap.parse_args()
    if a.analyse:
        analyse()
    else:
        run(a.configs, set(a.folds) if a.folds else None)
