"""
Experiment 19 (R2 revision): operating points, the genuine-acceptance reference
and the spread across victims.

Round 2 of the review asked for three things, all answered from stored scores.

Part A (point 1). The paper reports false non-match budgets of 1, 2 and 5%.
  Here attack success, bits and three-attempt success are reported from 1 to 25%.
Part B (point 2). A forgery indistinguishable from the genuine user is accepted
  as often as the genuine user, so -log2(FMR) has a reference value of
  -log2(1 - FNMR). It is not a strict bound, because a forgery can sit closer to
  the template than the user does. Achieved genuine acceptance is reported
  beside attack success.
Part C (point 3). Attack success per victim: quartiles, extremes, the share of
  victims below 50% and above 95%, and how far A1 and A4 single out the same
  victims.

Thresholds are the paper's: leave-one-participant-out within fold, per gap.
"""
import glob
import os
from math import comb

import numpy as np
import pandas as pd

from lopo import lopo_thresholds

RESULT_DIR = os.environ.get('KD_ADVERSARY_RESULT_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'))
GALLERY = ['fold', 'participant_id', 'password_id', 'enrol_week']
BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]
DELTAS = (0, 7)
N_RETRY = 3
HUMAN_WEEKS = (6, 7, 8)
SOURCES = {'M1': ('exp1_trials', None),
           'M2': ('exp3_trials_M2_ShallowML', 'exp3_forgeries_M2_ShallowML'),
           'M3': ('exp3_trials_M3_TypeNet', 'exp3_forgeries_M3_TypeNet'),
           'M4': ('exp3_trials_M4_TypeFormer', 'exp3_forgeries_M4_TypeFormer')}
FORGED = {'A2': 'A2_sampled', 'A3 2-week': 'A4_global_sampled_early',
          'A4 2-week': 'A4_keyed_sampled_early', 'A4 full': 'A4_keyed_sampled_full'}


def read_dir(name):
    files = sorted(glob.glob(os.path.join(RESULT_DIR, name, '*.parquet')))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def threshold_column(df, thr):
    return np.array([thr.get(k, np.nan) for k in zip(df['fold'], df['participant_id'])])


def best_of(k, n, q=N_RETRY):
    """Probability that at least one of q draws from n attempts, k accepted, is accepted."""
    return 1.0 if n - k < q else 1.0 - comb(n - k, q) / comb(n, q)


def unit_success(d, keys):
    g = d.groupby(keys)['hit'].agg(['sum', 'size'])
    g = g[g['size'] >= N_RETRY]
    p = {(k, n): best_of(int(k), int(n)) for k, n in set(map(tuple, g.values))}
    return pd.Series([p[tuple(v)] for v in g.values], index=g.index)


def load(mech):
    trials, forg = SOURCES[mech]
    t = read_dir(trials)
    f = (pd.read_parquet(os.path.join(RESULT_DIR, 'exp2_forgery_scores.parquet'))
         if forg is None else read_dir(forg))
    return t[t['role'] == 'genuine'], t[t['role'] == 'impostor'], f


def main():
    rows, victims = [], []
    for mech in SOURCES:
        gen, imp, forg = load(mech)
        for delta in DELTAS:
            g = gen[gen['delta'] == delta]
            galleries = g[GALLERY].drop_duplicates()
            im, fo = imp.merge(galleries, on=GALLERY), forg.merge(galleries, on=GALLERY)
            adv = {'A0': im[im['imp_practice'] == 0], 'A1': im[im['imp_week'] == 8],
                   **{k: fo[fo['attack'] == v] for k, v in FORGED.items()}}
            retry = {'A1': im[im['imp_week'].isin(HUMAN_WEEKS)],
                     **{k: adv[k] for k in FORGED}}
            thr = lopo_thresholds(g, BUDGETS)
            for b in BUDGETS:
                tg = threshold_column(g, thr[b])
                ok = ~np.isnan(tg)
                accept = float((g['score'].values[ok] >= tg[ok]).mean())
                gv = pd.Series(g['score'].values[ok] >= tg[ok]).groupby(g['participant_id'].values[ok]).mean()
                for name, d in adv.items():
                    t = threshold_column(d, thr[b])
                    ok = ~np.isnan(t)
                    hit = d['score'].values[ok] >= t[ok]
                    fmr = float(hit.mean())
                    row = {'mechanism': mech, 'delta': delta, 'budget': b, 'adversary': name,
                           'fmr': fmr, 'bits': -np.log2(fmr), 'genuine_accept': accept,
                           'reference_bits': -np.log2(accept), 'fmr_over_genuine': fmr / accept}
                    if name in retry:
                        r = retry[name]
                        tr = threshold_column(r, thr[b])
                        r = r[~np.isnan(tr)].assign(hit=lambda x: x['score'].values >= tr[~np.isnan(tr)])
                        u = unit_success(r, GALLERY + (['imp_participant_id'] if name == 'A1' else []))
                        row['three_attempts'] = float(u.mean())
                        if b == 0.05:
                            pv3 = u.groupby('participant_id').mean()
                    if b == 0.05:
                        v = pd.Series(hit).groupby(d['participant_id'].values[ok]).mean()
                        out = pd.DataFrame({'mechanism': mech, 'delta': delta, 'adversary': name,
                                            'participant_id': v.index, 'success': v.values,
                                            'genuine_accept': gv.reindex(v.index).values})
                        if name in retry:
                            out['three_attempts'] = pv3.reindex(v.index).values
                        victims.append(out)
                    rows.append(row)
        print(mech, 'done', flush=True)
    tab, vic = pd.DataFrame(rows), pd.concat(victims, ignore_index=True)
    tab.to_csv(os.path.join(RESULT_DIR, 'exp19_operating_points.csv'), index=False)
    vic.to_csv(os.path.join(RESULT_DIR, 'exp19_victims.csv'), index=False)

    lines = []

    def emit(s=''):
        print(s)
        lines.append(str(s))

    fmt = lambda v: f'{v:.3f}'
    emit('=' * 84)
    emit('EXPERIMENT 19: operating points, reference value and victim spread')
    emit('=' * 84)
    for delta in DELTAS:
        for col in ('bits', 'fmr', 'three_attempts'):
            emit(f'\nA. {col}, delta = {delta}, by false non-match budget')
            emit(tab[tab['delta'] == delta].pivot_table(index=['adversary', 'budget'], columns='mechanism',
                                                        values=col).to_string(float_format=fmt))
    emit('\nB. Genuine acceptance and A4 (2-week), 5% budget. A ratio above 1 means the forgery is')
    emit('   accepted more often than the genuine user, so the reference value is not a bound.')
    b = tab[(tab['budget'] == 0.05) & tab['adversary'].isin(['A1', 'A4 2-week', 'A4 full'])]
    emit(b[['mechanism', 'delta', 'adversary', 'fmr', 'genuine_accept', 'fmr_over_genuine', 'bits',
            'reference_bits']].to_string(index=False, float_format=fmt))
    emit('\nC. Success per victim, 5% budget, delta = 0')
    s = vic[vic['delta'] == 0].groupby(['mechanism', 'adversary'])['success']
    q = s.quantile([0, .1, .25, .5, .75, .9, 1]).unstack()
    q['below_50'] = s.apply(lambda x: (x < .5).mean())
    q['above_95'] = s.apply(lambda x: (x > .95).mean())
    emit(q.to_string(float_format=fmt))
    emit('\n   three attempts per victim')
    s3 = vic[(vic['delta'] == 0) & vic['three_attempts'].notna()].groupby(['mechanism', 'adversary'])['three_attempts']
    emit(s3.quantile([0, .1, .25, .5, .75, .9, 1]).unstack().to_string(float_format=fmt))
    emit('\n   Spearman correlation across victims, delta = 0')
    for mech, d in vic[vic['delta'] == 0].groupby('mechanism'):
        p = d.pivot(index='participant_id', columns='adversary', values='success')
        ga = d.drop_duplicates('participant_id').set_index('participant_id')['genuine_accept']
        emit(f'   {mech}: A1 with A4 2-week {p["A1"].corr(p["A4 2-week"], method="spearman"):+.2f}; '
             f'A2 with A4 2-week {p["A2"].corr(p["A4 2-week"], method="spearman"):+.2f}; '
             f'genuine acceptance with A4 2-week {ga.corr(p["A4 2-week"], method="spearman"):+.2f}')
    emit('   A4 2-week between mechanisms')
    p = vic[(vic['delta'] == 0) & (vic['adversary'] == 'A4 2-week')].pivot(
        index='participant_id', columns='mechanism', values='success')
    emit(p.corr(method='spearman').to_string(float_format=lambda v: f'{v:+.2f}'))
    with open(os.path.join(RESULT_DIR, 'exp19_summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
