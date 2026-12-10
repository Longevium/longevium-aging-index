"""v1.4, both computations.

(1) Within-imputation delta C for the PhenoAge-comparison subsample (n = 8,594):
    C of LAI age and of PhenoAge inside each of the 20 scheme-2 imputations, their
    difference, the summary over imputations, and the averaged-index values for
    comparison. Written as Table S34.

(2) LAI+ against LAI (Table 5): the published likelihood-ratio test was computed on
    the imputation-averaged index (laib_plus_final.py line 62 averages the per-person
    raw score over the 20 imputations before calling V.lrt_added_value). It is
    recomputed here by D3 (Meng-Rubin), with the Rubin-Wald test as a cross-check.
    The C-indices and delta C stay on the averaged index, as agreed.

Outputs: posthoc/within_imputation_delta_c.csv, posthoc/lai_plus_d3.csv
"""
import os, sys, json
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from lifelines import CoxPHFitter
from scipy.stats import f as fdist, norm
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import model as M
import penalties as P
import validate as V
from build_dataset import egfr_ckdepi2021
from ph5_d3_lrt import cox_loglik_efron

SEED = 20261105
OUTC = [('death_all', 'all-cause'), ('death_cvd', 'CVD')]
MARGIN = -0.02

# ===================================================================== (1)
IMP = pd.read_parquet(os.path.join(ROOT, 'scores_imp.parquet'))
AVG = pd.read_parquet(os.path.join(ROOT, 'scores_avg.parquet'))

rows = []
for oc, lab in OUTC:
    per = []
    for im, g in IMP.groupby('.imp'):
        cl = V.cindex(g.t.values, g[oc].values, g.LAI_age.values)
        cp = V.cindex(g.t.values, g[oc].values, g.phenoage.values)
        per.append((int(im), cl, cp, cl - cp))
    for im, cl, cp, d in per:
        rows.append({'outcome': lab, 'scale': f'imputation {im}', 'imputation': im,
                     'C_LAI_age': cl, 'C_PhenoAge': cp, 'delta_C': d,
                     'below_margin_minus_0.02': bool(d < MARGIN)})
    d = np.array([r[3] for r in per])
    cl = np.array([r[1] for r in per]); cp = np.array([r[2] for r in per])
    for nm, f in [('mean over 20 imputations', np.mean),
                  ('minimum over imputations', np.min),
                  ('maximum over imputations', np.max),
                  ('SD over imputations', lambda x: np.std(x, ddof=1))]:
        rows.append({'outcome': lab, 'scale': nm, 'imputation': np.nan,
                     'C_LAI_age': float(f(cl)), 'C_PhenoAge': float(f(cp)),
                     'delta_C': float(f(d)), 'below_margin_minus_0.02': ''})
    rows.append({'outcome': lab, 'scale': 'imputations with delta C < -0.02',
                 'imputation': np.nan, 'C_LAI_age': np.nan, 'C_PhenoAge': np.nan,
                 'delta_C': int((d < MARGIN).sum()), 'below_margin_minus_0.02': 'count out of 20'})
    acl = V.cindex(AVG.t.values, AVG[oc].values, AVG.LAI_age.values)
    acp = V.cindex(AVG.t.values, AVG[oc].values, AVG.phenoage.values)
    rows.append({'outcome': lab, 'scale': 'imputation-averaged index (Table 3b)',
                 'imputation': np.nan, 'C_LAI_age': acl, 'C_PhenoAge': acp,
                 'delta_C': acl - acp, 'below_margin_minus_0.02': bool(acl - acp < MARGIN)})

S34 = pd.DataFrame(rows)
S34['n'] = len(AVG)
S34['non_inferiority_margin'] = MARGIN
S34['note'] = ('Supplementary, within-imputation delta C; the agreed rule keeps the '
               'C-index on the imputation-averaged index, so Table 3b is unchanged')
S34.to_csv(os.path.join(ROOT, 'within_imputation_delta_c.csv'), index=False)

# ===================================================================== (2)
D = pq.read_table(os.path.join(ROOT, 'lai_analytic.parquet')).to_pandas()
FC = json.load(open(os.path.join(HERE, 'frozen_constants.json')))
ypu0 = {f['name']: f['years_per_unit']
        for f in json.load(open(os.path.join(ROOT, 'calculator',
                                             'LAI_v1.0_weights.json')))['features']}
s9 = pd.read_csv(os.path.join(ROOT, 'tables_en', 'Table_S9_LAI_plus_weights.csv'))
ypuP = dict(zip(s9.feature, s9.years_per_unit))
pos = lambda x: np.maximum(x, 0)

L = pq.read_table(os.path.join(ROOT, 'mice_long_noout.parquet')).to_pandas()
L = L.drop(columns=[c for c in ('death_all', 'split', 'na_cumhaz') if c in L.columns])
L = L.merge(D[['SEQN', 'cycle', 't', 'death_all', 'death_cvd', 'w', 'strata', 'psu', 'split']],
            on=['SEQN', 'cycle'], how='left')
for v in ['crp_mgl', 'ggt', 'tg', 'vitd_ngml', 'b12', 'folate_ngml', 'plp']:
    L[v] = np.exp(L[f'log_{v}'])
L['nonhdl'] = L['tc'] - L['hdl']
L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
L = pd.concat([L.reset_index(drop=True),
               P.compute_penalties(L, FC['winsor'], FC['grip_ref']).reset_index(drop=True)], axis=1)
L['phq9_high'] = pos(L.phq9 - 4) / 5
L['sleep_off'] = pos(7 - L.sleep_h) + pos(L.sleep_h - 9)

obs = D.set_index(['SEQN', 'cycle'])[['phq9', 'sleep_h']].notna().all(axis=1)
obs_key = set(obs.index[obs])
keep = (L.split == 'test') & (L.cycle >= 2005) & \
    pd.Series(list(zip(L.SEQN, L.cycle)), index=L.index).isin(obs_key)
G = L[keep].copy()
G['raw_base'] = sum(G[f].values * ypu0[f] for f in ypu0)
G['raw_plus'] = sum(G[f].values * ypuP[f] for f in ypuP)
n_people = G.drop_duplicates(['SEQN', 'cycle']).shape[0]

OLD = pd.read_csv(os.path.join(ROOT, 'tables_en', 'Table_5_LAI_plus.csv'))

# reproduction check: the published LRT must come back exactly when the index is
# averaged over imputations first, the way laib_plus_final.py did it
PER = G.groupby(['SEQN', 'cycle']).agg(
    raw_base=('raw_base', 'mean'), raw_plus=('raw_plus', 'mean'),
    age=('age', 'first'), male=('male', 'first'), t=('t', 'first'),
    death_all=('death_all', 'first'), death_cvd=('death_cvd', 'first')).reset_index()
REPRO = {}
for oc, lab in OUTC:
    st, p_, _, _ = V.lrt_added_value(PER.t.values, PER[oc].values, PER.age.values,
                                     PER.male.values, PER.raw_base.values, PER.raw_plus.values)
    pub = OLD[OLD.outcome == lab].iloc[0].LRT_chi2
    REPRO[lab] = (st, p_, st - pub)
    print(f'repro check {lab}: published {pub:.6f}, reproduced on averaged index '
          f'{st:.6f}, diff {st - pub:+.2e}', flush=True)
    assert abs(st - pub) < 1e-4, 'averaged-scale LRT does not reproduce Table 5'
BASE, FULL = ['age', 'male', 'raw_base'], ['age', 'male', 'raw_base', 'raw_plus']
out = []
for oc, lab in OUTC:
    imps = sorted(G['.imp'].unique()); Mn = len(imps)
    b1, b0, l1, l0, cf, vf, data = [], [], [], [], [], [], {}
    for im in imps:
        g = G[G['.imp'] == im]
        data[im] = (g.t.values, g[oc].values, g[FULL].values, g[BASE].values)
        d = pd.DataFrame({'t': g.t.values, 'e': g[oc].values})
        for c in FULL:
            d[c] = g[c].values
        c1 = CoxPHFitter().fit(d, 't', 'e')
        c0 = CoxPHFitter().fit(d[['t', 'e'] + BASE], 't', 'e')
        b1.append(c1.params_[FULL].values); b0.append(c0.params_[BASE].values)
        l1.append(c1.log_likelihood_); l0.append(c0.log_likelihood_)
        s = c1.summary.loc['raw_plus']
        cf.append(float(s['coef'])); vf.append(float(s['se(coef)']) ** 2)
    bar1 = np.array(b1).mean(axis=0); bar0 = np.array(b0).mean(axis=0)
    d_bar = np.mean([2 * (l1[i] - l0[i]) for i in range(Mn)])
    d_til = np.mean([2 * (cox_loglik_efron(*data[im][:3], bar1)
                          - cox_loglik_efron(data[im][0], data[im][1], data[im][3], bar0))
                     for im in imps])
    k = 1
    r_raw = ((Mn + 1) / (k * (Mn - 1))) * (d_bar - d_til)
    r_L = max(r_raw, 0.0)
    D3 = d_til / (k * (1 + r_L))
    a = k * (Mn - 1)
    nu = 4 + (a - 4) * (1 + (1 - 2 / a) / r_L) ** 2 if (a > 4 and r_L > 0) else np.inf
    p3 = float(fdist.sf(D3, k, nu))
    q, T, fmi = M.rubin(np.array(cf)[:, None], np.array(vf)[:, None])
    q, se, fmi = float(q[0]), float(np.sqrt(T[0])), float(fmi[0])
    o = OLD[OLD.outcome == lab].iloc[0]
    out.append({'outcome': lab, 'n': n_people,
                'test': 'LAI+ raw index added to age + sex + LAI raw index',
                'old_method': 'single LRT on the imputation-averaged index',
                'old_LRT_chi2': o.LRT_chi2, 'old_p_value': o.p_value,
                'new_method': 'D3 (Meng-Rubin) pooled likelihood-ratio test',
                'D3_statistic': D3, 'df1': k, 'df2': nu, 'new_p_value': p3,
                'd_bar': d_bar, 'd_tilde': d_til, 'r_L_raw': r_raw, 'r_L_used': r_L,
                'Wald_chi2_cross_check': (q / se) ** 2,
                'Wald_p_value_cross_check': float(2 * norm.sf(abs(q / se))),
                'FMI_LAI_plus_coef': fmi, 'imputations': Mn,
                'C_LAI_plus': o.C_LAI_plus, 'C_LAI': o.C_LAI, 'delta_C': o.delta_C,
                'C_note': 'C and delta C unchanged, computed on the imputation-averaged index'})

LP = pd.DataFrame(out)
LP.to_csv(os.path.join(ROOT, 'lai_plus_d3.csv'), index=False)

print('LAI+ comparison sample n =', n_people, '(published 7,761)')
print(LP[['outcome', 'old_LRT_chi2', 'old_p_value', 'D3_statistic', 'df2',
          'new_p_value', 'Wald_chi2_cross_check', 'FMI_LAI_plus_coef']].to_string(index=False))
print()
print(S34[S34.scale.str.startswith(('mean', 'minimum', 'maximum', 'imputations with',
                                    'imputation-averaged'))]
      [['outcome', 'scale', 'C_LAI_age', 'C_PhenoAge', 'delta_C']].round(5).to_string(index=False))
