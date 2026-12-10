"""Sensitivity analyses 1-11 for LAI-B v1.0 (no B6) + the 'v1.0 with B6' variant + lambda CV.

Weights re-estimated on scheme-1 imputations; C-index on scheme-2 test values.
Point estimates only — CIs are reported for the main model and for delta-C versus PhenoAge.
"""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P, validate as V
from build_dataset import egfr_ckdepi2021
import pyarrow.parquet as pq

SEED = 20261105
pos = lambda x: np.maximum(x, 0.0)
D = pd.read_pickle('lai_analytic.pkl')
FC = json.load(open('frozen_constants.json'))
MF = json.load(open('meta_final.json'))
LA, LB = MF['lambda_A'], MF['lambda_B']
FEAT_A = [f for f in P.FEAT_ALL if f != 'b6_low']
NUTR = ['vitd_low', 'b12_low', 'folate_low']

def prep(pfile):
    L = pq.read_table(pfile).to_pandas()
    L = L.drop(columns=[c for c in ('death_all','split','na_cumhaz') if c in L.columns])
    L = L.merge(D[['SEQN','cycle','t','death_all','death_cvd','w','wtsaf','strata','psu','split',
                   'grip_best','glucose_fast_mmol']].rename(columns={'glucose_fast_mmol':'gf_obs'}),
                on=['SEQN','cycle'], how='left')
    for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']:
        L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    L = pd.concat([L.reset_index(drop=True),
                   P.compute_penalties(L, FC['winsor'], FC['grip_ref']).reset_index(drop=True)], axis=1)
    L['wn'] = L['w'] / D['w'].mean()
    return L

TR, TE = prep('mice_long.parquet'), prep('mice_long_noout.parquet')
W = pd.read_csv('tables_en/Table_2_index_weights.csv')
ypu0 = dict(zip(W.feature, W.years_per_unit))

def fit_pool(L, feats, outcome, lam, rows=None, use_w=True, free_idx=()):
    d0 = L[L.split == 'train'] if rows is None else L[(L.split == 'train') & rows(L)]
    Q = []
    for imp, g in d0.groupby('.imp'):
        w = g.wn.values if use_w else np.ones(len(g))
        m = model.fit_gompertz(g[feats].values, g.age.values, g.male.values, g.t.values,
                               g[outcome].values, w, lam, free_idx=free_idx)
        Q.append(np.r_[m['gamma'], m['beta']])
    q = np.mean(Q, axis=0)
    return q[0], dict(zip(feats, q[1:]))

def score_C(L, ypu, rows=None):
    d = L[L.split == 'test'] if rows is None else L[(L.split == 'test') & rows(L)]
    raw = sum(d[f].values * ypu[f] for f in ypu)
    per = pd.DataFrame({'SEQN': d.SEQN, 'cycle': d.cycle, 'raw': raw}).groupby(
        ['SEQN','cycle'])['raw'].mean().reset_index()
    k = d.drop_duplicates(['SEQN','cycle'])[['SEQN','cycle','age','t','death_all','death_cvd']]
    per = per.merge(k, on=['SEQN','cycle']); sc = (per.age + per.raw).values
    return (V.cindex(per.t.values, per.death_all.values, sc),
            V.cindex(per.t.values, per.death_cvd.values, sc), len(per))

c0a, c0c, n0 = score_C(TE, ypu0)
res = [{'analysis': '0. main model (v1.0, no B6)', 'n_test': n0, 'C_all_cause': c0a, 'C_CVD': c0c,
        'C_base_same_subsample': np.nan, 'delta_C_all_cause': 0.0, 'delta_C_CVD': 0.0,
        'what_changed': '—'}]
print(f'base C={c0a:.4f}/{c0c:.4f}', flush=True)

def add(tag, ypu, note, rows=None):
    ca, cc, n = score_C(TE, ypu, rows=rows)
    ba, bc, _ = (c0a, c0c, n0) if rows is None else score_C(TE, ypu0, rows=rows)
    res.append({'analysis': tag, 'n_test': n, 'C_all_cause': ca, 'C_CVD': cc,
                'C_base_same_subsample': ba, 'delta_C_all_cause': ca - ba,
                'delta_C_CVD': cc - bc, 'what_changed': note})
    print(f'{tag}: C={ca:.4f}/{cc:.4f}', flush=True)
    pd.DataFrame(res).to_csv('tables_en/Table_4_sensitivity.csv', index=False, encoding='utf-8-sig')

# --- 1 без нутриентов
f1 = [f for f in FEAT_A if f not in NUTR]
g1, b1 = fit_pool(TR, f1, 'death_all', LA)
y1 = {k: v/g1 for k, v in b1.items()}; y1.update({k: ypu0[k] for k in ['hdl_low','tg_high','sbp_high','whtr_high','nonhdl_high']})
add('1. without nutrients', y1, f'excluded {", ".join(NUTR)}; gamma={g1:.5f}')
# --- 2 без внешнего веса
add('2. without the external non-HDL weight', {k: v for k, v in ypu0.items() if k != 'nonhdl_high'},
    'nonhdl_high removed from the index')
# --- 3 без смертей первых 2 лет
r3 = lambda L: ~((L.t < 2) & (L.death_all == 1))
g3, b3 = fit_pool(TR, FEAT_A, 'death_all', LA, rows=r3)
g3b, b3b = fit_pool(TR, P.FEAT_CVD + FEAT_A, 'death_cvd', LB, rows=r3)
y3 = {k: v/g3 for k, v in b3.items()}; y3.update({k: b3b[k]/g3b for k in P.FEAT_CVD}); y3['nonhdl_high'] = ypu0['nonhdl_high']
add('3. excluding deaths in the first 2 years', y3, f'gamma_all={g3:.5f}, gamma_cv={g3b:.5f}', rows=r3)
# --- 4 eGFR 60
for L in (TR, TE): L['egfr_low'] = pos(60 - L.egfr.clip(lower=FC['winsor']['egfr']['lo']))/10
g4, b4 = fit_pool(TR, FEAT_A, 'death_all', LA)
y4 = {k: v/g4 for k, v in b4.items()}; y4.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
add('4. eGFR threshold 60 instead of 90', y4, f'gamma={g4:.5f}')
for L in (TR, TE): L['egfr_low'] = pos(90 - L.egfr.clip(lower=FC['winsor']['egfr']['lo']))/10
# --- 5 хват EWGSOP2
r5 = lambda L: L.cycle.isin([2011, 2013]) & L.grip_best.notna()
for L in (TR, TE): L['grip_def_e'] = pos(np.where(L.male == 1, 27.0, 16.0) - L.grip_best)
f5 = [f if f != 'grip_def' else 'grip_def_e' for f in FEAT_A]
g5, b5 = fit_pool(TR, f5, 'death_all', LA, rows=r5)
y5 = {k: v/g5 for k, v in b5.items()}; y5.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
add('5. grip strength per EWGSOP2, no reward term', y5, f'2011–2014 only; gamma={g5:.5f}', rows=r5)
# --- 6 глюкоза натощак
r6 = lambda L: L.wtsaf.notna() & (L.wtsaf > 0) & L.gf_obs.notna()
for L in (TR, TE): L['gluc_high'] = pos(L.glucose_fast_mmol - 5.6)
g6, b6 = fit_pool(TR, FEAT_A + ['gluc_high'], 'death_all', LA, rows=r6)
y6 = {k: v/g6 for k, v in b6.items()}; y6.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
add('6. fasting glucose alongside HbA1c', y6, f'fasting subsample; gamma={g6:.5f}', rows=r6)
# --- 7 все на всех причинах
g7, b7 = fit_pool(TR, FEAT_A + P.FEAT_CVD, 'death_all', LA)
y7 = {k: v/g7 for k, v in b7.items()}; y7['nonhdl_high'] = ypu0['nonhdl_high']
add('7. all features trained on all-cause mortality', y7, f'model B not used; gamma={g7:.5f}')
# --- 8 полные случаи поблочно
obs = D.set_index(['SEQN','cycle'])
SRC = {'crp_high':'crp_mgl','egfr_low':'creat_mgdl','rdw_high':'rdw','alp_high':'alp','ggt_high':'ggt',
       'wbc_off':'wbc','lymph_low':'lymph_pct','albumin_low':'albumin_gl','hba1c_high':'hba1c',
       'grip_def':'grip','vitd_low':'vitd_ngml','b12_low':'b12','folate_low':'folate_ngml'}
n_glob = int(obs[list(set(SRC.values()))].notna().all(axis=1).sum())
cc = []
for pen, src in SRC.items():
    keys = set(obs.index[obs[src].notna()])
    rr = (lambda kk: (lambda L: pd.Series(list(zip(L.SEQN, L.cycle)), index=L.index).isin(kk)))(keys)
    gg, bb_ = fit_pool(TR, FEAT_A, 'death_all', LA, rows=rr)
    cc.append({'feature': pen, 'source_variable': src,
               'n_training_measured': int(rr(TR[TR.split == 'train']).sum())//20,
               'years_complete_cases': bb_[pen]/gg, 'years_main_model': ypu0[pen],
               'ratio': (bb_[pen]/gg)/ypu0[pen] if ypu0[pen] else np.nan})
    print(f'   8/{pen}: {bb_[pen]/gg:.2f} vs {ypu0[pen]:.2f}', flush=True)
pd.DataFrame(cc).to_csv('tables_en/Table_S3_complete_case_weights.csv', index=False, encoding='utf-8-sig')
res.append({'analysis': '8. complete cases only (block by block)', 'n_test': np.nan, 'C_all_cause': np.nan,
            'C_CVD': np.nan, 'C_base_same_subsample': np.nan, 'delta_C_all_cause': np.nan,
            'delta_C_CVD': np.nan,
            'what_changed': f'complete cases across all features: {n_glob}; per-feature weights in Table S3'})
# --- 9 без весов
g9, b9 = fit_pool(TR, FEAT_A, 'death_all', LA, use_w=False)
y9 = {k: v/g9 for k, v in b9.items()}; y9.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
add('9. without survey weights', y9, f'gamma={g9:.5f}')
# --- 10 временная валидация
g10, b10 = fit_pool(TR.assign(split=np.where(TR.cycle <= 2009, 'train', 'other')), FEAT_A, 'death_all', LA)
y10 = {k: v/g10 for k, v in b10.items()}; y10.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
ca, cc_, n = score_C(TE.assign(split=np.where(TE.cycle >= 2015, 'test', 'other')), y10)
res.append({'analysis': '10. temporal validation', 'n_test': n, 'C_all_cause': ca, 'C_CVD': cc_,
            'C_base_same_subsample': np.nan, 'delta_C_all_cause': np.nan, 'delta_C_CVD': np.nan,
            'what_changed': f'trained on 1999–2010, tested on 2015–2018; gamma={g10:.5f}'})
print(f'10: C={ca:.4f}/{cc_:.4f}', flush=True)
# --- 11 нутриенты сплайнами
def rcs(x, k):
    k = np.asarray(k, float); t1, tk1, tk = k[0], k[-2], k[-1]; out = [x]
    for j in range(len(k)-2):
        kj = k[j]
        out.append((pos(x-kj)**3 - pos(x-tk1)**3*(tk-kj)/(tk-tk1) + pos(x-tk)**3*(tk1-kj)/(tk-tk1))/(tk-t1)**2)
    return np.column_stack(out)
NS = {'vitd_low':'vitd_ngml','b12_low':'b12','folate_low':'folate_ngml'}
sc_, knots_all = [], {}
for pen, src in NS.items():
    kn = np.quantile(np.log(TR[src].values), [0.05,0.35,0.65,0.95]); knots_all[pen] = kn.tolist()
    for L in (TR, TE):
        B = rcs(np.log(L[src].values), kn)
        for j in range(B.shape[1]): L[f'{pen}_s{j}'] = B[:, j]
    sc_ += [f'{pen}_s{j}' for j in range(len(kn)-1)]
f11 = [f for f in FEAT_A if f not in NUTR] + sc_
free = tuple(range(len([f for f in FEAT_A if f not in NUTR]), len(f11)))
g11, b11 = fit_pool(TR, f11, 'death_all', LA, free_idx=free)
y11 = {k: v/g11 for k, v in b11.items()}; y11.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
add('11. nutrients as splines', y11, f'4 knots on the ln scale; gamma={g11:.5f}')
json.dump({'knots': knots_all, 'coefs': {k: float(v) for k, v in b11.items() if '_s' in k},
           'gamma': float(g11)}, open('splines_nutrients.json','w'), indent=1)
# --- 12 версия с B6
W0 = pd.read_csv('vesa_LAI_B.csv'); yb6 = dict(zip(W0['признак'], W0['лет_на_единицу']))
add('12. v1.0 with vitamin B6 (previous version)', yb6, 'b6_low retained; weights from the B6 model')

# --- кросс-валидация lambda для финальной модели
tr = TR[TR.split == 'train']
LAMS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]; cv = np.zeros(len(LAMS))
for imp in range(1, 6):
    g = tr[tr['.imp'] == imp]
    strat = (g.cycle.astype(str) + '_' + g.death_all.astype(int).astype(str)).values
    _, curve = model.cv_lambda(g[FEAT_A].values, g.age.values, g.male.values, g.t.values,
                               g.death_all.values, g.wn.values, LAMS, strat, seed=SEED)
    cv += np.array([c[1] for c in curve])
pd.DataFrame({'lambda': LAMS, 'cv_loglik': cv/5}).to_csv(
    'tables_en/Table_S12_lambda_cv.csv', index=False, encoding='utf-8-sig')
print('lambda CV:', dict(zip(LAMS, (cv/5).round(1))), flush=True)
print(pd.DataFrame(res).round(4).to_string(index=False))
