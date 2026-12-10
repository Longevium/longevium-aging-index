"""Sensitivity row 13: winsorisation exactly as written in the protocol.

Protocol text: "Before transformation, winsorise outliers at the 99.5th percentile
(for two-sided features, 0.5 and 99.5)."  The implementation additionally clipped the
LOWER tail at the 0.5th percentile for the seven one-sided features that penalise a low
value.  Here that lower clip is removed and replaced by the upper clip the protocol names.
Main model is untouched; this row only shows whether the deviation changes conclusions.
"""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P, validate as V
from build_dataset import egfr_ckdepi2021
import pyarrow.parquet as pq

pos = lambda x: np.maximum(x, 0.0)
D  = pd.read_pickle('lai_analytic.pkl')
FC = json.load(open('frozen_constants.json'))
MF = json.load(open('meta_final.json'))
LA, LB = MF['lambda_A'], MF['lambda_B']
FEAT_A = [f for f in P.FEAT_ALL if f != 'b6_low']

LOW_PEN = ['egfr', 'lymph_pct', 'albumin_gl', 'hdl', 'vitd_ngml', 'b12', 'folate_ngml']
AFFECTED = ['egfr_low', 'lymph_low', 'albumin_low', 'hdl_low', 'vitd_low', 'b12_low', 'folate_low']

# literal-protocol winsor: one-sided -> upper clip at 99.5 only; two-sided -> 0.5 and 99.5
WZ = json.loads(json.dumps(FC['winsor']))
for v in LOW_PEN:
    WZ[v] = {'lo': None, 'hi': float(D[v].dropna().quantile(0.995))}
json.dump({'winsor_literal': WZ}, open('winsor_literal.json', 'w'), indent=1)
print('literal bounds:', {v: round(WZ[v]['hi'], 3) for v in LOW_PEN}, flush=True)

def prep(pfile, winsor):
    L = pq.read_table(pfile).to_pandas()
    L = L.drop(columns=[c for c in ('death_all','split','na_cumhaz') if c in L.columns])
    L = L.merge(D[['SEQN','cycle','t','death_all','death_cvd','w','strata','psu','split']],
                on=['SEQN','cycle'], how='left')
    for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']:
        L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    F = P.compute_penalties(L, winsor, FC['grip_ref']).reset_index(drop=True)
    L = pd.concat([L.reset_index(drop=True), F], axis=1)
    L['wn'] = L['w'] / D['w'].mean()
    return L

def fit_pool(L, feats, outcome, lam):
    Q = []
    for imp, g in L[L.split == 'train'].groupby('.imp'):
        m = model.fit_gompertz(g[feats].values, g.age.values, g.male.values, g.t.values,
                               g[outcome].values, g.wn.values, lam)
        Q.append(np.r_[m['gamma'], m['beta']])
    q = np.mean(Q, axis=0)
    return q[0], dict(zip(feats, q[1:]))

def score_C(L, ypu):
    d = L[L.split == 'test']
    raw = sum(d[f].values * ypu[f] for f in ypu)
    per = pd.DataFrame({'SEQN': d.SEQN, 'cycle': d.cycle, 'raw': raw}).groupby(
        ['SEQN','cycle'])['raw'].mean().reset_index()
    k = d.drop_duplicates(['SEQN','cycle'])[['SEQN','cycle','age','t','death_all','death_cvd']]
    per = per.merge(k, on=['SEQN','cycle']); sc = (per.age + per.raw).values
    return (V.cindex(per.t.values, per.death_all.values, sc),
            V.cindex(per.t.values, per.death_cvd.values, sc), len(per))

W0 = pd.read_csv('tables_en/Table_2_index_weights.csv')
ypu0 = dict(zip(W0.feature, W0.years_per_unit))

TRl, TEl = prep('mice_long.parquet', WZ), prep('mice_long_noout.parquet', WZ)
print('prepared', TRl.shape, TEl.shape, flush=True)
gA, bA = fit_pool(TRl, FEAT_A, 'death_all', LA)
print(f'model A gamma={gA:.5f}', flush=True)
gB, bB = fit_pool(TRl, P.FEAT_CVD + FEAT_A, 'death_cvd', LB)
print(f'model B gamma={gB:.5f}', flush=True)

y13 = {k: v/gA for k, v in bA.items()}
y13.update({k: bB[k]/gB for k in P.FEAT_CVD})
y13['nonhdl_high'] = ypu0['nonhdl_high']

ca, cc, n = score_C(TEl, y13)
# base C on the identical test subsample, main-model penalties
TEm = prep('mice_long_noout.parquet', FC['winsor'])
b_a, b_c, nb = score_C(TEm, ypu0)
print(f'row13 C={ca:.4f}/{cc:.4f}  base={b_a:.4f}/{b_c:.4f}  n={n}/{nb}', flush=True)

cap = {'folate_low': np.log(4.0), 'b12_low': np.log(180.0), 'vitd_low': np.log(20.0)}
cmp_rows = []
for f in AFFECTED:
    src = LOW_PEN[AFFECTED.index(f)]
    cmp_rows.append({'feature': f, 'source_variable': src,
                     'years_main_model': round(ypu0[f], 4),
                     'years_protocol_literal': round(y13[f], 4),
                     'ratio': round(y13[f]/ypu0[f], 3) if ypu0[f] else np.nan,
                     'max_years_main_model': round(
                         (cap[f]-np.log(FC['winsor'][src]['lo']))*ypu0[f], 4) if f in cap else np.nan})
CMP = pd.DataFrame(cmp_rows)
CMP.to_csv('tables_en/Table_S15_protocol_literal_winsor.csv', index=False)
print(CMP.to_string(index=False), flush=True)

T4 = pd.read_csv('tables_en/Table_4_sensitivity.csv')
T4 = T4[~T4.analysis.str.startswith('13.')]
T4 = pd.concat([T4, pd.DataFrame([{
    'analysis': '13. winsorisation exactly as written in the protocol',
    'n_test': n, 'C_all_cause': ca, 'C_CVD': cc, 'C_base_same_subsample': b_a,
    'delta_C_all_cause': ca - b_a, 'delta_C_CVD': cc - b_c,
    'what_changed': ('no lower clip on the seven one-sided low-value features; '
                     f'upper clip at the 99.5th pct instead; gamma_all={gA:.5f}, gamma_cv={gB:.5f}')}])],
    ignore_index=True)
T4.to_csv('tables_en/Table_4_sensitivity.csv', index=False)
json.dump({'C_all_cause': ca, 'C_CVD': cc, 'C_base_all': b_a, 'C_base_cvd': b_c,
           'n_test': int(n), 'gamma_all': gA, 'gamma_cv': gB,
           'weights': {k: y13[k] for k in y13}},
          open('row13_meta.json', 'w'), indent=1)
print('DONE', flush=True)
