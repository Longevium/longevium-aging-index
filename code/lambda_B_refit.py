"""Refit model B with the CV-selected lambda_B = 0.3 and compare with the 1.0 actually used."""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P, validate as V
from build_dataset import egfr_ckdepi2021
import pyarrow.parquet as pq
import warnings; warnings.filterwarnings('ignore')

D  = pd.read_pickle('lai_analytic.pkl'); FC = json.load(open('frozen_constants.json'))
MF = json.load(open('meta_final.json'))
FEAT_A = [f for f in P.FEAT_ALL if f != 'b6_low']; FEAT_B = P.FEAT_CVD + FEAT_A
W0 = pd.read_csv('tables_en/Table_2_index_weights.csv'); ypu0 = dict(zip(W0.feature, W0.years_per_unit))

def prep(pfile):
    L = pq.read_table(pfile).to_pandas()
    L = L.drop(columns=[c for c in ('death_all','split','na_cumhaz') if c in L.columns])
    L = L.merge(D[['SEQN','cycle','t','death_all','death_cvd','w','split']], on=['SEQN','cycle'], how='left')
    for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']: L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    L = pd.concat([L.reset_index(drop=True),
                   P.compute_penalties(L, FC['winsor'], FC['grip_ref']).reset_index(drop=True)], axis=1)
    L['wn'] = L['w'] / D['w'].mean(); return L

TR, TE = prep('mice_long.parquet'), prep('mice_long_noout.parquet')
def fit_pool(L, feats, outcome, lam):
    d0 = L[L.split == 'train']; Q = []
    for _, g in d0.groupby('.imp'):
        m = model.fit_gompertz(g[feats].values, g.age.values, g.male.values, g.t.values,
                               g[outcome].values, g.wn.values, lam)
        Q.append(np.r_[m['gamma'], m['beta']])
    q = np.mean(Q, axis=0); return q[0], dict(zip(feats, q[1:]))

def score_C(L, ypu):
    d = L[L.split == 'test']
    raw = sum(d[f].values * ypu[f] for f in ypu)
    per = pd.DataFrame({'SEQN': d.SEQN, 'cycle': d.cycle, 'raw': raw}).groupby(['SEQN','cycle'])['raw'].mean().reset_index()
    k = d.drop_duplicates(['SEQN','cycle'])[['SEQN','cycle','age','t','death_all','death_cvd']]
    per = per.merge(k, on=['SEQN','cycle']); sc = (per.age + per.raw).values
    return V.cindex(per.t.values, per.death_all.values, sc), V.cindex(per.t.values, per.death_cvd.values, sc)

g03, b03 = fit_pool(TR, FEAT_B, 'death_cvd', 0.3)
y03 = dict(ypu0); y03.update({k: b03[k]/g03 for k in P.FEAT_CVD})
ca, cc = score_C(TE, y03); ba, bc = score_C(TE, ypu0)
rows = [{'feature': k, 'years_lambda_1.0_used': round(ypu0[k], 4),
         'years_lambda_0.3_CV': round(b03[k]/g03, 4),
         'difference': round(b03[k]/g03 - ypu0[k], 4)} for k in P.FEAT_CVD]
cmpB = pd.DataFrame(rows); cmpB.to_csv('tables_en/Table_S18_lambda_B_check.csv', index=False)
print(cmpB.to_string(index=False), flush=True)
print(f'gamma_cv: used(1.0)={MF["gamma_cv"]:.5f}  CV(0.3)={g03:.5f}', flush=True)
print(f'C all-cause {ba:.4f} -> {ca:.4f} ; C CVD {bc:.4f} -> {cc:.4f}', flush=True)
json.dump({'gamma_cv_lambda03': g03, 'C_all_03': ca, 'C_cvd_03': cc,
           'C_all_10': ba, 'C_cvd_10': bc}, open('lambda_B_refit.json','w'), indent=1)
print('DONE', flush=True)
