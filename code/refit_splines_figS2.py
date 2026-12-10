"""Regenerate splines_nutrients.json (sensitivity row 11) for Figure S2."""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P
from build_dataset import egfr_ckdepi2021
import pyarrow.parquet as pq
import warnings; warnings.filterwarnings('ignore')
pos = lambda x: np.maximum(x, 0.0)
D = pd.read_parquet('lai_analytic.parquet')
FC = json.load(open('frozen_constants.json')); MF = json.load(open('meta_final.json'))
LA = MF['lambda_A']; FEAT_A = [f for f in P.FEAT_ALL if f != 'b6_low']
NUTR = ['vitd_low', 'b12_low', 'folate_low']
L = pq.read_table('mice_long.parquet').to_pandas()
L = L.drop(columns=[c for c in ('death_all','split','na_cumhaz') if c in L.columns])
L = L.merge(D[['SEQN','cycle','t','death_all','w','strata','psu','split']], on=['SEQN','cycle'], how='left')
for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']: L[v] = np.exp(L[f'log_{v}'])
L['nonhdl'] = L.tc - L.hdl
L['egfr'] = egfr_ckdepi2021(L.creat_mgdl.values, L.age.values, L.male.values == 0)
L = pd.concat([L.reset_index(drop=True), P.compute_penalties(L, FC['winsor'], FC['grip_ref']).reset_index(drop=True)], axis=1)
L['wn'] = L.w / D.w.mean()
TR = L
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
    B = rcs(np.log(TR[src].values), kn)
    for j in range(B.shape[1]): TR[f'{pen}_s{j}'] = B[:, j]
    sc_ += [f'{pen}_s{j}' for j in range(len(kn)-1)]
f11 = [f for f in FEAT_A if f not in NUTR] + sc_
free = tuple(range(len([f for f in FEAT_A if f not in NUTR]), len(f11)))
d0 = TR[TR.split == 'train']
Q = [np.r_[(m := model.fit_gompertz(g[f11].values, g.age.values, g.male.values, g.t.values,
            g.death_all.values, g.wn.values, LA, free_idx=free, maxiter=5000))['gamma'], m['beta']]
     for _, g in d0.groupby('.imp')]
q = np.mean(Q, axis=0); g11 = q[0]; b11 = dict(zip(f11, q[1:]))
json.dump({'knots': knots_all, 'coefs': {k: float(v) for k, v in b11.items() if '_s' in k},
           'gamma': float(g11)}, open('splines_nutrients.json','w'), indent=1)
print('gamma=%.5f' % g11, flush=True); print('splines written', flush=True)
