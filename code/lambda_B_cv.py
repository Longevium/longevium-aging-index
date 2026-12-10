"""Re-confirm lambda_B by cross-validation on the final (no-B6) feature set, as was done for lambda_A."""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P
from build_dataset import egfr_ckdepi2021
import pyarrow.parquet as pq
import warnings; warnings.filterwarnings('ignore')

SEED, CV_IMPS = 20261105, 5
LAMS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
D  = pd.read_pickle('lai_analytic.pkl')
FC = json.load(open('frozen_constants.json'))
FEAT_A = [f for f in P.FEAT_ALL if f != 'b6_low']
FEAT_B = P.FEAT_CVD + FEAT_A          # model B: CVD features + the all-cause block

L = pq.read_table('mice_long.parquet').to_pandas()
L = L.drop(columns=[c for c in ('death_all','split','na_cumhaz') if c in L.columns])
L = L.merge(D[['SEQN','cycle','t','death_all','death_cvd','w','split']], on=['SEQN','cycle'], how='left')
for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']:
    L[v] = np.exp(L[f'log_{v}'])
L['nonhdl'] = L['tc'] - L['hdl']
L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
L = pd.concat([L.reset_index(drop=True),
               P.compute_penalties(L, FC['winsor'], FC['grip_ref']).reset_index(drop=True)], axis=1)
L['wn'] = L['w'] / D['w'].mean()

tr = L[L.split == 'train']
cv = np.zeros(len(LAMS))
for imp in range(1, CV_IMPS + 1):
    g = tr[tr['.imp'] == imp]
    strat = (g.cycle.astype(str) + '_' + g.death_cvd.astype(int).astype(str)).values
    _, curve = model.cv_lambda(g[FEAT_B].values, g.age.values, g.male.values, g.t.values,
                               g.death_cvd.values, g.wn.values, LAMS, strat, seed=SEED)
    cv += np.array([c[1] for c in curve])
    print(f'  imp {imp} done', flush=True)
best = LAMS[int(np.argmax(cv))]
out = pd.DataFrame({'lambda': LAMS, 'cv_loglik': cv, 'model': 'B (CVD, no B6)'})
print(out.to_string(index=False), flush=True)
print('selected lambda_B =', best, '| previously used 1.0', flush=True)
out.to_csv('lambda_B_cv.csv', index=False)
json.dump({'lambda_B_cv_selected': best, 'lambda_B_used': 1.0,
           'grid': LAMS, 'cv_loglik': cv.tolist()}, open('lambda_B_cv.json','w'), indent=1)
print('DONE', flush=True)
