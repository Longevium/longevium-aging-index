"""Post hoc round, step 0: rebuild per-person LAI and PhenoAge scores.

Reads the frozen weights/thresholds/centering from LAI_v1.0_weights.json (the index
is NOT refitted) and the outcome-free imputations (scheme 2, mice_long_noout.parquet).
Writes per-imputation scores for the PhenoAge-comparison test subsample (n = 8,594)
plus the imputation-averaged version used by the bootstrap.

Outputs: posthoc/scores_imp.parquet (20 x 8,594 rows), posthoc/scores_avg.parquet.
"""
import os, sys, json
import numpy as np, pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import penalties as P
import validate as V
from build_dataset import egfr_ckdepi2021
from compute_index import healthy_mask

W = json.load(open(os.path.join(ROOT, 'calculator', 'LAI_v1.0_weights.json')))
YPU = {f['name']: f['years_per_unit'] for f in W['features']}
CEN = W['center']
WINSOR, GRIP_REF = W['winsor'], W['grip_ref']

D = pq.read_table(os.path.join(ROOT, 'lai_analytic.parquet')).to_pandas()

L = pq.read_table(os.path.join(ROOT, 'mice_long_noout.parquet')).to_pandas()
L = L.drop(columns=[c for c in ('death_all', 'split', 'na_cumhaz') if c in L.columns])
L = L.merge(D[['SEQN', 'cycle', 't', 'death_all', 'death_cvd', 'w', 'strata', 'psu', 'split']],
            on=['SEQN', 'cycle'], how='left')
for v in ['crp_mgl', 'ggt', 'tg', 'vitd_ngml', 'b12', 'folate_ngml', 'plp']:
    L[v] = np.exp(L[f'log_{v}'])
L['nonhdl'] = L['tc'] - L['hdl']
L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
L = pd.concat([L.reset_index(drop=True),
               P.compute_penalties(L, WINSOR, GRIP_REF).reset_index(drop=True)], axis=1)

L['LAI_raw'] = sum(L[f].values * YPU[f] for f in YPU)
L['LAI_accel'] = L['LAI_raw'] - (CEN['a0'] + CEN['a1'] * L['age'] + CEN['a2'] * L['male'])
L['LAI_age'] = L['age'] + L['LAI_accel']

# PhenoAge: observed (non-imputed) values only, identical across imputations
need = ['albumin_gl', 'creat_umol', 'glucose_serum_mmol', 'crp_mgl', 'lymph_pct',
        'mcv', 'rdw', 'alp', 'wbc']
full = D[need].notna().all(axis=1)
S = D[['SEQN', 'cycle', 'age', 'male', 't', 'death_all', 'death_cvd', 'w',
       'strata', 'psu', 'split']].copy()
S['phenoage'] = np.nan
S.loc[full, 'phenoage'] = V.phenoage(
    *[D.loc[full, c] if c != 'crp_mgl' else D.loc[full, 'crp_mgl'] / 10.0 for c in need]
    + [D.loc[full, 'age']])
S['phenoage_accel'] = np.nan
S.loc[full, 'phenoage_accel'] = V.resid_accel(S.loc[full, 'phenoage'].values,
                                              S.loc[full, 'age'].values)
S['pheno_complete'] = full.astype(int)
S['healthy'] = healthy_mask(D).astype(int)

keep = S[(S.split == 'test') & (S.pheno_complete == 1)][['SEQN', 'cycle']]
IMP = (L.merge(keep, on=['SEQN', 'cycle'], how='inner')
        [['.imp', 'SEQN', 'cycle', 'LAI_raw', 'LAI_accel', 'LAI_age']]
        .merge(S, on=['SEQN', 'cycle'], how='left')
        .sort_values(['.imp', 'SEQN']).reset_index(drop=True))

AVG = (IMP.groupby(['SEQN', 'cycle'])[['LAI_raw', 'LAI_accel', 'LAI_age']].mean()
          .reset_index().merge(S, on=['SEQN', 'cycle'], how='left'))

IMP.to_parquet(os.path.join(ROOT, 'scores_imp.parquet'), index=False)
AVG.to_parquet(os.path.join(ROOT, 'scores_avg.parquet'), index=False)

print('imputations:', IMP['.imp'].nunique(), 'rows/imp:', len(IMP) // IMP['.imp'].nunique())
print('n =', len(AVG), ' deaths all-cause =', int(AVG.death_all.sum()),
      ' CVD =', int(AVG.death_cvd.sum()), ' median follow-up =', round(AVG.t.median(), 2))
for oc in ['death_all', 'death_cvd']:
    for sc in ['LAI_age', 'phenoage', 'age']:
        print(oc, sc, round(V.cindex(AVG.t.values, AVG[oc].values, AVG[sc].values), 6))
