"""A1 part 2: subgroups (Table S5), temporal validation, LAI+ (Table 5)."""
import numpy as np, pandas as pd, json, os, sys
sys.path.append(os.getcwd())
import validate as V, penalties as P, model
from build_dataset import egfr_ckdepi2021
import pyarrow.parquet as pq
import warnings; warnings.filterwarnings('ignore')
from ci_common import mark, boot_idx, ci_scores
S = pd.read_parquet('scores_v11.parquet')
D = pd.read_parquet('lai_analytic.parquet')
FC = json.load(open('frozen_constants.json'))
SEED, NB = 20261105, 1000

# ---------------- A1.2 subgroups ----------------
if not os.path.exists('tables_en/Table_S5_subgroups_CI.csv'):
    te = S[(S.split == 'test') & (S.pheno_complete == 1)].copy()
    te = te.merge(D[['SEQN', 'race', 'diabetes', 'hypertension', 'bmi', 'smoke_ever']], on='SEQN', how='left')
    healthy = ((te.bmi < 30) & (te.diabetes != 1) & (te.hypertension != 1) & (te.smoke_ever != 1))
    groups = [('sex', 'women', te.male == 0), ('sex', 'men', te.male == 1),
              ('age', '30-49', te.age < 50), ('age', '50-64', (te.age >= 50) & (te.age < 65)),
              ('age', '65-79', te.age >= 65)] + \
             [('race/ethnicity', f'RIDRETH1={k}', te.race == k) for k in [1, 2, 3, 4, 5]] + \
             [('health status', 'healthy', healthy), ('health status', 'others', ~healthy)]
    out = []
    for strat, lab, m in groups:
        d = te[m.values].reset_index(drop=True)
        r = ci_scores(d, ['LAI_s2', 'phenoage'], 'death_all', n_boot=NB, seed=SEED)
        r['stratifier'] = strat; r['group'] = lab; r['n'] = len(d); r['deaths'] = int(d.death_all.sum())
        out.append(r); print(f'S5 {strat}/{lab} n={len(d)}', flush=True)
    T = pd.concat(out, ignore_index=True)
    T['measure'] = T.score.map({'LAI_s2': 'LAI age', 'phenoage': 'PhenoAge'})
    T[['stratifier','group','n','deaths','measure','C','CI_low','CI_high','n_boot']].to_csv(
        'tables_en/Table_S5_subgroups_CI.csv', index=False)
    mark('A1_subgroups', ['tables_en/Table_S5_subgroups_CI.csv'])
    print('S5 written', flush=True)

# ---------------- shared: MICE prep for refits ----------------
def prep(pfile):
    L = pq.read_table(pfile).to_pandas()
    L = L.drop(columns=[c for c in ('death_all','split','na_cumhaz') if c in L.columns])
    L = L.merge(D[['SEQN','cycle','t','death_all','death_cvd','w','strata','psu','split']],
                on=['SEQN','cycle'], how='left')
    for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']:
        L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    L = pd.concat([L.reset_index(drop=True),
                   P.compute_penalties(L, FC['winsor'], FC['grip_ref']).reset_index(drop=True)], axis=1)
    L['wn'] = L['w'] / D['w'].mean()
    L['phq9_high'] = np.maximum(L.phq9 - 4, 0) / 5
    L['sleep_off'] = np.maximum(7 - L.sleep_h, 0) + np.maximum(L.sleep_h - 9, 0)
    return L

W2 = pd.read_csv('tables_en/Table_2_index_weights.csv')
ypu0 = dict(zip(W2.feature, W2.years_per_unit))
FEAT_A = [f for f in P.FEAT_ALL if f != 'b6_low']
need_tmp = ('tables_en/Table_S6b_temporal_CI.csv', 'tables_en/Table_5_LAI_plus_CI.csv')
if not all(os.path.exists(f) for f in need_tmp):
    TR, TE = prep('mice_long.parquet'), prep('mice_long_noout.parquet')

# ---------------- A1.3 temporal validation ----------------
if not os.path.exists('tables_en/Table_S6b_temporal_CI.csv'):
    d0 = TR[TR.cycle <= 2009]
    Q = [np.r_[(m := model.fit_gompertz(g[FEAT_A].values, g.age.values, g.male.values, g.t.values,
                g.death_all.values, g.wn.values, 3.0, maxiter=5000))['gamma'], m['beta']]
         for _, g in d0.groupby('.imp')]
    q = np.mean(Q, axis=0); g10 = q[0]
    y10 = {k: v / g10 for k, v in zip(FEAT_A, q[1:])}
    y10.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    print(f'temporal gamma={g10:.5f}', flush=True)
    d = TE[TE.cycle >= 2015].copy()
    d['raw'] = sum(d[f].values * y10[f] for f in y10)
    per = d.groupby('SEQN')['raw'].mean().reset_index().merge(
        d.drop_duplicates('SEQN')[['SEQN','age','male','t','death_all','death_cvd','strata','psu']], on='SEQN')
    per['LAI_temporal'] = per.age + per.raw
    out = []
    for oc, lab in [('death_all', 'all-cause'), ('death_cvd', 'CVD')]:
        r = ci_scores(per, ['LAI_temporal'], oc, n_boot=NB, seed=SEED)
        r['outcome'] = lab; r['n'] = len(per); r['events'] = int(per[oc].sum()); out.append(r)
    T = pd.concat(out, ignore_index=True)
    T['measure'] = 'LAI age, trained on 1999-2010, tested on 2015-2018'
    T['gamma'] = g10
    T[['outcome','measure','n','events','C','CI_low','CI_high','n_boot','gamma']].to_csv(
        'tables_en/Table_S6b_temporal_CI.csv', index=False)
    mark('A1_temporal', ['tables_en/Table_S6b_temporal_CI.csv'])
    print(T[['outcome','C','CI_low','CI_high']].round(4).to_string(index=False), flush=True)

# ---------------- A1.4 LAI+ ----------------
if not os.path.exists('tables_en/Table_5_LAI_plus_CI.csv'):
    W9 = pd.read_csv('tables_en/Table_S9_LAI_B_plus_weights.csv')
    ypuP = dict(zip(W9.feature, W9.years_per_unit))
    obs = D.set_index(['SEQN','cycle'])[['phq9','sleep_h']].notna().all(axis=1)
    obs_key = set(obs.index[obs])
    m = pd.Series(list(zip(TE.SEQN, TE.cycle)), index=TE.index).isin(obs_key)
    d = TE[(TE.split == 'test') & (TE.cycle >= 2005) & m.values].copy()
    d['raw_p'] = sum(d[f].values * ypuP[f] for f in ypuP)
    d['raw_b'] = sum(d[f].values * ypu0[f] for f in ypu0)
    per = d.groupby(['SEQN','cycle'])[['raw_p','raw_b']].mean().reset_index().merge(
        d.drop_duplicates(['SEQN','cycle'])[['SEQN','cycle','age','male','t','death_all','death_cvd','strata','psu']],
        on=['SEQN','cycle'])
    per['LAI_plus'] = per.age + per.raw_p
    per['LAI'] = per.age + per.raw_b
    per = per.merge(S[['SEQN','phenoage']], on='SEQN', how='left')
    out = []
    for oc, lab in [('death_all', 'all-cause'), ('death_cvd', 'CVD')]:
        r = ci_scores(per, ['LAI_plus', 'LAI'], oc, n_boot=NB, seed=SEED)
        r['outcome'] = lab; r['n'] = len(per); r['events'] = int(per[oc].sum()); out.append(r)
        ph = per[per.phenoage.notna()].reset_index(drop=True)
        rp = ci_scores(ph, ['phenoage'], oc, n_boot=NB, seed=SEED)
        rp['outcome'] = lab; rp['n'] = len(ph); rp['events'] = int(ph[oc].sum()); out.append(rp)
    T = pd.concat(out, ignore_index=True)
    T['measure'] = T.score.map({'LAI_plus': 'LAI+ age', 'LAI': 'LAI age', 'phenoage': 'PhenoAge'})
    T[['outcome','measure','n','events','C','CI_low','CI_high','n_boot']].to_csv(
        'tables_en/Table_5_LAI_plus_CI.csv', index=False)
    mark('A1_laiplus', ['tables_en/Table_5_LAI_plus_CI.csv'])
    print(T[['outcome','measure','n','C','CI_low','CI_high']].round(4).to_string(index=False), flush=True)
print('A1 part 2 DONE', flush=True)
