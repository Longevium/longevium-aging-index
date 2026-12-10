"""LAI-B v1.0 final: model A without vitamin B6, centering, test-set validation.

Weights: scheme 1 (outcome in the imputation model). Centering and all test metrics: scheme 2.
lambda kept at the value selected for the full model; only the feature set changed.
Model B (CVD features) and the external non-HDL weight are unchanged.
Every stage writes its output before the next one starts.
"""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P, validate as V
from build_dataset import egfr_ckdepi2021
from compute_index import healthy_mask
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import minimize_scalar
from lifelines import KaplanMeierFitter
import warnings; warnings.filterwarnings('ignore')

SEED, N_BOOT = 20261105, 100
os.makedirs('tables_en', exist_ok=True)
FC = json.load(open('frozen_constants.json'))
META = json.load(open('model_meta.json'))
D = pd.read_pickle('lai_analytic.pkl')
W0 = pd.read_csv('vesa_LAI_B.csv')          # версия с B6 — для сравнения и для весов модели B
ypu_b6 = dict(zip(W0['признак'], W0['лет_на_единицу']))
FEAT_A = [f for f in P.FEAT_ALL if f != 'b6_low']
LAM = META['A']['lambda']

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
    return L

TR, TE = prep('mice_long.parquet'), prep('mice_long_noout.parquet')

# ---------- 1. веса модели A без B6 ----------
def task(imp):
    g = TR[(TR.split == 'train') & (TR['.imp'] == imp)]
    F = g[FEAT_A].values
    m = model.fit_gompertz(F, g.age.values, g.male.values, g.t.values, g.death_all.values, g.wn.values, LAM)
    bs = model.cluster_bootstrap(F, g.age.values, g.male.values, g.t.values, g.death_all.values,
                                 g.wn.values, LAM, g.strata.values, g.psu.values,
                                 n_boot=N_BOOT, seed=SEED + imp)
    return np.r_[m['gamma'], m['beta']], bs.var(axis=0, ddof=1), m['b'], m['delta'], m['ok']

if os.path.exists('.pool_noB6.npz'):
    z = np.load('.pool_noB6.npz'); Q, U, bb, dd, okn = z['Q'], z['U'], float(z['b']), float(z['d']), int(z['ok'])
else:
    with ThreadPoolExecutor(max_workers=7) as ex:
        res = list(ex.map(task, sorted(TR['.imp'].unique())))
    Q = np.array([r[0] for r in res]); U = np.array([r[1] for r in res])
    bb = float(np.mean([r[2] for r in res])); dd = float(np.mean([r[3] for r in res]))
    okn = int(sum(r[4] for r in res))
    np.savez('.pool_noB6.npz', Q=Q, U=U, b=bb, d=dd, ok=okn)

qbar, T, fmi = model.rubin(Q, U); se = np.sqrt(T)
gamma, beta = qbar[0], qbar[1:]
WA = pd.DataFrame({'feature': FEAT_A, 'beta': beta, 'SE': se[1:],
                   'CI_low': np.maximum(beta - 1.96*se[1:], 0), 'CI_high': beta + 1.96*se[1:],
                   'FMI': fmi[1:], 'years_per_unit': beta/gamma, 'outcome': 'all-cause'})
Bidx = W0[W0['исход'].isin(['ССЗ','внешний (CTT)'])].rename(columns={
    'признак':'feature','лет_на_единицу':'years_per_unit','исход':'outcome'})
Bidx['outcome'] = Bidx['outcome'].map({'ССЗ':'CVD','внешний (CTT)':'external (CTT)'})
WFULL = pd.concat([WA, Bidx[['feature','beta','se','ci_lo','ci_hi','fmi','years_per_unit','outcome']].rename(
    columns={'se':'SE','ci_lo':'CI_low','ci_hi':'CI_high','fmi':'FMI'})], ignore_index=True)
WFULL.to_csv('tables_en/Table_2_index_weights.csv', index=False, encoding='utf-8-sig')
json.dump({'gamma_all': float(gamma), 'gamma_SE': float(se[0]), 'gamma_FMI': float(fmi[0]),
           'lambda_A': LAM, 'b': bb, 'delta': dd, 'converged': okn,
           'gamma_cv': META['B']['gamma'], 'lambda_B': META['B']['lambda']},
          open('meta_final.json','w'), indent=1)
print(f'gamma_all (no B6) = {gamma:.5f} (SE {se[0]:.5f}); converged {okn}/20', flush=True)

# ---------- 2. центрирование на чистых наборах ----------
ypu = dict(zip(WFULL.feature, WFULL.years_per_unit))
for L in (TR, TE):
    L['LAI_raw'] = sum(L[f].values * ypu[f] for f in ypu)
h = TE[(TE.split == 'train') & healthy_mask(TE)]
C = V.wls_center(h.LAI_raw.values, h.age.values, h.male.values, h.w.values)
for L in (TR, TE):
    L['LAI_accel'] = L.LAI_raw - (C['a0'] + C['a1']*L.age + C['a2']*L.male)
    L['LAI_age'] = L.age + L.LAI_accel
json.dump(C, open('centering_final.json','w'), indent=1)
print('centering:', {k: round(v,4) for k,v in C.items()}, flush=True)

per = TE.groupby(['SEQN','cycle'])[['LAI_raw','LAI_accel','LAI_age']].mean().reset_index()
for blk, fs in P.BLOCKS.items():
    fs = [f for f in fs if f in ypu]
    TE[f'blk_{blk}'] = sum(TE[f].values * ypu[f] for f in fs)
    per[f'blk_{blk}'] = TE.groupby(['SEQN','cycle'])[f'blk_{blk}'].mean().values

# PhenoAge на неимпутированных значениях
need = ['albumin_gl','creat_umol','glucose_serum_mmol','crp_mgl','lymph_pct','mcv','rdw','alp','wbc']
full = D[need].notna().all(axis=1)
S = D.copy(); S['phenoage'] = np.nan
S.loc[full,'phenoage'] = V.phenoage(*[S.loc[full,c] if c!='crp_mgl' else S.loc[full,'crp_mgl']/10.0
                                      for c in need] + [S.loc[full,'age']])
S['phenoage_accel'] = np.nan
S.loc[full,'phenoage_accel'] = V.resid_accel(S.loc[full,'phenoage'].values, S.loc[full,'age'].values)
S['pheno_complete'] = full.astype(int); S['healthy'] = healthy_mask(S).astype(int)
S = S.merge(per, on=['SEQN','cycle'], how='left')
S.to_pickle('lai_scored_final.pkl')

# ---------- 3. валидация на проверочной части ----------
te = S[S.split == 'test'].copy(); cmp = te[te.pheno_complete == 1].copy()
rows = []
for oc, lab in [('death_all','all-cause'), ('death_cvd','CVD')]:
    for sc, nm in [('LAI_age','LAI age'), ('phenoage','PhenoAge'), ('age','chronological age')]:
        rows.append({'outcome': lab, 'measure': nm, 'n': len(cmp),
                     'C_index': V.cindex(cmp.t.values, cmp[oc].values, cmp[sc].values)})
pd.DataFrame(rows).to_csv('tables_en/Table_3a_discrimination.csv', index=False, encoding='utf-8-sig')

dc, hr, av = [], [], []
for oc, lab in [('death_all','all-cause'), ('death_cvd','CVD')]:
    b = V.boot_delta_c(cmp.t.values, cmp[oc].values, cmp.LAI_age.values, cmp.phenoage.values,
                       cmp.strata.values, cmp.psu.values, n_boot=1000, seed=SEED)
    pt = (V.cindex(cmp.t.values, cmp[oc].values, cmp.LAI_age.values)
          - V.cindex(cmp.t.values, cmp[oc].values, cmp.phenoage.values))
    lo, hi = np.percentile(b, [2.5, 97.5])
    dc.append({'outcome': lab, 'delta_C': pt, 'CI_low': lo, 'CI_high': hi,
               'non_inferior_to_PhenoAge': bool(lo > -0.02)})
    for acc, nm in [('LAI_accel','LAI acceleration'), ('phenoage_accel','PhenoAge acceleration')]:
        z = V.hr_per_sd(cmp.t.values, cmp[oc].values, cmp[acc].values, cmp.age.values, cmp.male.values)
        hr.append({'outcome': lab, 'measure': nm, 'HR_per_1SD': z[0], 'CI_low': z[1],
                   'CI_high': z[2], 'p_value': z[3]})
    stat, p_, ll0, ll1 = V.lrt_added_value(cmp.t.values, cmp[oc].values, cmp.age.values,
                                           cmp.male.values, cmp.phenoage_accel.values, cmp.LAI_accel.values)
    # ΔC модели «PhenoAge + LAI» против «PhenoAge»
    from lifelines import CoxPHFitter
    df0 = pd.DataFrame({'t': cmp.t, 'e': cmp[oc], 'age': cmp.age, 'male': cmp.male,
                        'pa': cmp.phenoage_accel}).dropna()
    df1 = df0.assign(la=cmp.loc[df0.index, 'LAI_accel'])
    c0 = CoxPHFitter().fit(df0, 't', 'e'); c1 = CoxPHFitter().fit(df1, 't', 'e')
    s0 = c0.predict_partial_hazard(df0).values; s1 = c1.predict_partial_hazard(df1).values
    av.append({'outcome': lab, 'LRT_chi2': stat, 'p_value': p_,
               'C_PhenoAge_model': V.cindex(df0.t.values, df0.e.values, s0),
               'C_PhenoAge_plus_LAI': V.cindex(df1.t.values, df1.e.values, s1),
               'logLik_without_LAI': ll0, 'logLik_with_LAI': ll1})
pd.DataFrame(dc).to_csv('tables_en/Table_3b_delta_C.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(hr).to_csv('tables_en/Table_3c_hazard_ratios.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(av).to_csv('tables_en/Table_3d_added_value.csv', index=False, encoding='utf-8-sig')

# калибровка
tr = S[S.split == 'train'].copy(); tr['wn'] = tr.w / S.w.mean()
eta_tr = gamma * tr.LAI_age.values + dd * tr.male.values
nll_a = lambda a: -np.sum(tr.wn.values * (tr.death_all.values * (a + bb*tr.t.values + eta_tr)
                          - np.exp(a + eta_tr) * np.expm1(bb*tr.t.values)/bb))
a_hat = float(minimize_scalar(nll_a, bounds=(-20, 2), method='bounded').x)
te['pred10'] = 1 - np.exp(-np.exp(a_hat + gamma*te.LAI_age.values + dd*te.male.values)
                          * np.expm1(bb*10)/bb)
te['dec'] = pd.qcut(te.pred10, 10, labels=False)
cal = [{'decile': int(k)+1, 'predicted_10y_mortality': float(g.pred10.mean()),
        'observed_10y_mortality': 1 - float(KaplanMeierFitter().fit(g.t, g.death_all).predict(10.0)),
        'n': len(g)} for k, g in te.groupby('dec')]
pd.DataFrame(cal).to_csv('tables_en/Table_S4_calibration.csv', index=False, encoding='utf-8-sig')

# подгруппы
sg = []
cmp2 = cmp.assign(agegrp=pd.cut(cmp.age, [29,49,64,79], labels=['30–49','50–64','65–79']))
for name, col, vals in [('sex','male',[(0,'women'),(1,'men')]),
                        ('age','agegrp',[(v,v) for v in ['30–49','50–64','65–79']]),
                        ('race/ethnicity','race',[(float(v), f'RIDRETH1={int(v)}') for v in sorted(cmp.race.dropna().unique())]),
                        ('health status','healthy',[(1,'healthy'),(0,'others')])]:
    for v, lab in vals:
        g = cmp2[cmp2[col] == v]
        if len(g) < 100 or g.death_all.sum() < 10: continue
        sg.append({'stratifier': name, 'group': lab, 'n': len(g), 'deaths': int(g.death_all.sum()),
                   'C_LAI': V.cindex(g.t.values, g.death_all.values, g.LAI_age.values),
                   'C_PhenoAge': V.cindex(g.t.values, g.death_all.values, g.phenoage.values)})
pd.DataFrame(sg).to_csv('tables_en/Table_S5_subgroups.csv', index=False, encoding='utf-8-sig')

# центрирование: проверка на ПРОВЕРОЧНОЙ части
hh = te[te.healthy == 1].assign(dec10=(te.age//10*10).astype(int))
ck = hh.groupby(['dec10','male']).apply(lambda g: np.average(g.LAI_accel, weights=g.w),
                                        include_groups=False).unstack()
ck.columns = ['women','men']; ck.index.name = 'age_decade'
ck.reset_index().to_csv('tables_en/Table_S11_centering_check_test.csv', index=False, encoding='utf-8-sig')

# распределения, блоки, корреляция
dist = [{'group': lab, 'n': len(g), 'mean': g.LAI_accel.mean(), 'SD': g.LAI_accel.std(),
         'median': g.LAI_accel.median()}
        for lab, g in [('whole cohort', S), ('healthy subgroup', S[S.healthy == 1]),
                       ('obesity (BMI>=30)', S[S.bmi >= 30]), ('diabetes', S[S.diabetes == 1])]]
pd.DataFrame(dist).to_csv('tables_en/Table_S7_acceleration_distribution.csv', index=False, encoding='utf-8-sig')
blk = [c for c in S.columns if c.startswith('blk_')]
EN = {'воспаление':'inflammation','почки':'kidney','печень':'liver','кровь':'blood','метаболизм':'metabolism',
      'липиды':'lipids','давление и состав тела':'BP & body composition','сила':'strength','нутриенты':'nutrients'}
BL = pd.DataFrame({'block': [EN[b[4:]] for b in blk], 'mean_years': [S[b].mean() for b in blk],
                   'pct_with_nonzero': [100*(S[b] > 0).mean() for b in blk]})
BL['pct_of_total'] = 100*BL.mean_years/BL.mean_years.sum()
BL.to_csv('tables_en/Table_S6_block_contributions.csv', index=False, encoding='utf-8-sig')
corr = float(cmp[['LAI_accel','phenoage_accel']].corr().iloc[0,1])
json.dump({'corr_LAI_PhenoAge_accel': corr, 'a_baseline': a_hat, 'n_test': len(te), 'n_cmp': len(cmp)},
          open('validation_meta_final.json','w'), indent=1)
print('corr with PhenoAge acceleration:', round(corr,3), flush=True)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(pd.DataFrame(dc).round(4).to_string(index=False))
