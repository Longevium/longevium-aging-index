"""LAI-B+ final (no vitamin B6): PHQ-9 and sleep added to LAI-B.

Main model: cycles 2005-2018, no physical-activity adjustment.
Activity adjustment is a sensitivity analysis on 2007-2018, reported next to the same model
on 2007-2018 without the adjustment so the effect of adjusting is not confounded with the
loss of the 2005-2006 cycle.
"""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P, validate as V
from build_dataset import egfr_ckdepi2021
from compute_index import healthy_mask
import pyarrow.parquet as pq
import warnings; warnings.filterwarnings('ignore')

SEED = 20261105
pos = lambda x: np.maximum(x, 0.0)
D = pd.read_pickle('lai_analytic_supp.pkl')
FC = json.load(open('frozen_constants.json'))
MF = json.load(open('meta_final.json'))
W = pd.read_csv('tables_en/Table_2_index_weights.csv')
ypu0 = dict(zip(W.feature, W.years_per_unit))
FEAT_A = [f for f in P.FEAT_ALL if f != 'b6_low']
LAMS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]

def prep(pfile):
    L = pq.read_table(pfile).to_pandas()
    L = L.drop(columns=[c for c in ('death_all','split','na_cumhaz') if c in L.columns])
    L = L.merge(D[['SEQN','cycle','t','death_all','death_cvd','w','strata','psu','split',
                   'smoke_now','active']], on=['SEQN','cycle'], how='left')
    for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']:
        L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    L = pd.concat([L.reset_index(drop=True),
                   P.compute_penalties(L, FC['winsor'], FC['grip_ref']).reset_index(drop=True)], axis=1)
    L['wn'] = L['w'] / D['w'].mean()
    L['phq9_high'] = pos(L.phq9 - 4) / 5
    L['sleep_off'] = pos(7 - L.sleep_h) + pos(L.sleep_h - 9)
    L['smoke_now'] = L['smoke_now'].fillna(0)
    return L

TR, TE = prep('mice_long.parquet'), prep('mice_long_noout.parquet')
FEAT_P = FEAT_A + ['phq9_high', 'sleep_off']
obs_key = set(D.set_index(['SEQN','cycle']).index[
    D.set_index(['SEQN','cycle'])[['phq9','sleep_h']].notna().all(axis=1)])
meas = lambda L: pd.Series(list(zip(L.SEQN, L.cycle)), index=L.index).isin(obs_key)

def fit_pool(L, feats, lam, rows, free=()):
    # Ковариаты-поправки (курение, активность) не обязаны быть неотрицательными:
    # физическая активность снижает риск, и ограничение beta >= 0 обнулило бы поправку.
    d0 = L[(L.split == 'train') & rows(L)]
    Q = [np.r_[(m := model.fit_gompertz(g[feats].values, g.age.values, g.male.values, g.t.values,
                                        g.death_all.values, g.wn.values, lam, free_idx=free))['gamma'], m['beta']]
         for _, g in d0.groupby('.imp')]
    q = np.mean(Q, axis=0)
    return q[0], dict(zip(feats, q[1:]))

def per_person(L, ypu, rows, part='test'):
    d = L[(L.split == part) & rows(L)]
    raw = sum(d[f].values * ypu[f] for f in ypu)
    per = pd.DataFrame({'SEQN': d.SEQN, 'cycle': d.cycle, 'raw': raw}).groupby(
        ['SEQN','cycle'])['raw'].mean().reset_index()
    k = d.drop_duplicates(['SEQN','cycle'])[['SEQN','cycle','age','male','t','death_all','death_cvd','strata','psu']]
    return per.merge(k, on=['SEQN','cycle'])

# ---------- основная модель: 2005–2018 ----------
r_main = lambda L: L.cycle >= 2005
tr = TR[(TR.split == 'train') & r_main(TR)]
cv = np.zeros(len(LAMS))
for imp in range(1, 6):
    g = tr[tr['.imp'] == imp]
    strat = (g.cycle.astype(str) + '_' + g.death_all.astype(int).astype(str)).values
    _, curve = model.cv_lambda(g[FEAT_P].values, g.age.values, g.male.values, g.t.values,
                               g.death_all.values, g.wn.values, LAMS, strat, seed=SEED)
    cv += np.array([c[1] for c in curve])
lam_p = LAMS[int(np.argmax(cv))]
gP, bP = fit_pool(TR, FEAT_P, lam_p, r_main)
ypuP = {k: v/gP for k, v in bP.items()}
ypuP.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
print(f'lambda={lam_p}, gamma={gP:.5f}, PHQ-9={ypuP["phq9_high"]:.3f} y/5pts, sleep={ypuP["sleep_off"]:.3f} y/h', flush=True)

trp = TR[(TR.split == 'train') & r_main(TR)].copy()
trp['LAI_raw'] = sum(trp[f].values * ypuP[f] for f in ypuP)
tep = TE[(TE.split == 'train') & r_main(TE)].copy()
tep['LAI_raw'] = sum(tep[f].values * ypuP[f] for f in ypuP)
h = tep[healthy_mask(tep)]
CP = V.wls_center(h.LAI_raw.values, h.age.values, h.male.values, h.w.values)
json.dump({'gamma_plus': float(gP), 'lambda_plus': lam_p, 'center': CP,
           'phq9_years': ypuP['phq9_high'], 'sleep_years': ypuP['sleep_off']},
          open('laib_plus_meta_final.json','w'), indent=1)
pd.DataFrame({'feature': list(ypuP), 'years_per_unit': [ypuP[k] for k in ypuP]}).to_csv(
    'tables_en/Table_S9_LAI_B_plus_weights.csv', index=False, encoding='utf-8-sig')

rows_cmp = lambda L: r_main(L) & meas(L)
pp = per_person(TE, ypuP, rows_cmp); pb = per_person(TE, ypu0, rows_cmp)
S = pd.read_pickle('lai_scored_final.pkl').set_index(['SEQN','cycle'])
pp['phenoage'] = S.reindex(list(zip(pp.SEQN, pp.cycle)))['phenoage'].values
pp['score_plus'] = pp.age + pp.raw; pp['score_base'] = pb.age.values + pb.raw.values
out = []
for oc, lab in [('death_all','all-cause'), ('death_cvd','CVD')]:
    cP = V.cindex(pp.t.values, pp[oc].values, pp.score_plus.values)
    cB = V.cindex(pp.t.values, pp[oc].values, pp.score_base.values)
    ph = pp[pp.phenoage.notna()]
    cPh = V.cindex(ph.t.values, ph[oc].values, ph.phenoage.values) if len(ph) > 100 else np.nan
    b = V.boot_delta_c(pp.t.values, pp[oc].values, pp.score_plus.values, pp.score_base.values,
                       pp.strata.values, pp.psu.values, n_boot=1000, seed=SEED)
    lo, hi = np.percentile(b, [2.5, 97.5])
    stat, p_, _, _ = V.lrt_added_value(pp.t.values, pp[oc].values, pp.age.values, pp.male.values,
                                       (pp.score_base - pp.age).values, (pp.score_plus - pp.age).values)
    out.append({'outcome': lab, 'n': len(pp), 'C_LAI_B_plus': cP, 'C_LAI_B': cB, 'C_PhenoAge': cPh,
                'delta_C': cP - cB, 'CI_low': lo, 'CI_high': hi, 'LRT_chi2': stat, 'p_value': p_})
pd.DataFrame(out).to_csv('tables_en/Table_5_LAI_B_plus.csv', index=False, encoding='utf-8-sig')
print(pd.DataFrame(out).round(4).to_string(index=False), flush=True)

# ---------- чувствительность 6б ----------
sens = []
def srow(tag, feats, rows, note, free=()):
    g_, b_ = fit_pool(TR, feats, lam_p, rows, free=free)
    y_ = {k: v/g_ for k, v in b_.items()}
    y_.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    q = per_person(TE, {k: v for k, v in y_.items() if k in ypuP or k in ('phq9_high','sleep_off')}, rows)
    sens.append({'analysis': tag, 'n_test': len(q), 'PHQ9_years': y_['phq9_high'],
                 'sleep_years': y_['sleep_off'], 'gamma': g_,
                 'C_all_cause': V.cindex(q.t.values, q.death_all.values, (q.age+q.raw).values),
                 'note': note})
    print(f'{tag}: PHQ-9 {y_["phq9_high"]:.3f}, sleep {y_["sleep_off"]:.3f}', flush=True)
    pd.DataFrame(sens).to_csv('tables_en/Table_S10_LAI_B_plus_sensitivity.csv', index=False, encoding='utf-8-sig')

srow('main model, 2005–2018', FEAT_P, rows_cmp, 'reference row')
srow('excluding deaths in first 2 years', FEAT_P,
     lambda L: rows_cmp(L) & ~((L.t < 2) & (L.death_all == 1)), '2005–2018')
srow('adjusted for current smoking', FEAT_P + ['smoke_now'], rows_cmp,
     'smoking as covariate, not in index', free=(len(FEAT_P),))
r07 = lambda L: (L.cycle >= 2007) & meas(L)
srow('2007–2018, no activity adjustment', FEAT_P, r07, 'same subsample as the row below')
srow('2007–2018, adjusted for physical activity', FEAT_P + ['active'], r07,
     'PAQ650/PAQ665 any yes; activity as covariate, not in index', free=(len(FEAT_P),))
print(pd.DataFrame(sens).round(4).to_string(index=False))
