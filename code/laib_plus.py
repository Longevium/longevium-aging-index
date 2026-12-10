"""LAI-Б+ (шаг 6б протокола): LAI-Б плюс депрессивные симптомы и сон.

Циклы 2005–2018 (раньше PHQ-9 не задавался), то же разбиение 70/30.
Веса — на наборах MICE с исходом; C-индекс — на наборах без исхода (решение пользователя).
Основная модель LAI-Б от этого не меняется.
"""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P, validate as V
from build_dataset import egfr_ckdepi2021
from sensitivity import prep, fit_pool, TR, TE
from compute_index import healthy_mask

SEED = 20261105
pos = lambda x: np.maximum(x, 0.0)
D = pd.read_pickle('lai_analytic.pkl')
META = json.load(open('model_meta.json'))
W0 = pd.read_csv('vesa_LAI_B.csv')
ypu0 = dict(zip(W0['признак'], W0['лет_на_единицу']))

# ---- штрафы шага 6б (пороги заморожены)
for L in (TR, TE):
    L['phq9_high'] = pos(L.phq9 - 4) / 5
    L['sleep_off'] = pos(7 - L.sleep_h) + pos(L.sleep_h - 9)
FEAT_PLUS = P.FEAT_ALL + ['phq9_high', 'sleep_off']

cyc = lambda L: L.cycle >= 2005
obs_key = set(D.set_index(['SEQN', 'cycle']).index[
    D.set_index(['SEQN', 'cycle'])[['phq9', 'sleep_h']].notna().all(axis=1)])
measured = lambda L: pd.Series(list(zip(L.SEQN, L.cycle)), index=L.index).isin(obs_key)

n_tot = int(((D.cycle >= 2005)).sum())
n_meas = int(((D.cycle >= 2005) & D.phq9.notna() & D.sleep_h.notna()).sum())
print(f'циклы 2005–2018: {n_tot} человек; с измеренными PHQ-9 и сном: {n_meas} ({100*n_meas/n_tot:.1f}%)')

# ---- подбор lambda
tr = TR[(TR.split == 'train') & cyc(TR)]
cv_tot = np.zeros(7); LAMS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
for imp in range(1, 6):
    g = tr[tr['.imp'] == imp]
    strat = (g.cycle.astype(str) + '_' + g.death_all.astype(int).astype(str)).values
    _, curve = model.cv_lambda(g[FEAT_PLUS].values, g.age.values, g.male.values, g.t.values,
                               g.death_all.values, g.wn.values, LAMS, strat, seed=SEED)
    cv_tot += np.array([c[1] for c in curve])
lam_p = LAMS[int(np.argmax(cv_tot))]
print(f'lambda для LAI-Б+ = {lam_p}')

gP, bP = fit_pool(TR, FEAT_PLUS, 'death_all', lam_p, rows=cyc)
ypuP = {k: v / gP for k, v in bP.items()}
ypuP.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
print(f'gamma_plus = {gP:.5f}; phq9_high = {ypuP["phq9_high"]:.3f} лет/5 баллов; '
      f'sleep_off = {ypuP["sleep_off"]:.3f} лет/час')

# ---- центрирование LAI-Б+ (своё, по здоровой подгруппе обучающей части)
trp = TR[(TR.split == 'train') & cyc(TR)].copy()
trp['LAI_raw'] = sum(trp[f].values * ypuP[f] for f in ypuP)
h = trp[healthy_mask(trp)]
CP = V.wls_center(h.LAI_raw.values, h.age.values, h.male.values, h.w.values)
print('центрирование LAI-Б+:', {k: round(v, 4) for k, v in CP.items()})

# ---- оценка на проверочной части 2005–2018 с ИЗМЕРЕННЫМИ PHQ-9 и сном
def per_person(L, ypu, rows):
    d = L[(L.split == 'test') & rows(L)]
    raw = sum(d[f].values * ypu[f] for f in ypu)
    per = pd.DataFrame({'SEQN': d.SEQN, 'cycle': d.cycle, 'raw': raw}).groupby(
        ['SEQN', 'cycle'])['raw'].mean().reset_index()
    k = d.drop_duplicates(['SEQN', 'cycle'])[
        ['SEQN','cycle','age','male','t','death_all','death_cvd','strata','psu']]
    return per.merge(k, on=['SEQN', 'cycle'])

rows = lambda L: cyc(L) & measured(L)
pp = per_person(TE, ypuP, rows)
pb = per_person(TE, ypu0, rows)
S = pd.read_pickle('lai_scored_clean.pkl').set_index(['SEQN', 'cycle'])
pp['phenoage'] = S.reindex(list(zip(pp.SEQN, pp.cycle)))['phenoage'].values
pp['score_plus'] = pp.age + pp.raw
pp['score_base'] = pb.age.values + pb.raw.values
print(f'проверочная часть 2005–2018 с измеренными PHQ-9 и сном: {len(pp)}, '
      f'смертей {int(pp.death_all.sum())}, ССЗ {int(pp.death_cvd.sum())}')

rows_out = []
for outcome, lab in [('death_all', 'все причины'), ('death_cvd', 'ССЗ')]:
    cP = V.cindex(pp.t.values, pp[outcome].values, pp.score_plus.values)
    cB = V.cindex(pp.t.values, pp[outcome].values, pp.score_base.values)
    ph = pp[pp.phenoage.notna()]
    cPh = V.cindex(ph.t.values, ph[outcome].values, ph.phenoage.values) if len(ph) > 100 else np.nan
    b = V.boot_delta_c(pp.t.values, pp[outcome].values, pp.score_plus.values, pp.score_base.values,
                       pp.strata.values, pp.psu.values, n_boot=1000, seed=SEED)
    lo, hi = np.percentile(b, [2.5, 97.5])
    accP = pp.score_plus - pp.age - 0  # ускорение для LRT (центр не влияет на LRT)
    accB = pp.score_base - pp.age
    stat, p_, _, _ = V.lrt_added_value(pp.t.values, pp[outcome].values, pp.age.values,
                                       pp.male.values, accB.values, accP.values)
    rows_out.append({'исход': lab, 'n': len(pp), 'C_LAI_B_plus': cP, 'C_LAI_B': cB,
                     'C_PhenoAge': cPh, 'dC': cP - cB, 'ci_lo': lo, 'ci_hi': hi,
                     'LRT_chi2': stat, 'p': p_})
R = pd.DataFrame(rows_out)

# ---- чувствительность 6б
sens = []
for tag, rr in [('без смертей первых 2 лет', lambda L: rows(L) & ~((L.t < 2) & (L.death_all == 1)))]:
    g_, b_ = fit_pool(TR, FEAT_PLUS, 'death_all', lam_p,
                      rows=lambda L: cyc(L) & ~((L.t < 2) & (L.death_all == 1)))
    y_ = {k: v / g_ for k, v in b_.items()}; y_.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    q = per_person(TE, y_, rr)
    sens.append({'анализ': tag, 'n': len(q), 'phq9_лет': y_['phq9_high'], 'sleep_лет': y_['sleep_off'],
                 'C_все': V.cindex(q.t.values, q.death_all.values, (q.age + q.raw).values)})
# курение как ковариата (не в индекс)
TRs = TR.merge(D[['SEQN','cycle','smoke_ever','smoke_now']], on=['SEQN','cycle'], how='left')
TRs['smoke_now'] = TRs['smoke_now'].fillna(0)
g_, b_ = fit_pool(TRs.assign(**{'smk': TRs.smoke_now}), FEAT_PLUS + ['smk'], 'death_all', lam_p, rows=cyc)
sens.append({'анализ': 'с поправкой на курение', 'n': np.nan,
             'phq9_лет': b_['phq9_high'] / g_, 'sleep_лет': b_['sleep_off'] / g_, 'C_все': np.nan})
# только полные случаи по PHQ-9 и сну
g_, b_ = fit_pool(TR, FEAT_PLUS, 'death_all', lam_p, rows=lambda L: cyc(L) & measured(L))
sens.append({'анализ': 'только измеренные PHQ-9 и сон', 'n': n_meas,
             'phq9_лет': b_['phq9_high'] / g_, 'sleep_лет': b_['sleep_off'] / g_, 'C_все': np.nan})
SENS = pd.DataFrame(sens)

WP = pd.DataFrame({'признак': list(ypuP), 'лет_на_единицу': [ypuP[k] for k in ypuP]})
WP.to_csv('vesa_LAI_B_plus.csv', index=False, encoding='utf-8-sig')
R.to_csv('sravnenie_LAI_B_plus.csv', index=False, encoding='utf-8-sig')
SENS.to_csv('chuvstvitelnost_LAI_B_plus.csv', index=False, encoding='utf-8-sig')
json.dump({'gamma_plus': float(gP), 'lambda_plus': lam_p, 'center': CP,
           'n_cycles_2005_2018': n_tot, 'n_measured': n_meas},
          open('laib_plus_meta.json', 'w'), ensure_ascii=False, indent=1)
print('\n', R.round(4).to_string(index=False))
print('\n', SENS.round(4).to_string(index=False))
