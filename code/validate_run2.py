"""LAI-Б v1.0 — шаг 6 протокола, ВАЛИДАЦИОННАЯ СХЕМА без утечки исхода.

Веса берутся из основной модели (обучены на наборах MICE с исходом, шаг 4.2).
Значения признаков проверочной части берутся из ВТОРОЙ импутации, в модель которой
не входили ни статус смерти, ни накопленный риск Нельсона–Аалена.
"""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import validate as V, penalties as P, model
from build_dataset import egfr_ckdepi2021
from scipy.optimize import minimize_scalar
import pyarrow.parquet as pq
from lifelines import KaplanMeierFitter

SEED = 20261105
D = pd.read_pickle('lai_analytic.pkl')
W = pd.read_csv('vesa_LAI_B.csv')
meta = json.load(open('model_meta.json'))
C0 = json.load(open('centering.json'))
FC = json.load(open('frozen_constants.json'))
ypu = dict(zip(W['признак'], W['лет_на_единицу']))

def score(parquet_file):
    L = pq.read_table(parquet_file).to_pandas()
    keep = D[['SEQN', 'cycle', 'split']]
    L = L.drop(columns=[c for c in ('death_all', 'split', 'na_cumhaz') if c in L.columns])
    L = L.merge(keep, on=['SEQN', 'cycle'], how='left')
    for v in ['crp_mgl', 'ggt', 'tg', 'vitd_ngml', 'b12', 'folate_ngml', 'plp']:
        L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    F = P.compute_penalties(L, FC['winsor'], FC['grip_ref'])
    L = pd.concat([L.reset_index(drop=True), F.reset_index(drop=True)], axis=1)
    L['LAI_raw'] = sum(L[f].values * ypu[f] for f in ypu)
    L['LAI_accel'] = L.LAI_raw - (C0['a0'] + C0['a1'] * L.age + C0['a2'] * L.male)
    L['LAI_age'] = L.age + L.LAI_accel
    per = L.groupby(['SEQN', 'cycle'])[['LAI_raw', 'LAI_accel', 'LAI_age']].mean().reset_index()
    blocks = {}
    for blk, fs in P.BLOCKS.items():
        fs = [f for f in fs if f in ypu]
        L[f'blk_{blk}'] = sum(L[f].values * ypu[f] for f in fs)
        blocks[f'blk_{blk}'] = L.groupby(['SEQN', 'cycle'])[f'blk_{blk}'].mean()
    per = per.merge(pd.DataFrame(blocks).reset_index(), on=['SEQN', 'cycle'])
    return per

old = pd.read_pickle('lai_scored.pkl')
new = score('mice_long_noout.parquet')
S = old.drop(columns=[c for c in old.columns if c.startswith('blk_')] +
                     ['LAI_raw', 'LAI_accel', 'LAI_age']).merge(new, on=['SEQN', 'cycle'], how='left')

te = S[S.split == 'test'].copy()
cmp = te[te.pheno_complete == 1].copy()
print(f'проверочная часть {len(te)} (смертей {int(te.death_all.sum())}, ССЗ {int(te.death_cvd.sum())}); '
      f'подвыборка с PhenoAge {len(cmp)} (смертей {int(cmp.death_all.sum())})')

rows = []
for outcome, lab in [('death_all', 'все причины'), ('death_cvd', 'ССЗ')]:
    for sc, sname in [('LAI_age', 'LAI-возраст'), ('phenoage', 'PhenoAge'), ('age', 'паспортный возраст')]:
        rows.append({'исход': lab, 'показатель': sname, 'n': len(cmp),
                     'C': V.cindex(cmp.t.values, cmp[outcome].values, cmp[sc].values)})
Cdf = pd.DataFrame(rows)

dc = []
for outcome, lab in [('death_all', 'все причины'), ('death_cvd', 'ССЗ')]:
    b = V.boot_delta_c(cmp.t.values, cmp[outcome].values, cmp.LAI_age.values, cmp.phenoage.values,
                       cmp.strata.values, cmp.psu.values, n_boot=1000, seed=SEED)
    point = (V.cindex(cmp.t.values, cmp[outcome].values, cmp.LAI_age.values)
             - V.cindex(cmp.t.values, cmp[outcome].values, cmp.phenoage.values))
    lo, hi = np.percentile(b, [2.5, 97.5])
    dc.append({'исход': lab, 'dC': point, 'ci_lo': lo, 'ci_hi': hi,
               'не_хуже_PhenoAge': bool(lo > -0.02)})
DC = pd.DataFrame(dc)

hr, av = [], []
for outcome, lab in [('death_all', 'все причины'), ('death_cvd', 'ССЗ')]:
    for acc, aname in [('LAI_accel', 'LAI-ускорение'), ('phenoage_accel', 'PhenoAge-ускорение')]:
        h = V.hr_per_sd(cmp.t.values, cmp[outcome].values, cmp[acc].values, cmp.age.values, cmp.male.values)
        hr.append({'исход': lab, 'показатель': aname, 'HR_1SD': h[0], 'ci_lo': h[1], 'ci_hi': h[2], 'p': h[3]})
    stat, p, ll0, ll1 = V.lrt_added_value(cmp.t.values, cmp[outcome].values, cmp.age.values,
                                          cmp.male.values, cmp.phenoage_accel.values, cmp.LAI_accel.values)
    av.append({'исход': lab, 'LRT_chi2': stat, 'p': p, 'logLik_без_LAI': ll0, 'logLik_с_LAI': ll1})
HR, AV = pd.DataFrame(hr), pd.DataFrame(av)

# калибровка
tr = S[S.split == 'train'].copy(); tr['wn'] = tr.w / S.w.mean()
gam, dlt, bb = meta['A']['gamma'], meta['A']['delta'], meta['A']['b']
eta_tr = gam * tr.LAI_age.values + dlt * tr.male.values
def nll_a(a):
    return -np.sum(tr.wn.values * (tr.death_all.values * (a + bb * tr.t.values + eta_tr)
                                   - np.exp(a + eta_tr) * np.expm1(bb * tr.t.values) / bb))
a_hat = float(minimize_scalar(nll_a, bounds=(-20, 2), method='bounded').x)
te['pred10'] = 1 - np.exp(-np.exp(a_hat + gam * te.LAI_age.values + dlt * te.male.values)
                          * np.expm1(bb * 10) / bb)
te['dec'] = pd.qcut(te.pred10, 10, labels=False)
cal = []
for d_, g in te.groupby('dec'):
    km = KaplanMeierFitter().fit(g.t, g.death_all)
    cal.append({'дециль': int(d_) + 1, 'ожидаемая_10лет': float(g.pred10.mean()),
                'наблюдаемая_10лет': 1 - float(km.predict(10.0)), 'n': len(g)})
CAL = pd.DataFrame(cal)

sg = []
cmp2 = cmp.assign(agegrp=pd.cut(cmp.age, [29, 49, 64, 79], labels=['30–49', '50–64', '65–79']))
for name, col, vals in [('пол', 'male', [(0, 'женщины'), (1, 'мужчины')]),
                        ('возраст', 'agegrp', [(v, v) for v in ['30–49', '50–64', '65–79']]),
                        ('раса/этничность', 'race', [(float(v), f'RIDRETH1={int(v)}') for v in sorted(cmp.race.dropna().unique())]),
                        ('здоровая подгруппа', 'healthy', [(1, 'здоровые'), (0, 'остальные')])]:
    for v, lab in vals:
        g = cmp2[cmp2[col] == v]
        if len(g) < 100 or g.death_all.sum() < 10:
            continue
        sg.append({'разрез': name, 'группа': lab, 'n': len(g), 'смертей': int(g.death_all.sum()),
                   'C_LAI': V.cindex(g.t.values, g.death_all.values, g.LAI_age.values),
                   'C_PhenoAge': V.cindex(g.t.values, g.death_all.values, g.phenoage.values)})
SG = pd.DataFrame(sg)

dist = []
for lab, m in [('вся выборка', S.index.notna()), ('здоровая подгруппа', S.healthy == 1),
               ('ожирение (ИМТ>=30)', S.bmi >= 30), ('диабет', S.diabetes == 1)]:
    g = S[m]
    dist.append({'группа': lab, 'n': len(g), 'среднее': g.LAI_accel.mean(),
                 'SD': g.LAI_accel.std(), 'медиана': g.LAI_accel.median()})
DIST = pd.DataFrame(dist)

blk = [c for c in S.columns if c.startswith('blk_')]
BLK = pd.DataFrame({'блок': [b[4:] for b in blk], 'среднее_лет': [S[b].mean() for b in blk],
                    'доля_с_ненулевым_%': [100 * (S[b] > 0).mean() for b in blk]})
BLK['доля_суммы_%'] = 100 * BLK['среднее_лет'] / BLK['среднее_лет'].sum()
corr = float(cmp[['LAI_accel', 'phenoage_accel']].corr().iloc[0, 1])

S.to_pickle('lai_scored_clean.pkl')
for n, d in [('validaciya_C.csv', Cdf), ('validaciya_dC.csv', DC), ('validaciya_HR.csv', HR),
             ('validaciya_dobavochnaya.csv', AV), ('kalibrovka.csv', CAL), ('podgruppy.csv', SG),
             ('raspredelenie.csv', DIST), ('vklad_blokov.csv', BLK)]:
    d.to_csv(n, index=False, encoding='utf-8-sig')
json.dump({'corr_LAI_PhenoAge_accel': corr, 'a_baseline': a_hat,
           'n_test': len(te), 'n_cmp': len(cmp)}, open('validation_meta.json', 'w'), indent=1)
print('\n', Cdf.round(4).to_string(index=False))
print('\n', DC.round(4).to_string(index=False))
print('\n', HR.round(3).to_string(index=False))
print('\n', AV.round(4).to_string(index=False))
print('\nкорреляция ускорений:', round(corr, 3))
print('\n', BLK.round(3).to_string(index=False))
print('\n', DIST.round(2).to_string(index=False))
