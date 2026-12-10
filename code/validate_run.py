"""LAI-Б v1.0 — шаг 6 протокола: валидация на проверочных 30%."""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import validate as V, penalties as P
from scipy.optimize import minimize_scalar

S = pd.read_pickle('lai_scored.pkl')
meta = json.load(open('model_meta.json'))
te = S[S.split == 'test'].copy()
tr = S[S.split == 'train'].copy()
print(f'проверочная часть: {len(te)}, смертей {int(te.death_all.sum())}, ССЗ {int(te.death_cvd.sum())}')

# --- сравнение с PhenoAge только там, где PhenoAge без импутации
cmp = te[te.pheno_complete == 1].copy()
print(f'подвыборка для сравнения с PhenoAge: {len(cmp)}, смертей {int(cmp.death_all.sum())}')

rows = []
for outcome, lab in [('death_all', 'все причины'), ('death_cvd', 'ССЗ')]:
    for score, sname in [('LAI_age', 'LAI-возраст'), ('phenoage', 'PhenoAge'), ('age', 'паспортный возраст')]:
        c = V.cindex(cmp.t.values, cmp[outcome].values, cmp[score].values)
        rows.append({'исход': lab, 'показатель': sname, 'C': c, 'n': len(cmp)})
C = pd.DataFrame(rows)

# --- ΔC с бутстрепом по кластерам
dc = []
for outcome, lab in [('death_all', 'все причины'), ('death_cvd', 'ССЗ')]:
    b = V.boot_delta_c(cmp.t.values, cmp[outcome].values, cmp.LAI_age.values,
                       cmp.phenoage.values, cmp.strata.values, cmp.psu.values,
                       n_boot=1000, seed=20261105)
    point = (V.cindex(cmp.t.values, cmp[outcome].values, cmp.LAI_age.values)
             - V.cindex(cmp.t.values, cmp[outcome].values, cmp.phenoage.values))
    lo, hi = np.percentile(b, [2.5, 97.5])
    dc.append({'исход': lab, 'dC': point, 'ci_lo': lo, 'ci_hi': hi,
               'не_хуже_PhenoAge (нижняя > -0.02)': bool(lo > -0.02)})
DC = pd.DataFrame(dc)

# --- HR на 1 SD ускорения и добавочная ценность
hr, av = [], []
for outcome, lab in [('death_all', 'все причины'), ('death_cvd', 'ССЗ')]:
    for acc, aname in [('LAI_accel', 'LAI-ускорение'), ('phenoage_accel', 'PhenoAge-ускорение')]:
        h = V.hr_per_sd(cmp.t.values, cmp[outcome].values, cmp[acc].values,
                        cmp.age.values, cmp.male.values)
        hr.append({'исход': lab, 'показатель': aname, 'HR_1SD': h[0], 'ci_lo': h[1], 'ci_hi': h[2], 'p': h[3]})
    stat, p, ll0, ll1 = V.lrt_added_value(cmp.t.values, cmp[outcome].values, cmp.age.values,
                                          cmp.male.values, cmp.phenoage_accel.values, cmp.LAI_accel.values)
    c0 = V.cindex(cmp.t.values, cmp[outcome].values, cmp.phenoage_accel.values * 0 + cmp.phenoage.values)
    av.append({'исход': lab, 'LRT_chi2': stat, 'p': p, 'logLik_без_LAI': ll0, 'logLik_с_LAI': ll1})
HR, AV = pd.DataFrame(hr), pd.DataFrame(av)

# --- калибровка: подгоняем только базовую константу a при фиксированных прочих
def fit_a(d, eta, b):
    def nll(a):
        S_ = np.exp(a + eta) * np.expm1(b * d.t.values) / b
        return -np.sum(d.wn.values * (d.death_all.values * (a + b * d.t.values + eta) - S_))
    return float(minimize_scalar(nll, bounds=(-20, 2), method='bounded').x)

wmean = S.w.mean()
tr['wn'] = tr.w / wmean
gam, dlt, bb = meta['A']['gamma'], meta['A']['delta'], meta['A']['b']
# линейный предиктор восстанавливаем из LAI_raw: eta = gamma*(возраст + ускорение) + delta*муж
eta_tr = gam * tr.LAI_age.values + dlt * tr.male.values
a_hat = fit_a(tr, eta_tr, bb)
eta_te = gam * te.LAI_age.values + dlt * te.male.values
te['pred10'] = 1 - np.exp(-np.exp(a_hat + eta_te) * np.expm1(bb * 10) / bb)
te['dec'] = pd.qcut(te.pred10, 10, labels=False)
from lifelines import KaplanMeierFitter
cal = []
for dcl, g in te.groupby('dec'):
    km = KaplanMeierFitter().fit(g.t, g.death_all)
    obs = 1 - float(km.predict(10.0))
    cal.append({'дециль': int(dcl) + 1, 'ожидаемая_10лет': float(g.pred10.mean()),
                'наблюдаемая_10лет': obs, 'n': len(g)})
CAL = pd.DataFrame(cal)

# --- подгруппы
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

# --- распределение ускорения и вклад блоков
dist = []
for lab, m in [('вся выборка', S.index.notna()), ('здоровая подгруппа', S.healthy == 1),
               ('ожирение (ИМТ>=30)', S.bmi >= 30), ('диабет', S.diabetes == 1)]:
    g = S[m]
    dist.append({'группа': lab, 'n': len(g), 'среднее': g.LAI_accel.mean(),
                 'SD': g.LAI_accel.std(), 'медиана': g.LAI_accel.median()})
DIST = pd.DataFrame(dist)

blk = [c for c in S.columns if c.startswith('blk_')]
BLK = pd.DataFrame({'блок': [b[4:] for b in blk],
                    'среднее_лет': [S[b].mean() for b in blk],
                    'доля_с_ненулевым_%': [100 * (S[b] > 0).mean() for b in blk]})
BLK['доля_суммы_%'] = 100 * BLK['среднее_лет'] / BLK['среднее_лет'].sum()

corr = cmp[['LAI_accel', 'phenoage_accel']].corr().iloc[0, 1]

for n, d in [('validaciya_C.csv', C), ('validaciya_dC.csv', DC), ('validaciya_HR.csv', HR),
             ('validaciya_dobavochnaya.csv', AV), ('kalibrovka.csv', CAL),
             ('podgruppy.csv', SG), ('raspredelenie.csv', DIST), ('vklad_blokov.csv', BLK)]:
    d.to_csv(n, index=False, encoding='utf-8-sig')
json.dump({'corr_LAI_PhenoAge_accel': float(corr), 'a_baseline': a_hat,
           'n_test': len(te), 'n_cmp': len(cmp)}, open('validation_meta.json', 'w'), indent=1)

print('\n', C.round(4).to_string(index=False))
print('\n', DC.round(4).to_string(index=False))
print('\n', HR.round(3).to_string(index=False))
print('\n', AV.round(4).to_string(index=False))
print('\nкорреляция LAI-ускорения с PhenoAge-ускорением:', round(corr, 3))
print('\n', BLK.round(3).to_string(index=False))
print('\n', DIST.round(2).to_string(index=False))
