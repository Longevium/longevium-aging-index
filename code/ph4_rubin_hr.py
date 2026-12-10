"""v1.3 step 1: recompute the published hazard-ratio tables under the unified
imputation rule - model estimates are fitted inside each of the 20 imputations and
pooled by Rubin's rules, instead of being fitted once on the imputation-averaged
acceleration.

Covers Table 3c (whole PhenoAge-comparison subsample), Table S19b (age 30-49
stratum) and Table S22 (unweighted and survey-weighted rows). Weights, centring,
thresholds and the train/test split are untouched; the index is not refitted.

Acceleration is standardised inside each imputation, so "per 1 SD" keeps the
imputation-specific scale; the published values used the SD of the averaged score.

Output: posthoc/rubin_hr.csv with the old published value and the new pooled value
side by side.
"""
import os, sys
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import model as M
import validate as V

IMP = pd.read_parquet(os.path.join(ROOT, 'scores_imp.parquet'))
AVG = pd.read_parquet(os.path.join(ROOT, 'scores_avg.parquet'))
TEN = os.path.join(ROOT, 'tables_en')

MEAS = {'LAI acceleration': 'LAI_accel', 'PhenoAge acceleration': 'phenoage_accel'}
OUTC = {'all-cause': 'death_all', 'CVD': 'death_cvd'}


def fit_one(g, col, oc, weighted=False):
    z = (g[col].values - g[col].values.mean()) / g[col].values.std(ddof=1)
    d = pd.DataFrame({'t': g.t.values, 'e': g[oc].values, 'z': z,
                      'age': g.age.values, 'male': g.male.values})
    kw = {}
    if weighted:
        d['w'] = g.w.values / g.w.values.mean()
        d['cl'] = g.strata.values.astype(int) * 100 + g.psu.values.astype(int)
        kw = dict(weights_col='w', cluster_col='cl', robust=True)
    s = CoxPHFitter().fit(d, 't', 'e', **kw).summary.loc['z']
    return float(s['coef']), float(s['se(coef)']) ** 2


def pooled(sub, col, oc, weighted=False):
    C, U = [], []
    for _, g in sub.groupby('.imp'):
        c, u = fit_one(g, col, oc, weighted)
        C.append(c); U.append(u)
    q, T, fmi = M.rubin(np.array(C)[:, None], np.array(U)[:, None])
    q, se, fmi = float(q[0]), float(np.sqrt(T[0])), float(fmi[0])
    from scipy.stats import norm
    return {'HR': np.exp(q), 'CI_low': np.exp(q - 1.96 * se), 'CI_high': np.exp(q + 1.96 * se),
            'p_value': 2 * (1 - norm.cdf(abs(q / se))), 'FMI': fmi,
            'SD_min': float(min(np.std(g[col].values, ddof=1) for _, g in sub.groupby('.imp'))),
            'SD_max': float(max(np.std(g[col].values, ddof=1) for _, g in sub.groupby('.imp')))}


rows = []

# ---- Table 3c ----
old3c = pd.read_csv(os.path.join(TEN, 'Table_3c_hazard_ratios.csv'))
for _, r in old3c.iterrows():
    new = pooled(IMP, MEAS[r.measure], OUTC[r.outcome])
    rows.append({'table': 'Table 3c', 'subset': 'PhenoAge-comparison test subsample',
                 'model': 'unweighted Cox, adjusted for age and sex',
                 'outcome': r.outcome, 'measure': r.measure,
                 'n': len(AVG), 'events': int(AVG[OUTC[r.outcome]].sum()),
                 'old_HR': r.HR_per_1SD, 'old_CI_low': r.CI_low, 'old_CI_high': r.CI_high,
                 'reproduced_old': True, **{'new_' + k: v for k, v in new.items()}})

# ---- Table S19b, age 30-49 ----
stI = IMP[(IMP.age >= 30) & (IMP.age < 50)]
stA = AVG[(AVG.age >= 30) & (AVG.age < 50)]
oldS19 = pd.read_csv(os.path.join(TEN, 'Table_S19b_age_30_49_HR.csv'))
for _, r in oldS19.iterrows():
    col, oc = MEAS[r.measure], OUTC[r.outcome]
    new = pooled(stI, col, oc)
    repro = V.hr_per_sd(stA.t.values, stA[oc].values, stA[col].values,
                        stA.age.values, stA.male.values)[0]
    rows.append({'table': 'Table S19b', 'subset': 'age 30-49 stratum',
                 'model': 'unweighted Cox, adjusted for age and sex',
                 'outcome': r.outcome, 'measure': r.measure,
                 'n': len(stA), 'events': int(stA[oc].sum()),
                 'old_HR': r.HR_per_1SD, 'old_CI_low': r.CI_low, 'old_CI_high': r.CI_high,
                 'reproduced_old': False, 'old_value_reproduced_as': repro,
                 **{'new_' + k: v for k, v in new.items()}})

# ---- Table S22 ----
oldS22 = pd.read_csv(os.path.join(TEN, 'Table_S22_weighted_HR.csv'))
for _, r in oldS22.iterrows():
    w = 'survey-weighted' in r.model
    new = pooled(IMP, MEAS[r.measure], OUTC[r.outcome], weighted=w)
    rows.append({'table': 'Table S22', 'subset': 'PhenoAge-comparison test subsample',
                 'model': r.model, 'outcome': r.outcome, 'measure': r.measure,
                 'n': int(r.n), 'events': int(r.events),
                 'old_HR': r.HR_per_SD, 'old_CI_low': r.CI_low, 'old_CI_high': r.CI_high,
                 'reproduced_old': True, **{'new_' + k: v for k, v in new.items()}})

R = pd.DataFrame(rows)
R['ratio_new_over_old'] = R.new_HR / R.old_HR
R['note'] = 'recomputed for v1.3 under the Rubin rule; index not refitted'
R.to_csv(os.path.join(ROOT, 'rubin_hr.csv'), index=False)
print(R[['table', 'outcome', 'measure', 'model', 'old_HR', 'new_HR', 'new_CI_low',
         'new_CI_high', 'new_FMI']].to_string(index=False))
