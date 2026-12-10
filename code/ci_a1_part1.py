"""A1: cluster-bootstrap 95% CI for C-indices. Each item is written as soon as it finishes."""
import numpy as np, pandas as pd, json, os, sys
sys.path.append(os.getcwd())
import validate as V
from lifelines import CoxPHFitter
import warnings; warnings.filterwarnings('ignore')

SEED, NB = 20261105, 1000
S = pd.read_parquet('scores_v11.parquet')

def mark(key, files):
    p = json.load(open('progress_v11.json'))
    p[key]['status'] = 'done'; p[key]['files'] = files
    json.dump(p, open('progress_v11.json', 'w'), indent=1, ensure_ascii=False)

def boot_idx(strata, psu, n_boot, seed):
    rng = np.random.default_rng(seed)
    key = strata.astype(np.int64) * 100 + psu.astype(np.int64)
    uniq = np.unique(strata)
    by = {s: np.unique(key[strata == s]) for s in uniq}
    idx = {k: np.where(key == k)[0] for k in np.unique(key)}
    for _ in range(n_boot):
        take = []
        for s in uniq:
            ps = by[s]
            draw = ps if len(ps) < 2 else rng.choice(ps, size=len(ps), replace=True)
            take.append(np.concatenate([idx[p] for p in draw]))
        yield np.concatenate(take)

def ci_scores(d, cols, outcome, n_boot=NB, seed=SEED):
    """C-index + percentile CI for each column in cols."""
    t, e = d.t.values, d[outcome].values
    point = {c: V.cindex(t, e, d[c].values) for c in cols}
    draws = {c: [] for c in cols}
    for ii in boot_idx(d.strata.values, d.psu.values, n_boot, seed):
        tt, ee = t[ii], e[ii]
        if ee.sum() < 5: continue
        for c in cols:
            draws[c].append(V.cindex(tt, ee, d[c].values[ii]))
    rows = []
    for c in cols:
        a = np.array(draws[c]); lo, hi = np.percentile(a, [2.5, 97.5])
        rows.append({'score': c, 'C': point[c], 'CI_low': lo, 'CI_high': hi, 'n_boot': len(a)})
    return pd.DataFrame(rows)

def cox_lp(d, extra, outcome):
    """Linear predictor of a Cox model on age, sex and the given accelerations."""
    X = pd.DataFrame({'t': d.t.values, 'e': d[outcome].values,
                      'age': d.age.values, 'male': d.male.values})
    for k, v in extra.items(): X[k] = v
    c = CoxPHFitter().fit(X, 't', 'e')
    return c.predict_partial_hazard(X).values

# ---------------- A1.1 Table 3a ----------------
if not os.path.exists('tables_en/Table_3a_discrimination_CI.csv'):
    te = S[(S.split == 'test') & (S.pheno_complete == 1)].copy().reset_index(drop=True)
    te['pheno_acc'] = V.resid_accel(te.phenoage.values, te.age.values)
    te['lai_acc'] = V.resid_accel(te.LAI_s2.values, te.age.values)
    out = []
    for oc, lab in [('death_all', 'all-cause'), ('death_cvd', 'CVD')]:
        te['cox_pheno'] = cox_lp(te, {'pheno_acc': te.pheno_acc.values}, oc)
        te['cox_pheno_lai'] = cox_lp(te, {'pheno_acc': te.pheno_acc.values,
                                          'lai_acc': te.lai_acc.values}, oc)
        cols = ['LAI_s2', 'phenoage', 'age', 'cox_pheno', 'cox_pheno_lai']
        r = ci_scores(te, cols, oc)
        r['outcome'] = lab; r['n'] = len(te); r['events'] = int(te[oc].sum())
        out.append(r)
        print(f'3a {lab} done', flush=True)
    T = pd.concat(out, ignore_index=True)
    T['measure'] = T.score.map({'LAI_s2': 'LAI age', 'phenoage': 'PhenoAge',
        'age': 'chronological age', 'cox_pheno': 'Cox model: PhenoAge acceleration',
        'cox_pheno_lai': 'Cox model: PhenoAge + LAI acceleration'})
    T[['outcome','measure','n','events','C','CI_low','CI_high','n_boot']].to_csv(
        'tables_en/Table_3a_discrimination_CI.csv', index=False)
    mark('A1_table3a', ['tables_en/Table_3a_discrimination_CI.csv'])
    print(T[['outcome','measure','C','CI_low','CI_high']].round(4).to_string(index=False), flush=True)

# ---------------- A1.5 leakage figure data ----------------
if not os.path.exists('tables_en/Table_S20_leakage_C_CI.csv'):
    te = S[(S.split == 'test') & (S.pheno_complete == 1)].copy().reset_index(drop=True)
    r = ci_scores(te, ['LAI_s1', 'LAI_s1_nogrip', 'LAI_s2', 'LAI_s2_nogrip', 'phenoage'], 'death_all')
    r['sample'] = 'test split with PhenoAge available (n = 8,594)'
    g = S[(S.split == 'test') & S.cycle.isin([2011, 2013]) & S.grip.notna()].copy().reset_index(drop=True)
    r2 = ci_scores(g, ['LAI_s2', 'LAI_s2_nogrip'], 'death_all')
    r2['sample'] = f'2011-2014 with measured grip (n = {len(g):,})'
    L = pd.concat([r, r2], ignore_index=True)
    L['label'] = L.score.map({'LAI_s1': 'LAI, scheme 1 (outcome in imputation)',
        'LAI_s1_nogrip': 'LAI without grip, scheme 1', 'LAI_s2': 'LAI, scheme 2 (no outcome)',
        'LAI_s2_nogrip': 'LAI without grip, scheme 2', 'phenoage': 'PhenoAge'})
    L.to_csv('tables_en/Table_S20_leakage_C_CI.csv', index=False)
    mark('A1_leakage', ['tables_en/Table_S20_leakage_C_CI.csv'])
    print(L[['sample','label','C','CI_low','CI_high']].round(4).to_string(index=False), flush=True)
print('A1 part 1 DONE', flush=True)
