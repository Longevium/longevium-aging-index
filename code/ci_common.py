import numpy as np, pandas as pd, json, os, sys
sys.path.append(os.getcwd())
import validate as V
import warnings; warnings.filterwarnings('ignore')
SEED, NB = 20261105, 1000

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
