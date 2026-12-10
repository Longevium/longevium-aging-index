"""v1.3 step 1b: pool the likelihood-ratio test of Table 3d across the 20
imputations by the D3 method of Meng and Rubin (Biometrika 1992).

D3 needs the Cox partial log-likelihood evaluated at the POOLED coefficient
vector, which lifelines does not expose, so the Efron partial log-likelihood is
implemented here and checked against lifelines' own value at the maximum before
it is used.

Reported alongside D3: the Rubin-Wald test of the same single coefficient (the
D2-type fallback), so the two agree or disagree in plain sight. The C-indices of
the combined models are carried over from Table 3d unchanged, as agreed.

Output: posthoc/d3_lrt.csv
"""
import os, sys
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import f as fdist, norm
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import model as M

BASE = ['age', 'male', 'phenoage_accel']
FULL = BASE + ['LAI_accel']


def cox_loglik_efron(t, e, X, beta):
    """Efron partial log-likelihood of a Cox model at an arbitrary beta."""
    eta = X @ beta
    o = np.argsort(t, kind='mergesort')
    ts, es, et = t[o], e[o], eta[o]
    ex = np.exp(et)
    rev = np.cumsum(ex[::-1])[::-1]              # rev[i] = sum of ex[i:]
    uniq = np.unique(ts[es == 1])
    start = np.searchsorted(ts, uniq, side='left')
    S_R = rev[start]
    ev = es == 1
    pos = np.searchsorted(uniq, ts[ev])
    S_D = np.bincount(pos, weights=ex[ev], minlength=len(uniq))
    sum_eta = np.bincount(pos, weights=et[ev], minlength=len(uniq))
    d = np.bincount(pos, minlength=len(uniq))
    ll = sum_eta.sum()
    for j in range(len(uniq)):
        l = np.arange(d[j])
        ll -= np.log(S_R[j] - (l / d[j]) * S_D[j]).sum()
    return float(ll)


def fit(df, cols, oc):
    d = pd.DataFrame({'t': df.t.values, 'e': df[oc].values})
    for c in cols:
        d[c] = df[c].values
    cph = CoxPHFitter().fit(d, 't', 'e')
    return cph, cph.params_[cols].values


if __name__ == '__main__':
    IMP = pd.read_parquet(os.path.join(ROOT, 'scores_imp.parquet'))
    AVG = pd.read_parquet(os.path.join(ROOT, 'scores_avg.parquet'))
    OLD = pd.read_csv(os.path.join(ROOT, 'tables_en', 'Table_3d_added_value.csv'))

    # --- verification of the hand-written partial log-likelihood ---
    cph, b = fit(AVG, FULL, 'death_all')
    mine = cox_loglik_efron(AVG.t.values, AVG.death_all.values, AVG[FULL].values, b)
    print(f'loglik check: lifelines {cph.log_likelihood_:.6f}  own {mine:.6f}  '
          f'diff {mine - cph.log_likelihood_:+.2e}')
    assert abs(mine - cph.log_likelihood_) < 1e-6

    rows = []
    for oc, lab in [('death_all', 'all-cause'), ('death_cvd', 'CVD')]:
        imps = sorted(IMP['.imp'].unique())
        Mn = len(imps)
        b1, b0, l1, l0, cf, vf = [], [], [], [], [], []
        data = {}
        for im in imps:
            g = IMP[IMP['.imp'] == im]
            data[im] = (g.t.values, g[oc].values, g[FULL].values, g[BASE].values)
            c1, p1 = fit(g, FULL, oc)
            c0, p0 = fit(g, BASE, oc)
            b1.append(p1); b0.append(p0)
            l1.append(c1.log_likelihood_); l0.append(c0.log_likelihood_)
            s = c1.summary.loc['LAI_accel']
            cf.append(float(s['coef'])); vf.append(float(s['se(coef)']) ** 2)
        b1, b0 = np.array(b1), np.array(b0)
        bar1, bar0 = b1.mean(axis=0), b0.mean(axis=0)

        d_bar = np.mean([2 * (l1[i] - l0[i]) for i in range(Mn)])
        d_til = np.mean([2 * (cox_loglik_efron(*data[im][:3], bar1)
                              - cox_loglik_efron(data[im][0], data[im][1], data[im][3], bar0))
                         for im in imps])
        k = 1
        r_raw = ((Mn + 1) / (k * (Mn - 1))) * (d_bar - d_til)
        r_L = max(r_raw, 0.0)
        D3 = d_til / (k * (1 + r_L))
        a = k * (Mn - 1)
        nu = (4 + (a - 4) * (1 + (1 - 2 / a) / r_L) ** 2) if (a > 4 and r_L > 0) else \
             (a * (1 + 1 / k) * (1 + 1 / r_L) ** 2 / 2 if r_L > 0 else np.inf)
        p3 = float(fdist.sf(D3, k, nu))

        # Rubin-Wald (D2-type) cross-check on the same single coefficient
        q, T, fmi = M.rubin(np.array(cf)[:, None], np.array(vf)[:, None])
        q, se, fmi = float(q[0]), float(np.sqrt(T[0])), float(fmi[0])
        W = (q / se) ** 2
        old = OLD[OLD.outcome == lab].iloc[0]
        rows.append({'outcome': lab, 'test': 'LAI acceleration added to age + sex + PhenoAge acceleration',
                     'old_LRT_chi2': old.LRT_chi2, 'old_p_value': old.p_value,
                     'old_method': 'single LRT on imputation-averaged acceleration',
                     'new_method': 'D3 (Meng-Rubin) pooled likelihood-ratio test',
                     'D3_statistic': D3, 'df1': k, 'df2': nu, 'new_p_value': p3,
                     'd_bar': d_bar, 'd_tilde': d_til, 'r_L_raw': r_raw, 'r_L_used': r_L,
                     'Wald_chi2_RubinD2': W, 'Wald_p_value': float(norm.sf(abs(q / se)) * 2),
                     'FMI_LAI_coef': fmi, 'imputations': Mn,
                     'C_PhenoAge_model': old.C_PhenoAge_model,
                     'C_PhenoAge_plus_LAI': old.C_PhenoAge_plus_LAI,
                     'C_note': 'carried over from Table 3d v1.2, unchanged'})
        print(f'{lab}: d_bar {d_bar:.3f} d_tilde {d_til:.3f} r_L {r_raw:+.4f} '
              f'D3 {D3:.3f} on F(1,{nu:.1f}) p {p3:.3e} | Wald {W:.3f} '
              f'p {norm.sf(abs(q/se))*2:.3e}')

    pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'd3_lrt.csv'), index=False)
