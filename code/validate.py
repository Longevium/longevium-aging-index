"""LAI-Б v1.0 — шаг 6 протокола: PhenoAge (Levine 2018) и метрики валидации."""
import numpy as np, pandas as pd
import statsmodels.api as sm
from lifelines.utils import concordance_index

G_GOMP = 0.0076927

def phenoage(alb_gl, cr_umol, glu_mmol, crp_mgdl, lymph_pct, mcv, rdw, alp, wbc, age):
    """Оригинальная формула Levine 2018, без переобучения."""
    crp = np.maximum(crp_mgdl, 1e-3)          # ln(CRP); значения ниже предела детекции подпёрты
    xb = (-19.907 - 0.0336 * alb_gl + 0.0095 * cr_umol + 0.1953 * glu_mmol
          + 0.0954 * np.log(crp) - 0.0120 * lymph_pct + 0.0268 * mcv
          + 0.3306 * rdw + 0.00188 * alp + 0.0554 * wbc + 0.0804 * age)
    M = 1 - np.exp(-np.exp(xb) * (np.exp(120 * G_GOMP) - 1) / G_GOMP)
    M = np.clip(M, 1e-12, 1 - 1e-12)
    return 141.50225 + np.log(-0.00553 * np.log(1 - M)) / 0.090165

def resid_accel(y, age):
    """Ускорение = остаток регрессии y на возраст."""
    X = sm.add_constant(np.asarray(age, float))
    ok = np.isfinite(y) & np.isfinite(age)
    r = np.full(len(y), np.nan)
    fit = sm.OLS(np.asarray(y, float)[ok], X[ok]).fit()
    r[ok] = np.asarray(y, float)[ok] - fit.predict(X[ok])
    return r

def cindex(t, d, score):
    """C-индекс Харрелла; score — предиктор РИСКА (больше = раньше событие)."""
    ok = np.isfinite(t) & np.isfinite(d) & np.isfinite(score)
    return concordance_index(t[ok], -score[ok], d[ok].astype(bool))

def boot_delta_c(t, d, s1, s2, strata, psu, n_boot=1000, seed=20261105):
    """Бутстреп по кластерам для разности C-индексов (s1 - s2)."""
    rng = np.random.default_rng(seed)
    key = strata.astype(np.int64) * 100 + psu.astype(np.int64)
    uniq_str = np.unique(strata)
    by_str = {s: np.unique(key[strata == s]) for s in uniq_str}
    idx_by_key = {k: np.where(key == k)[0] for k in np.unique(key)}
    out = np.empty(n_boot)
    for i in range(n_boot):
        take = []
        for s in uniq_str:
            ps = by_str[s]
            draw = ps if len(ps) < 2 else rng.choice(ps, size=len(ps), replace=True)
            take.append(np.concatenate([idx_by_key[p] for p in draw]))
        ii = np.concatenate(take)
        out[i] = cindex(t[ii], d[ii], s1[ii]) - cindex(t[ii], d[ii], s2[ii])
    return out

def hr_per_sd(t, d, accel, age, male):
    """HR на 1 SD ускорения с поправкой на возраст и пол (Cox)."""
    from lifelines import CoxPHFitter
    z = (accel - np.nanmean(accel)) / np.nanstd(accel)
    df = pd.DataFrame({'t': t, 'd': d, 'z': z, 'age': age, 'male': male}).dropna()
    cph = CoxPHFitter().fit(df, 't', 'd')
    s = cph.summary.loc['z']
    return float(s['exp(coef)']), float(s['exp(coef) lower 95%']), float(s['exp(coef) upper 95%']), float(s['p'])

def lrt_added_value(t, d, age, male, pheno_accel, lai_accel):
    """Тест отношения правдоподобия: добавляет ли LAI-ускорение сверх PhenoAge-ускорения."""
    from lifelines import CoxPHFitter
    df = pd.DataFrame({'t': t, 'd': d, 'age': age, 'male': male,
                       'pa': pheno_accel, 'la': lai_accel}).dropna()
    m0 = CoxPHFitter().fit(df[['t', 'd', 'age', 'male', 'pa']], 't', 'd')
    m1 = CoxPHFitter().fit(df, 't', 'd')
    from scipy.stats import chi2
    stat = 2 * (m1.log_likelihood_ - m0.log_likelihood_)
    return float(stat), float(chi2.sf(stat, 1)), m0.log_likelihood_, m1.log_likelihood_

def wls_center(lai_raw, age, male, w):
    """Центрирование по здоровой подгруппе: LAI_raw ~ a0 + a1*age + a2*male, взвешенно."""
    X = sm.add_constant(np.column_stack([np.asarray(age, float), np.asarray(male, float)]))
    y = np.asarray(lai_raw, float)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1) & np.isfinite(w)
    fit = sm.WLS(y[ok], X[ok], weights=np.asarray(w, float)[ok]).fit()
    return dict(a0=float(fit.params[0]), a1=float(fit.params[1]), a2=float(fit.params[2]))
