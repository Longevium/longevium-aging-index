"""LAI-Б v1.0 — шаг 5 протокола: модель пропорциональных рисков с базовым риском Гомперца.

Правдоподобие (псевдоправдоподобие с весами выборки w):
  eta_j = gamma*age_j + delta*male_j + sum_i beta_i * f_ij
  l = sum_j w_j [ d_j (a + b t_j + eta_j) - exp(a + eta_j) * (exp(b t_j) - 1)/b ] - lam * sum_i beta_i^2
Ограничения: beta_i >= 0. Штраф только на beta (не на a, b, gamma, delta).
"""
import numpy as np
from scipy.optimize import minimize

def _nll(par, F, age, male, t, d, w, lam):
    p = F.shape[1]
    a, b, gam, del_ = par[0], par[1], par[2], par[3]
    beta = par[4:]
    eta = gam * age + del_ * male + F @ beta
    bt = b * t
    E = np.expm1(bt) / b                      # (e^{bt}-1)/b, устойчиво при малом b
    S = np.exp(a + eta) * E
    ll = np.sum(w * (d * (a + bt + eta) - S)) - lam * np.sum(beta ** 2)

    r = w * (d - S)                            # общий множитель для a, eta
    g = np.empty_like(par)
    g[0] = np.sum(r)
    ebt = np.exp(bt)
    dEdb = (t * ebt * b - np.expm1(bt)) / b ** 2
    g[1] = np.sum(w * (d * t - np.exp(a + eta) * dEdb))
    g[2] = np.sum(r * age)
    g[3] = np.sum(r * male)
    g[4:] = F.T @ r - 2 * lam * beta
    return -ll, -g

def fit_gompertz(F, age, male, t, d, w, lam=0.0, x0=None, maxiter=5000, free_idx=()):
    """Возвращает dict с a, b, gamma, delta, beta (beta >= 0, кроме индексов free_idx:
    они оцениваются без ограничения знака — нужно для сплайновых базисов)."""
    p = F.shape[1]
    if x0 is None:
        x0 = np.r_[np.log(max(d.sum() / max(w.sum(), 1), 1e-6)) - 5.0, 0.08, 0.07, 0.3,
                   np.zeros(p)]
    bb = [(None, None) if i in set(free_idx) else (0.0, None) for i in range(p)]
    bounds = [(None, None), (1e-4, 1.0), (None, None), (None, None)] + bb
    res = minimize(_nll, x0, args=(F, age, male, t, d, w, lam), jac=True,
                   method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': maxiter, 'maxfun': 10 * maxiter, 'ftol': 1e-12, 'gtol': 1e-9})
    return {'a': res.x[0], 'b': res.x[1], 'gamma': res.x[2], 'delta': res.x[3],
            'beta': res.x[4:], 'loglik': -res.fun, 'ok': bool(res.success), 'x': res.x}

def loglik_only(par, F, age, male, t, d, w):
    return -_nll(par, F, age, male, t, d, w, 0.0)[0]

def cv_lambda(F, age, male, t, d, w, lams, strat, n_folds=10, seed=20261105):
    """10-кратная КВ на обучающей части; критерий — правдоподобие на отложенном фолде."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(t), dtype=int)
    for k in np.unique(strat):
        idx = np.where(strat == k)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % n_folds
    out = []
    for lam in lams:
        s = 0.0
        for f in range(n_folds):
            tr, te = fold != f, fold == f
            m = fit_gompertz(F[tr], age[tr], male[tr], t[tr], d[tr], w[tr], lam)
            s += loglik_only(m['x'], F[te], age[te], male[te], t[te], d[te], w[te])
        out.append((lam, s))
    best = max(out, key=lambda z: z[1])[0]
    return best, out

def cluster_bootstrap(F, age, male, t, d, w, lam, strata, psu, n_boot=200, seed=20261105):
    """Бутстреп по кластерам SDMVSTRA x SDMVPSU: внутри страты PSU тянутся с возвращением."""
    rng = np.random.default_rng(seed)
    key = strata.astype(np.int64) * 100 + psu.astype(np.int64)
    uniq_str = np.unique(strata)
    by_str = {s: np.unique(key[strata == s]) for s in uniq_str}
    idx_by_key = {k: np.where(key == k)[0] for k in np.unique(key)}
    betas = []
    for _ in range(n_boot):
        take = []
        for s in uniq_str:
            ps = by_str[s]
            if len(ps) < 2:
                take.append(np.concatenate([idx_by_key[p] for p in ps])); continue
            draw = rng.choice(ps, size=len(ps), replace=True)
            take.append(np.concatenate([idx_by_key[p] for p in draw]))
        ii = np.concatenate(take)
        m = fit_gompertz(F[ii], age[ii], male[ii], t[ii], d[ii], w[ii], lam)
        betas.append(np.r_[m['gamma'], m['beta']])
    return np.array(betas)

def rubin(est_list, var_list):
    """Объединение по правилам Рубина. Возвращает оценку,общую дисперсию и FMI."""
    Q = np.array(est_list); U = np.array(var_list)
    m = len(Q)
    qbar = Q.mean(axis=0)
    ubar = U.mean(axis=0)
    B = Q.var(axis=0, ddof=1) if m > 1 else np.zeros_like(qbar)
    T = ubar + (1 + 1 / m) * B
    fmi = np.where(T > 0, (1 + 1 / m) * B / T, 0.0)
    return qbar, T, fmi
