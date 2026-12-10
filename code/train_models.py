"""LAI-Б v1.0 — шаг 5 протокола: обучение моделей A и B, объединение по Рубину.

Модель A — смертность от всех причин, признаки с исходом «все причины».
Модель B — ССЗ-смертность (прочие смерти = цензурирование); признаки модели A входят
           ТОЛЬКО как поправка, их коэффициенты из B в индекс не берутся.
Веса выборки нормированы на среднее 1 (масштаб поглощается lambda); это не меняет
точку максимума непенализованной части, но делает задачу численно обусловленной.
"""
import numpy as np, pandas as pd, json, sys, os, time
from concurrent.futures import ThreadPoolExecutor
sys.path.append(os.getcwd())
import model, penalties as P
from build_dataset import egfr_ckdepi2021

SEED = 20261105
N_BOOT = 100          # бутстреп-повторов на каждый импутированный набор
LAMS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
CV_IMPS = 5           # наборов для подбора lambda (усреднение КВ-кривой)

def load():
    import pyarrow.parquet as pq
    D = pd.read_pickle('lai_analytic.pkl')
    L = pq.read_table('mice_long.parquet').to_pandas()
    KEY = D[['SEQN','cycle','t','death_all','death_cvd','w','strata','psu','wtsaf','split']]
    L = L.drop(columns=['death_all','split']).merge(KEY, on=['SEQN','cycle'], how='left')
    for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']:
        L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    FC = json.load(open('frozen_constants.json'))
    F = P.compute_penalties(L, FC['winsor'], FC['grip_ref'])
    L = pd.concat([L.reset_index(drop=True), F.reset_index(drop=True)], axis=1)
    L['wn'] = L['w'] / D['w'].mean()
    return D, L

def arrays(d, feats, outcome):
    return (d[feats].values, d['age'].values, d['male'].values, d['t'].values,
            d[outcome].values, d['wn'].values)

def _task(args):
    """Точечная оценка + кластерный бутстреп для одного импутированного набора."""
    imp, feats, outcome, lam, cols = args
    d = pd.read_pickle(f'.tmp_imp/{imp}.pkl')
    F, age, male, t, dd, w = arrays(d, feats, outcome)
    m = model.fit_gompertz(F, age, male, t, dd, w, lam)
    bs = model.cluster_bootstrap(F, age, male, t, dd, w, lam,
                                 d['strata'].values, d['psu'].values,
                                 n_boot=N_BOOT, seed=SEED + imp)
    return imp, np.r_[m['gamma'], m['beta']], bs.var(axis=0, ddof=1), m['b'], m['delta'], m['ok']

def run_model(L, feats, outcome, tag):
    tr = L[L.split == 'train']
    # ---- подбор lambda: 10-кратная КВ, усреднение по CV_IMPS наборам
    cv_tot = np.zeros(len(LAMS))
    for imp in range(1, CV_IMPS + 1):
        d = tr[tr['.imp'] == imp]
        F, age, male, t, dd, w = arrays(d, feats, outcome)
        strat = (d['cycle'].astype(str) + '_' + d[outcome].astype(int).astype(str)).values
        _, curve = model.cv_lambda(F, age, male, t, dd, w, LAMS, strat, seed=SEED)
        cv_tot += np.array([c[1] for c in curve])
    lam = LAMS[int(np.argmax(cv_tot))]
    print(f'[{tag}] lambda = {lam}  (КВ-кривая: '
          f'{", ".join(f"{l}:{v/CV_IMPS:.1f}" for l, v in zip(LAMS, cv_tot))})', flush=True)

    # ---- по одному файлу на набор, чтобы воркеры не тащили весь массив
    os.makedirs('.tmp_imp', exist_ok=True)
    cols = feats + ['age','male','t',outcome,'wn','strata','psu']
    for imp in sorted(tr['.imp'].unique()):
        tr[tr['.imp'] == imp][cols].to_pickle(f'.tmp_imp/{imp}.pkl')

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=7) as ex:
        res = list(ex.map(_task, [(i, feats, outcome, lam, cols)
                                  for i in sorted(tr['.imp'].unique())]))
    print(f'[{tag}] {len(res)} наборов x ({1}+{N_BOOT}) подгонок за '
          f'{(time.time()-t0)/60:.1f} мин', flush=True)

    res.sort(key=lambda z: z[0])
    Q = np.array([r[1] for r in res]); U = np.array([r[2] for r in res])
    qbar, T, fmi = model.rubin(Q, U)
    gamma, beta = qbar[0], qbar[1:]
    se = np.sqrt(T)
    out = pd.DataFrame({
        'признак': feats,
        'beta': beta,
        'se': se[1:],
        'ci_lo': np.maximum(beta - 1.96 * se[1:], 0.0),
        'ci_hi': beta + 1.96 * se[1:],
        'fmi': fmi[1:],
        'лет_на_единицу': beta / gamma,
    })
    meta = {'lambda': lam, 'gamma': float(gamma), 'gamma_se': float(se[0]),
            'gamma_fmi': float(fmi[0]), 'b': float(np.mean([r[3] for r in res])),
            'delta': float(np.mean([r[4] for r in res])),
            'сошлись': int(sum(r[5] for r in res))}
    return out, meta

if __name__ == '__main__':
    D, L = load()
    A, metaA = run_model(L, P.FEAT_ALL, 'death_all', 'модель A')
    B, metaB = run_model(L, P.FEAT_CVD + P.FEAT_ALL, 'death_cvd', 'модель B')

    # из модели B в индекс идут только ССЗ-признаки
    B_idx = B[B['признак'].isin(P.FEAT_CVD)].copy()
    B_idx['лет_на_единицу'] = B_idx['beta'] / metaB['gamma']

    # внешний вес не-ЛПВП (CTT): beta_ext = ln(1/0.78) * 10/38.67
    beta_ext = np.log(1 / 0.78) * 10 / 38.67
    ext = pd.DataFrame([{'признак': 'nonhdl_high', 'beta': beta_ext, 'se': np.nan,
                         'ci_lo': np.nan, 'ci_hi': np.nan, 'fmi': np.nan,
                         'лет_на_единицу': beta_ext / metaB['gamma']}])

    A['исход'] = 'все причины'; B_idx['исход'] = 'ССЗ'; ext['исход'] = 'внешний (CTT)'
    W = pd.concat([A, B_idx, ext], ignore_index=True)
    W.to_csv('vesa_LAI_B.csv', index=False, encoding='utf-8-sig')
    B.to_csv('model_B_full_coefs.csv', index=False, encoding='utf-8-sig')
    json.dump({'A': metaA, 'B': metaB, 'beta_ext_nonhdl': beta_ext},
              open('model_meta.json', 'w'), ensure_ascii=False, indent=1)
    print('\ngamma_all =', round(metaA['gamma'], 5), ' gamma_cv =', round(metaB['gamma'], 5))
    print(W[['признак','исход','beta','ci_lo','ci_hi','fmi','лет_на_единицу']].round(4).to_string(index=False))
