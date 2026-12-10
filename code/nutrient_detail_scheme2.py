"""B12 and folate: dose-response with 95% CI, HR at fixed points, below-threshold burden.

Exploratory analysis for the clinical version of the index. The main LAI-B model is NOT changed:
thresholds stay frozen. Associations are estimated on the MICE datasets that include the outcome
(same scheme as the weights) and on the FULL analytic cohort — this is an association question,
not a held-out prediction question.

Model: Cox proportional hazards, restricted cubic spline (4 knots) on ln(nutrient),
adjusted for age, sex and the remaining frozen LAI-B penalties; NHANES MEC weights;
design-robust variance with clustering on SDMVSTRA x SDMVPSU. Pooled across m = 20 by Rubin.
"""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import penalties as P
from lifelines import CoxPHFitter
import warnings; warnings.filterwarnings('ignore')

pos = lambda x: np.maximum(x, 0.0)
KNOT_Q = [0.05, 0.35, 0.65, 0.95]
NUT = {
 'b12':        dict(pen='b12_low',    thr=180.0, unit='pg/mL (= ng/L)',
                    pts=[150, 250, 400, 800, 1200], label='Vitamin B12'),
 'folate_ngml':dict(pen='folate_low', thr=4.0,  unit='ng/mL',
                    pts=[3, 6, 10, 20, 40],        label='Serum folate'),
}

def rcs(x, k):
    k = np.asarray(k, float); t1, tk1, tk = k[0], k[-2], k[-1]
    out = [x]
    for j in range(len(k) - 2):
        kj = k[j]
        out.append((pos(x - kj) ** 3 - pos(x - tk1) ** 3 * (tk - kj) / (tk - tk1)
                    + pos(x - tk) ** 3 * (tk1 - kj) / (tk - tk1)) / (tk - t1) ** 2)
    return np.column_stack(out)

def rubin_cov(betas, covs):
    m = len(betas)
    qbar = np.mean(betas, axis=0)
    ubar = np.mean(covs, axis=0)
    B = np.cov(np.array(betas).T, ddof=1) if m > 1 else np.zeros_like(ubar)
    return qbar, ubar + (1 + 1 / m) * B

def run(nut, variant, L, knots):
    cfg = NUT[nut]
    # v1.0 без витамина B6: b6_low в модель не входит
    other = [f for f in P.FEAT_ALL if f not in (cfg['pen'], 'b6_low')]
    betas, covs = [], []
    for imp, g in L.groupby('.imp'):
        d = g.copy()
        if variant == 'excl_2y':
            d = d[~((d.t < 2) & (d.death_all == 1))]
        B = rcs(np.log(d[nut].values), knots)
        X = pd.DataFrame({f's{j}': B[:, j] for j in range(B.shape[1])}, index=d.index)
        X['age'] = d.age.values; X['male'] = d.male.values
        for f in other:
            X[f] = d[f].values
        if variant == 'supp_adj':
            X['supp'] = d.supp_any.values
        X['t'] = d.t.values; X['e'] = d.death_all.values
        X['w'] = (d.wn_fol.values if nut == 'folate_ngml' else d.wn.values)
        X['clu'] = (d.strata.values.astype(np.int64) * 100 + d.psu.values.astype(np.int64))
        X = X.dropna()
        pen = 0.01 if variant == 'supp_adj' else 1e-6
        cph = CoxPHFitter(penalizer=pen)
        cph.fit(X, 't', 'e', weights_col='w', cluster_col='clu', robust=True,
                fit_options={'step_size': 0.5, 'max_steps': 200})
        sp = [f's{j}' for j in range(B.shape[1])]
        betas.append(cph.params_[sp].values)
        covs.append(cph.variance_matrix_.loc[sp, sp].values)
    return rubin_cov(betas, covs)

def curve(knots, beta, cov, xs, ref):
    Bx = rcs(np.log(xs), knots)
    Br = rcs(np.log(np.array([ref])), knots)
    Dm = Bx - Br
    lhr = Dm @ beta
    se = np.sqrt(np.einsum('ij,jk,ik->i', Dm, cov, Dm))
    return lhr, se

if __name__ == '__main__':
    import pyarrow.parquet as pq
    from build_dataset import egfr_ckdepi2021
    FC = json.load(open('frozen_constants.json'))
    Dm = pd.read_pickle('lai_analytic_supp.pkl')
    L = pq.read_table('mice_long_noout.parquet').to_pandas()
    L = L.drop(columns=[c for c in ('death_all', 'split', 'na_cumhaz') if c in L.columns])
    L = L.merge(Dm[['SEQN','cycle','t','death_all','death_cvd','w','strata','psu','supp_any']],
                on=['SEQN','cycle'], how='left')
    for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']:
        L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    L = pd.concat([L.reset_index(drop=True),
                   P.compute_penalties(L, FC['winsor'], FC['grip_ref']).reset_index(drop=True)], axis=1)
    L['wn'] = L['w'] / Dm['w'].mean()
    # folate 2017-2018 is a subsample (FOLFMS_J) with its own weight WTFOL2YR
    _f = pd.read_sas('FOLFMS_J.xpt')[['SEQN','WTFOL2YR']]
    _f['SEQN'] = _f.SEQN.astype(int)
    _f['WTFOL2YR'] = np.where(np.abs(_f.WTFOL2YR) < 1e-60, 0.0, _f.WTFOL2YR)
    _m = dict(zip(_f.SEQN, _f.WTFOL2YR))
    _sub = L.SEQN.map(_m).where(L.cycle == 2017)
    L['w_fol'] = np.where(L.cycle == 2017, _sub / 10.0, L['w'])
    L['wn_fol'] = L['w_fol'] / Dm['w'].mean()
    # scheme 2 (no outcome in the imputation model) AND exposure restricted to measured values
    MEAS = {k: set(Dm.loc[Dm[k].notna(), 'SEQN']) for k in NUT}

    rows_hr, rows_burden, curves = [], [], {}
    for nut, cfg in NUT.items():
        obs = Dm[nut]
        Lm = L[L.SEQN.isin(MEAS[nut])].copy()
        knots = np.quantile(np.log(Lm[nut].values), KNOT_Q)
        ref = float(np.median(Lm[nut].values))
        lo, hi = np.quantile(Lm[nut].values, [0.01, 0.99])
        xs = np.exp(np.linspace(np.log(lo), np.log(hi), 160))
        for variant in ['main', 'excl_2y', 'supp_adj']:
            ck = f'.ck3_{nut}_{variant}.json'
            if os.path.exists(ck):
                z = json.load(open(ck)); beta = np.array(z['beta']); cov = np.array(z['cov'])
                print(f'{cfg["label"]:14s} {variant:9s} из кэша', flush=True)
            else:
                beta, cov = run(nut, variant, Lm, knots)
                json.dump({'beta': beta.tolist(), 'cov': np.asarray(cov).tolist()}, open(ck, 'w'))
                print(f'{cfg["label"]:14s} {variant:9s} готово', flush=True)
            lhr, se = curve(knots, beta, cov, xs, ref)
            curves[(nut, variant)] = dict(xs=xs.tolist(), lhr=lhr.tolist(), se=se.tolist(),
                                          ref=ref, knots=knots.tolist())
            lp, sp_ = curve(knots, beta, cov, np.array(cfg['pts'], float), ref)
            for x, l_, s_ in zip(cfg['pts'], lp, sp_):
                rows_hr.append({'nutrient': cfg['label'], 'variant': variant, 'value': x,
                                'unit': cfg['unit'], 'reference_median': round(ref, 1),
                                'HR': np.exp(l_), 'CI_low': np.exp(l_ - 1.96 * s_),
                                'CI_high': np.exp(l_ + 1.96 * s_)})
        # бремя ниже порога — на ИЗМЕРЕННЫХ значениях и в среднем по импутации
        om = obs.notna()
        below_obs = om & (obs < cfg['thr'])
        imp_below = Lm.groupby(['SEQN','cycle'])[nut].mean() < cfg['thr']
        rows_burden.append({
            'nutrient': cfg['label'], 'threshold': cfg['thr'], 'unit': cfg['unit'],
            'n_measured': int(om.sum()), 'n_below_measured': int(below_obs.sum()),
            'pct_below_measured': 100 * below_obs.sum() / max(om.sum(), 1),
            'deaths_below_measured': int(Dm.loc[below_obs, 'death_all'].sum()),
            'cvd_deaths_below_measured': int(Dm.loc[below_obs, 'death_cvd'].sum()),
            'pct_below_after_imputation': 100 * float(imp_below.mean()),
            'n_below_after_imputation': int(imp_below.sum())})
    pd.DataFrame(rows_hr).to_csv('tables_en/Table_6_nutrient_HR.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(rows_burden).to_csv('tables_en/Table_7_below_threshold_burden.csv', index=False, encoding='utf-8-sig')
    json.dump({f'{k[0]}|{k[1]}': v for k, v in curves.items()}, open('nutrient_curves.json', 'w'))
    print('\n', pd.DataFrame(rows_hr).round(3).to_string(index=False))
    print('\n', pd.DataFrame(rows_burden).round(2).to_string(index=False))
