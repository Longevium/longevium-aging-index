"""LAI-Б v1.0 — шаг 6 протокола: 11 анализов чувствительности.

Схема (решение пользователя): веса пересчитываются на наборах MICE С ИСХОДОМ,
C-индекс считается на проверочной части по наборам БЕЗ ИСХОДА.
Точечные оценки без бутстрепа — ДИ даются только для основной модели.
"""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P, validate as V
from build_dataset import egfr_ckdepi2021
import pyarrow.parquet as pq

SEED = 20261105
pos = lambda x: np.maximum(x, 0.0)
D = pd.read_pickle('lai_analytic.pkl')
FC = json.load(open('frozen_constants.json'))
META = json.load(open('model_meta.json'))

def prep(pfile):
    L = pq.read_table(pfile).to_pandas()
    L = L.drop(columns=[c for c in ('death_all', 'split', 'na_cumhaz') if c in L.columns])
    L = L.merge(D[['SEQN','cycle','t','death_all','death_cvd','w','wtsaf','strata','psu','split',
                   'grip_best','glucose_fast_mmol']].rename(
                   columns={'glucose_fast_mmol':'gf_obs'}), on=['SEQN','cycle'], how='left')
    for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']:
        L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    F = P.compute_penalties(L, FC['winsor'], FC['grip_ref'])
    L = pd.concat([L.reset_index(drop=True), F.reset_index(drop=True)], axis=1)
    L['wn'] = L['w'] / D['w'].mean()
    return L

TR = prep('mice_long.parquet')          # с исходом — для весов
TE = prep('mice_long_noout.parquet')    # без исхода — для C-индекса

def fit_pool(L, feats, outcome, lam, rows=None, use_w=True, free_idx=()):
    d0 = L[L.split == 'train'] if rows is None else L[(L.split == 'train') & rows(L)]
    Q = []
    for imp, g in d0.groupby('.imp'):
        w = g.wn.values if use_w else np.ones(len(g))
        m = model.fit_gompertz(g[feats].values, g.age.values, g.male.values, g.t.values,
                               g[outcome].values, w, lam, free_idx=free_idx)
        Q.append(np.r_[m['gamma'], m['beta']])
    q = np.mean(Q, axis=0)
    return q[0], dict(zip(feats, q[1:]))

def score_and_C(L, ypu, rows=None, part='test'):
    d = L[L.split == part] if rows is None else L[(L.split == part) & rows(L)]
    raw = sum(d[f].values * ypu[f] for f in ypu)
    per = pd.DataFrame({'SEQN': d.SEQN, 'cycle': d.cycle, 'raw': raw}).groupby(
        ['SEQN','cycle'])['raw'].mean().reset_index()
    k = d.drop_duplicates(['SEQN','cycle'])[['SEQN','cycle','age','male','t','death_all','death_cvd']]
    per = per.merge(k, on=['SEQN','cycle'])
    sc = per.age + per.raw          # монотонная замена центрирования: C не зависит от a0,a2
    return (V.cindex(per.t.values, per.death_all.values, sc.values),
            V.cindex(per.t.values, per.death_cvd.values, sc.values), len(per))

if __name__ == '__main__':
    # ---------- базовая модель ----------
    W0 = pd.read_csv('vesa_LAI_B.csv')
    ypu0 = dict(zip(W0['признак'], W0['лет_на_единицу']))
    c0a, c0c, n0 = score_and_C(TE, ypu0)
    res = [{'анализ': '0. основная модель', 'n_test': n0, 'C_все': c0a, 'C_ССЗ': c0c,
            'dC_все': 0.0, 'dC_ССЗ': 0.0, 'что_изменилось': '—'}]
    print(f'база: C={c0a:.4f}/{c0c:.4f}', flush=True)

    def add(tag, ypu, note, rows=None):
        ca, cc, n = score_and_C(TE, ypu, rows=rows)
        ba, bc, _ = (c0a, c0c, n0) if rows is None else score_and_C(TE, ypu0, rows=rows)
        res.append({'анализ': tag, 'n_test': n, 'C_все': ca, 'C_ССЗ': cc,
                    'C_база_та_же_подвыборка': ba, 'dC_все': ca - ba, 'dC_ССЗ': cc - bc,
                    'что_изменилось': note})
        print(f'{tag}: C={ca:.4f}/{cc:.4f} (база на той же подвыборке {ba:.4f}/{bc:.4f})', flush=True)

    NUTR = ['vitd_low','b12_low','folate_low','b6_low']
    LA, LB = META['A']['lambda'], META['B']['lambda']

    # 1. без нутриентов
    f1 = [f for f in P.FEAT_ALL if f not in NUTR]
    g1, b1 = fit_pool(TR, f1, 'death_all', LA)
    y1 = {k: v / g1 for k, v in b1.items()}
    y1.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    add('1. без нутриентов', y1, f'исключены {", ".join(NUTR)}; gamma={g1:.5f}')

    # 2. без внешнего веса не-ЛПВП
    y2 = {k: v for k, v in ypu0.items() if k != 'nonhdl_high'}
    add('2. без внешнего веса не-ЛПВП', y2, 'nonhdl_high исключён из индекса')

    # 3. без смертей в первые 2 года
    r3 = lambda L: ~((L.t < 2) & (L.death_all == 1))
    g3, b3 = fit_pool(TR, P.FEAT_ALL, 'death_all', LA, rows=r3)
    g3b, b3b = fit_pool(TR, P.FEAT_CVD + P.FEAT_ALL, 'death_cvd', LB, rows=r3)
    y3 = {k: v / g3 for k, v in b3.items()}
    y3.update({k: b3b[k] / g3b for k in P.FEAT_CVD}); y3['nonhdl_high'] = ypu0['nonhdl_high']
    add('3. без смертей в первые 2 года', y3, f'gamma_all={g3:.5f}, gamma_cv={g3b:.5f}', rows=r3)

    # 4. eGFR порог 60
    for L in (TR, TE):
        L['egfr_low'] = pos(60 - L.egfr.clip(lower=FC['winsor']['egfr']['lo'])) / 10
    g4, b4 = fit_pool(TR, P.FEAT_ALL, 'death_all', LA)
    y4 = {k: v / g4 for k, v in b4.items()}; y4.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    add('4. eGFR порог 60 вместо 90', y4, f'gamma={g4:.5f}')
    for L in (TR, TE):
        L['egfr_low'] = pos(90 - L.egfr.clip(lower=FC['winsor']['egfr']['lo'])) / 10

    # 5. хват по EWGSOP2 (только 2011–2014, где измерена лучшая рука)
    r5 = lambda L: L.cycle.isin([2011, 2013]) & L.grip_best.notna()
    for L in (TR, TE):
        L['grip_def_e'] = pos(np.where(L.male == 1, 27.0, 16.0) - L.grip_best)
    f5 = [f if f != 'grip_def' else 'grip_def_e' for f in P.FEAT_ALL]
    g5, b5 = fit_pool(TR, f5, 'death_all', LA, rows=r5)
    y5 = {k: v / g5 for k, v in b5.items()}; y5.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    add('5. хват по EWGSOP2, без награды', y5, f'только 2011–2014; gamma={g5:.5f}', rows=r5)

    # 6. глюкоза натощак вместе с HbA1c (подвыборка натощак)
    r6 = lambda L: L.wtsaf.notna() & (L.wtsaf > 0) & L.gf_obs.notna()
    for L in (TR, TE):
        L['gluc_high'] = pos(L.glucose_fast_mmol - 5.6)
    f6 = P.FEAT_ALL + ['gluc_high']
    g6, b6 = fit_pool(TR, f6, 'death_all', LA, rows=r6)
    y6 = {k: v / g6 for k, v in b6.items()}; y6.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    add('6. глюкоза натощак + HbA1c', y6, f'подвыборка натощак; gamma={g6:.5f}', rows=r6)

    # 7. все признаки на смертности от всех причин (без модели B)
    f7 = P.FEAT_ALL + P.FEAT_CVD
    g7, b7 = fit_pool(TR, f7, 'death_all', LA)
    y7 = {k: v / g7 for k, v in b7.items()}; y7['nonhdl_high'] = ypu0['nonhdl_high']
    add('7. все признаки на всех причинах', y7, f'модель B не используется; gamma={g7:.5f}')

    # 8. только полные случаи — поблочно (глобально полных случаев НЕ существует:
    #    сила хвата 2011–2014 и B6 2005–2010 не пересекаются ни в одном цикле)
    obs = D.set_index(['SEQN', 'cycle'])
    need = ['crp_mgl','creat_mgdl','rdw','alp','ggt','wbc','lymph_pct','albumin_gl','hba1c',
            'grip','vitd_ngml','b12','folate_ngml','plp']
    n_global = int(obs[need].notna().all(axis=1).sum())
    print(f'8. людей с ОДНОВРЕМЕННО измеренными всеми 14 входами модели A: {n_global}', flush=True)

    SRC = {'crp_high':'crp_mgl','egfr_low':'creat_mgdl','rdw_high':'rdw','alp_high':'alp',
           'ggt_high':'ggt','wbc_off':'wbc','lymph_low':'lymph_pct','albumin_low':'albumin_gl',
           'hba1c_high':'hba1c','grip_def':'grip','vitd_low':'vitd_ngml','b12_low':'b12',
           'folate_low':'folate_ngml','b6_low':'plp'}
    cc_rows = []
    for pen, src in SRC.items():
        keys = set(obs.index[obs[src].notna()])
        rr = (lambda kk: (lambda L: pd.Series(list(zip(L.SEQN, L.cycle)), index=L.index).isin(kk)))(keys)
        gg, bb_ = fit_pool(TR, P.FEAT_ALL, 'death_all', LA, rows=rr)
        cc_rows.append({'признак': pen, 'источник': src,
                        'n_обуч_измерено': int(rr(TR[TR.split == 'train']).sum()) // 20,
                        'лет_полные_случаи': bb_[pen] / gg,
                        'лет_основная_модель': ypu0[pen],
                        'отношение': (bb_[pen] / gg) / ypu0[pen] if ypu0[pen] else np.nan})
        print(f"   {pen}: {bb_[pen]/gg:.2f} лет (полные случаи) против {ypu0[pen]:.2f} (основная)", flush=True)
    CC = pd.DataFrame(cc_rows)
    CC.to_csv('polnye_sluchai_po_priznakam.csv', index=False, encoding='utf-8-sig')
    res.append({'анализ': '8. только полные случаи (поблочно)', 'n_test': np.nan,
                'C_все': np.nan, 'C_ССЗ': np.nan, 'C_база_та_же_подвыборка': np.nan,
                'dC_все': np.nan, 'dC_ССЗ': np.nan,
                'что_изменилось': f'глобально полных случаев {n_global}; веса по признакам '
                                  f'в polnye_sluchai_po_priznakam.csv'})

    # 9. без весов выборки
    g9, b9 = fit_pool(TR, P.FEAT_ALL, 'death_all', LA, use_w=False)
    y9 = {k: v / g9 for k, v in b9.items()}; y9.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    add('9. без весов выборки', y9, f'gamma={g9:.5f}')

    # 10. временная валидация
    r10 = lambda L: L.cycle <= 2009
    g10, b10 = fit_pool(TR.assign(split=np.where(TR.cycle <= 2009, 'train', 'other')),
                        P.FEAT_ALL, 'death_all', LA)
    y10 = {k: v / g10 for k, v in b10.items()}; y10.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    TE10 = TE.assign(split=np.where(TE.cycle >= 2015, 'test', 'other'))
    ca, cc, n = score_and_C(TE10, y10)
    res.append({'анализ': '10. временная валидация', 'n_test': n, 'C_все': ca, 'C_ССЗ': cc,
                'dC_все': np.nan, 'dC_ССЗ': np.nan,
                'что_изменилось': f'обучение 1999–2010, проверка 2015–2018; gamma={g10:.5f}'})
    print(f'10: C={ca:.4f}/{cc:.4f}', flush=True)

    # 11. нутриенты сплайнами (4 узла, естественный кубический сплайн по ln-значению)
    def rcs(x, knots):
        k = np.asarray(knots, float); t1, tk1, tk = k[0], k[-2], k[-1]
        out = [x]
        for j in range(len(k) - 2):
            kj = k[j]
            term = (pos(x - kj) ** 3 - pos(x - tk1) ** 3 * (tk - kj) / (tk - tk1)
                    + pos(x - tk) ** 3 * (tk1 - kj) / (tk - tk1)) / (tk - t1) ** 2
            out.append(term)
        return np.column_stack(out)

    NUT_SRC = {'vitd_low': 'vitd_ngml', 'b12_low': 'b12', 'folate_low': 'folate_ngml', 'b6_low': 'plp'}
    spline_cols, knots_all = [], {}
    for pen, src in NUT_SRC.items():
        x = np.log(TR[src].values)
        kn = np.quantile(x, [0.05, 0.35, 0.65, 0.95])
        knots_all[pen] = kn.tolist()
        for L in (TR, TE):
            B = rcs(np.log(L[src].values), kn)
            for j in range(B.shape[1]):
                L[f'{pen}_s{j}'] = B[:, j]
        spline_cols += [f'{pen}_s{j}' for j in range(len(kn) - 1)]
    f11 = [f for f in P.FEAT_ALL if f not in NUTR] + spline_cols
    free = tuple(range(len([f for f in P.FEAT_ALL if f not in NUTR]), len(f11)))
    g11, b11 = fit_pool(TR, f11, 'death_all', LA, free_idx=free)
    y11 = {k: v / g11 for k, v in b11.items()}
    y11.update({k: ypu0[k] for k in P.FEAT_CVD + ['nonhdl_high']})
    add('11. нутриенты сплайнами', y11, f'4 узла на ln-шкале; gamma={g11:.5f}')
    json.dump({'knots': knots_all, 'coefs': {k: float(v) for k, v in b11.items() if '_s' in k},
               'gamma': float(g11)}, open('splines_nutrients.json', 'w'), indent=1)

    R = pd.DataFrame(res)
    R.to_csv('chuvstvitelnost.csv', index=False, encoding='utf-8-sig')
    print('\n', R.round(4).to_string(index=False))

