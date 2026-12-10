"""LAI-Б v1.0 — шаг 3 протокола: замороженные пороги, винзоризация, штрафы f.

Пороги НЕ подбираются. Константы ниже — дословно из таблицы шага 3 протокола.
Экспортирует: WINSOR (границы), GRIP_REF (эталон силы хвата), compute_penalties().
"""
import numpy as np, pandas as pd, json

pos = lambda x: np.maximum(x, 0.0)

# ----- замороженные пороги (шаг 3 протокола, редакция 04.11.2026)
THR = {
    'crp_ln':   np.log(2.1),      # ln(CRP+0.1) - ln(2.1), CRP мг/л
    'egfr':     90.0,
    'rdw':      14.5,
    'alp_m':    129.0, 'alp_f': 104.0,
    'ggt_m':    61.0,  'ggt_f': 36.0,
    'wbc_hi':   11.0,  'wbc_lo': 4.0,
    'lymph':    20.0,
    'albumin':  39.7,
    'hba1c':    5.6,
    'nonhdl':   130.0,
    'hdl_m':    40.0,  'hdl_f': 50.0,
    'tg':       150.0,
    'sbp':      120.0,
    'whtr':     0.5,
    'vitd':     20.0,  'b12': 180.0, 'folate': 4.0, 'b6': 20.0,
}

# какой хвост усекать: 'hi' (штраф за высокое), 'lo' (за низкое), 'both'
WINSOR_SIDE = {
    'crp_mgl':'hi','rdw':'hi','alp':'hi','ggt':'hi','hba1c':'hi','nonhdl':'hi',
    'tg':'hi','sbp':'hi','whtr':'hi',
    'egfr':'lo','lymph_pct':'lo','albumin_gl':'lo','hdl':'lo','vitd_ngml':'lo',
    'b12':'lo','folate_ngml':'lo','plp':'lo',
    'wbc':'both','grip':'both',
}

def fit_winsor(df):
    """Границы усечения по всей аналитической когорте (шаг 3 идёт до разбиения)."""
    w = {}
    for v, side in WINSOR_SIDE.items():
        s = df[v].dropna()
        lo = float(s.quantile(0.005)) if side in ('lo', 'both') else None
        hi = float(s.quantile(0.995)) if side in ('hi', 'both') else None
        w[v] = {'lo': lo, 'hi': hi}
    return w

def apply_winsor(df, w):
    out = df.copy()
    for v, b in w.items():
        if v in out:
            out[v] = out[v].clip(lower=b['lo'], upper=b['hi'])
    return out

def wmedian(x, w):
    m = x.notna() & w.notna()
    x, w = x[m].values, w[m].values
    if len(x) == 0:
        return np.nan
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w) / np.sum(w)
    return float(np.interp(0.5, c, x))

def wsd(x, w):
    m = x.notna() & w.notna()
    x, w = x[m].values, w[m].values
    if len(x) < 2:
        return np.nan
    mu = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - mu) ** 2, weights=w)))

def fit_grip_ref(df):
    """Взвешенные медиана и SD силы хвата по полу и десятилетию возраста, NHANES 2011–2014."""
    d = df[(df.cycle.isin([2011, 2013])) & df.grip.notna()].copy()
    d['dec'] = (d.age // 10 * 10).astype(int)
    ref = {}
    for (male, dec), g in d.groupby(['male', 'dec']):
        ref[f'{int(male)}_{dec}'] = {'median': wmedian(g.grip, g.w),
                                     'sd': wsd(g.grip, g.w), 'n': int(len(g))}
    return ref

def grip_z(df, ref):
    dec = (df.age // 10 * 10).astype(int)
    key = df.male.astype(int).astype(str) + '_' + dec.astype(str)
    med = key.map(lambda k: ref.get(k, {}).get('median', np.nan))
    sd = key.map(lambda k: ref.get(k, {}).get('sd', np.nan))
    return np.clip(-(df.grip - med) / sd, -2, 2)

def compute_penalties(df, winsor, grip_ref):
    """Штрафы f по замороженным порогам. Вход — исходные (уже импутированные) значения."""
    d = apply_winsor(df, winsor)
    male = d.male == 1
    f = pd.DataFrame(index=d.index)
    f['crp_high']    = pos(np.log(d.crp_mgl + 0.1) - THR['crp_ln'])
    f['egfr_low']    = pos(THR['egfr'] - d.egfr) / 10
    f['rdw_high']    = pos(d.rdw - THR['rdw'])
    f['alp_high']    = pos(d.alp - np.where(male, THR['alp_m'], THR['alp_f'])) / 10
    f['ggt_high']    = pos(np.log(d.ggt) - np.log(np.where(male, THR['ggt_m'], THR['ggt_f'])))
    f['wbc_off']     = pos(d.wbc - THR['wbc_hi']) + pos(THR['wbc_lo'] - d.wbc)
    f['lymph_low']   = pos(THR['lymph'] - d.lymph_pct)
    f['albumin_low'] = pos(THR['albumin'] - d.albumin_gl)
    f['hba1c_high']  = pos(d.hba1c - THR['hba1c']) * 10
    f['nonhdl_high'] = pos(d.nonhdl - THR['nonhdl']) / 10
    f['hdl_low']     = pos(np.where(male, THR['hdl_m'], THR['hdl_f']) - d.hdl) / 5
    f['tg_high']     = pos(d.tg - THR['tg']) / 25
    f['sbp_high']    = pos(d.sbp - THR['sbp']) / 10
    f['whtr_high']   = pos(d.whtr - THR['whtr']) * 10
    f['grip_def']    = grip_z(d, grip_ref)
    f['vitd_low']    = pos(np.log(THR['vitd']) - np.log(d.vitd_ngml))
    f['b12_low']     = pos(np.log(THR['b12']) - np.log(d.b12))
    f['folate_low']  = pos(np.log(THR['folate']) - np.log(d.folate_ngml))
    f['b6_low']      = pos(np.log(THR['b6']) - np.log(d.plp))
    return f

# ----- какие штрафы в какую модель (шаг 3, колонка «исход для веса»)
FEAT_ALL = ['crp_high','egfr_low','rdw_high','alp_high','ggt_high','wbc_off','lymph_low',
            'albumin_low','hba1c_high','grip_def','vitd_low','b12_low','folate_low','b6_low']
FEAT_CVD = ['hdl_low','tg_high','sbp_high','whtr_high']
FEAT_EXT = ['nonhdl_high']
BLOCKS = {'воспаление':['crp_high'], 'почки':['egfr_low'], 'печень':['alp_high','ggt_high'],
          'кровь':['rdw_high','wbc_off','lymph_low','albumin_low'],
          'метаболизм':['hba1c_high'], 'липиды':['nonhdl_high','hdl_low','tg_high'],
          'давление и состав тела':['sbp_high','whtr_high'], 'сила':['grip_def'],
          'нутриенты':['vitd_low','b12_low','folate_low','b6_low']}

if __name__ == '__main__':
    D = pd.read_pickle('lai_analytic.pkl')
    W = fit_winsor(D); G = fit_grip_ref(D)
    json.dump({'winsor': W, 'grip_ref': G, 'thresholds': THR}, open('frozen_constants.json', 'w'),
              ensure_ascii=False, indent=1)
    F = compute_penalties(D, W, G)
    F.to_pickle('penalties_observed.pkl')
    print('эталон силы хвата (взвеш. медиана / SD, NHANES 2011–2014):')
    for k in sorted(G, key=lambda k: (k.split('_')[0], int(k.split('_')[1]))):
        v = G[k]
        print(f"  пол={k.split('_')[0]} возраст {k.split('_')[1]}–{int(k.split('_')[1])+9}: "
              f"медиана {v['median']:.1f} кг, SD {v['sd']:.1f}, n={v['n']}")
    print('\nштрафы (доля с f>0 среди измеренных, среднее f>0):')
    for c in F.columns:
        s = F[c].dropna()
        nz = s[s > 0]
        print(f'  {c:12s} n={len(s):6d}  доля f>0 {100*len(nz)/max(len(s),1):5.1f}%  среднее|f>0 {nz.mean() if len(nz) else 0:6.2f}')
