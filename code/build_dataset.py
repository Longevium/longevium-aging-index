"""LAI-Б v1.0 — шаг 2 протокола: сборка аналитического датасета из NHANES 1999–2018.

Вход : nhanes/xpt/<cycle>_<FILE>.xpt (176 файлов), nchs/NHANES_*_MORT_2019_PUBLIC.dat
Выход: lai_analytic.parquet, flowchart.csv
Seed : 20261105 (здесь не используется, разбиение — в шаге 3)
"""
import numpy as np, pandas as pd, json, os, glob

SEED = 20261105
CYCLES = [1999, 2001, 2003, 2005, 2007, 2009, 2011, 2013, 2015, 2017]
CY2TXT = {c: f"{c}_{c+1}" for c in CYCLES}

# ---------------------------------------------------------------- смертность
MW = [(0,14),(14,15),(15,16),(16,19),(19,20),(20,21),(21,22),(22,26),(26,34),(34,42),(42,45),(45,48)]
MN = ['publicid','eligstat','mortstat','ucod_leading','diabetes','hyperten','dodqtr','dodyear',
      'wgt_new','sa_wgt_new','permth_int','permth_exm']

def load_mortality():
    out = []
    for cy, txt in CY2TXT.items():
        m = pd.read_fwf(f'nchs/NHANES_{txt}_MORT_2019_PUBLIC.dat', colspecs=MW, names=MN,
                        na_values=['.'], dtype={'publicid': str})
        m['SEQN'] = pd.to_numeric(m['publicid'].str.strip())
        m['cycle'] = cy
        out.append(m[['SEQN','cycle','eligstat','mortstat','ucod_leading','permth_exm']])
    return pd.concat(out, ignore_index=True)

# ------------------------------------------------- какие переменные из каких файлов
# имена подтверждены сверкой шага 1 (sverka_peremennykh.csv)
WANT = {
    'LBXSAL','LBXSCR','LBDSCR','LBXSAPSI','LBDSAPSI','LBXSGTSI','LBXCRP','LBXHSCRP','LBXWBCSI',
    'LBXLYPCT','LBXRDW','LBXMCVSI','LBXSGL','LBXGLU','LBXGH','LBXTC','LBDHDL','LBXHDD','LBDHDD',
    'LBXTR','MGDCGSZ','MGXH1T1','MGXH1T2','MGXH1T3','MGXH2T1','MGXH2T2','MGXH2T3',
    'LBDVIDMS','LBXVIDMS','LBXB12','LBDB12','LBXFOL','LBDFOL','LBDFOT','LBXPLP',
    'BMXWAIST','BMXHT','BMXBMI','BPXSY1','BPXSY2','BPXSY3','BPXSY4',
    'RIDAGEYR','RIAGENDR','RIDEXPRG','RIDRETH1','WTMEC2YR','WTMEC4YR','WTSAF2YR','SDMVSTRA','SDMVPSU',
    'DIQ010','DIQ050','DIQ070','BPQ020','BPQ040A','SMQ020','SMQ040',
    'SLD010H','SLD012'} | {f'DPQ0{i}0' for i in range(1, 10)}

def load_cycle(cy):
    """Слить все скачанные файлы цикла по SEQN, оставив только нужные колонки."""
    base = None
    for path in sorted(glob.glob(f'nhanes/xpt/{cy}_*.xpt')):
        df = pd.read_sas(path)
        keep = [c for c in df.columns if c in WANT]
        if not keep:
            continue
        d = df[['SEQN'] + keep].copy()
        # дубли одной переменной в разных файлах цикла: берём первое непустое
        if base is None:
            base = d
        else:
            dup = [c for c in keep if c in base.columns]
            base = base.merge(d.drop(columns=dup), on='SEQN', how='outer')
            if dup:
                src = d.set_index('SEQN')[dup]
                aligned = src.reindex(base['SEQN'].values)
                aligned.index = base.index
                for c in dup:
                    base[c] = base[c].combine_first(aligned[c])
    base['cycle'] = cy
    return base

def fix_denormals(df):
    """Точные нули в .XPT читаются как 5.4e-79. Порог 1e-60 (1e-100 не работает)."""
    num = df.select_dtypes(include=[np.number]).columns
    tiny = (df[num].abs() < 1e-60) & (df[num] != 0)
    df[num] = df[num].mask(tiny, 0.0)
    return df, int(tiny.sum().sum())

# ----------------------------------------------------------------- гармонизация
def harmonize(d):
    o = pd.DataFrame(index=d.index)
    o['SEQN'], o['cycle'] = d['SEQN'], d['cycle']
    o['age'] = d['RIDAGEYR']
    o['male'] = (d['RIAGENDR'] == 1).astype(float)
    o['race'] = d['RIDRETH1']

    # --- креатинин: имя зависит от цикла + перекалибровка NCHS
    scr = d['LBXSCR'].copy() if 'LBXSCR' in d else pd.Series(np.nan, index=d.index)
    if 'LBDSCR' in d:
        scr = scr.combine_first(d['LBDSCR'])
    cy = d['cycle']
    scr = np.where(cy == 1999, 1.013 * scr + 0.147,
          np.where(cy == 2005, -0.016 + 0.978 * scr, scr))
    o['creat_mgdl'] = scr
    o['creat_umol'] = o['creat_mgdl'] * 88.4

    o['albumin_gl'] = d['LBXSAL'] * 10.0
    alp = d['LBXSAPSI'].copy() if 'LBXSAPSI' in d else pd.Series(np.nan, index=d.index)
    if 'LBDSAPSI' in d:
        alp = alp.combine_first(d['LBDSAPSI'])
    o['alp'] = alp
    o['ggt'] = d['LBXSGTSI']
    o['wbc'] = d['LBXWBCSI']
    o['lymph_pct'] = d['LBXLYPCT']
    o['rdw'] = d['LBXRDW']
    o['mcv'] = d['LBXMCVSI']
    o['hba1c'] = d['LBXGH']

    # --- CRP: 1999–2010 мг/дл (LBXCRP), 2015–2018 мг/л (LBXHSCRP); нет в 2011–2014
    crp_mgl = pd.Series(np.nan, index=d.index)
    if 'LBXCRP' in d:
        crp_mgl = crp_mgl.combine_first(d['LBXCRP'] * 10.0)
    if 'LBXHSCRP' in d:
        crp_mgl = crp_mgl.combine_first(d['LBXHSCRP'])
    o['crp_mgl'] = crp_mgl

    o['glucose_serum_mmol'] = d['LBXSGL'] / 18.016
    o['glucose_fast_mmol'] = d['LBXGLU'] / 18.016 if 'LBXGLU' in d else np.nan

    o['tc'] = d['LBXTC']
    hdl = pd.Series(np.nan, index=d.index)
    for v in ('LBDHDL', 'LBXHDD', 'LBDHDD'):
        if v in d:
            hdl = hdl.combine_first(d[v])
    o['hdl'] = hdl
    o['nonhdl'] = o['tc'] - o['hdl']
    o['tg'] = d['LBXTR'] if 'LBXTR' in d else np.nan

    # --- САД: среднее 2-го и 3-го; если только одно из них — его; иначе 1-е (с флагом)
    sy = {k: (d[k] if k in d else pd.Series(np.nan, index=d.index)) for k in
          ('BPXSY1','BPXSY2','BPXSY3','BPXSY4')}
    sbp23 = pd.concat([sy['BPXSY2'], sy['BPXSY3']], axis=1).mean(axis=1, skipna=True)
    o['sbp'] = sbp23.combine_first(sy['BPXSY1'])
    o['sbp_only_first'] = (sbp23.isna() & sy['BPXSY1'].notna()).astype(int)

    o['waist'] = d['BMXWAIST']
    o['height'] = d['BMXHT']
    o['bmi'] = d['BMXBMI']
    o['whtr'] = o['waist'] / o['height']
    o['grip'] = d['MGDCGSZ'] if 'MGDCGSZ' in d else np.nan
    # лучшая рука (для анализа чувствительности 5 по EWGSOP2)
    h1 = [c for c in ('MGXH1T1','MGXH1T2','MGXH1T3') if c in d]
    h2 = [c for c in ('MGXH2T1','MGXH2T2','MGXH2T3') if c in d]
    if h1 and h2:
        o['grip_best'] = pd.concat([d[h1].max(axis=1), d[h2].max(axis=1)], axis=1).max(axis=1)
    else:
        o['grip_best'] = np.nan

    # --- витамин D: нмоль/л → нг/мл
    vid = pd.Series(np.nan, index=d.index)
    for v in ('LBDVIDMS', 'LBXVIDMS'):
        if v in d:
            vid = vid.combine_first(d[v])
    o['vitd_ngml'] = vid / 2.496

    b12 = pd.Series(np.nan, index=d.index)
    for v in ('LBXB12', 'LBDB12'):
        if v in d:
            b12 = b12.combine_first(d[v])
    o['b12'] = b12

    # --- фолат: BR (1999–2006) → MA по формуле NCHS; MA (2007–2010); LC-MS/MS (2011–2018)
    fol = pd.Series(np.nan, index=d.index)
    if 'LBXFOL' in d and cy.iloc[0] <= 2005:
        nmol = d['LBXFOL'] * 2.265
        nmol = nmol.clip(lower=1.05)          # формула требует log10(FOL) > 0
        X = np.log10(nmol)
        adj = 10 ** (0.0188 * X**3 - 2.7109 * X**(-0.5) + 3.8276)
        fol = adj / 2.265
        o['folate_br_floored'] = (d['LBXFOL'] * 2.265 < 1.05).astype(float)
    for v in ('LBDFOL', 'LBDFOT'):
        if v in d:
            fol = fol.combine_first(d[v])
    o['folate_ngml'] = fol
    o['plp'] = d['LBXPLP'] if 'LBXPLP' in d else np.nan

    # --- анкеты
    def yes(col):
        return (d[col] == 1).astype(float) if col in d else pd.Series(np.nan, index=d.index)
    o['diabetes'] = ((yes('DIQ010') == 1) | (yes('DIQ050') == 1) | (yes('DIQ070') == 1)).astype(float)
    o['hypertension'] = ((yes('BPQ020') == 1) | (yes('BPQ040A') == 1)).astype(float)
    o['smoke_ever'] = yes('SMQ020')
    o['smoke_now'] = (d['SMQ040'].isin([1, 2])).astype(float) if 'SMQ040' in d else np.nan

    dpq = [f'DPQ0{i}0' for i in range(1, 10)]
    if all(c in d for c in dpq):
        v = d[dpq].replace({7: np.nan, 9: np.nan})
        o['phq9'] = v.sum(axis=1).where(v.notna().all(axis=1))
    else:
        o['phq9'] = np.nan
    sleep = pd.Series(np.nan, index=d.index)
    for v in ('SLD010H', 'SLD012'):
        if v in d:
            sleep = sleep.combine_first(d[v].replace({77: np.nan, 99: np.nan}))
    o['sleep_h'] = sleep

    # --- дизайн выборки: 1999–2002 WTMEC4YR×2/10, 2003–2018 WTMEC2YR/10
    w4 = d['WTMEC4YR'] if 'WTMEC4YR' in d else pd.Series(np.nan, index=d.index)
    w2 = d['WTMEC2YR'] if 'WTMEC2YR' in d else pd.Series(np.nan, index=d.index)
    o['wtmec_raw'] = np.where(cy.isin([1999, 2001]), w4, w2)
    o['w'] = np.where(cy.isin([1999, 2001]), w4 * 2 / 10, w2 / 10)
    o['wtsaf'] = d['WTSAF2YR'] if 'WTSAF2YR' in d else np.nan
    o['strata'] = d['SDMVSTRA']
    o['psu'] = d['SDMVPSU']
    o['pregnant'] = (d['RIDEXPRG'] == 1).astype(float) if 'RIDEXPRG' in d else 0.0
    return o

# --------------------------------------------------------------------- eGFR
def egfr_ckdepi2021(scr, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    r = scr / k
    return (142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** (-1.200)
            * 0.9938 ** age * np.where(female, 1.012, 1.0))

# ------------------------------------------------------------------- сборка
def main():
    mort = load_mortality()
    parts, ndenorm = [], 0
    for cy in CYCLES:
        d = load_cycle(cy)
        d, n = fix_denormals(d)
        ndenorm += n
        parts.append(harmonize(d))
    df = pd.concat(parts, ignore_index=True)
    df = df.merge(mort, on=['SEQN', 'cycle'], how='left')
    df['t'] = df['permth_exm'] / 12.0
    df['death_all'] = (df['mortstat'] == 1).astype(float)
    df['death_cvd'] = ((df['mortstat'] == 1) & (df['ucod_leading'].isin([1, 5]))).astype(float)

    fc = [('Всего участников NHANES 1999–2018 (10 циклов)', len(df))]
    s = df[df['age'].between(30, 79)];                    fc.append(('Возраст на осмотре 30–79 лет', len(s)))
    s = s[s['eligstat'] == 1];                            fc.append(('ELIGSTAT = 1', len(s)))
    s = s[(s['wtmec_raw'].notna()) & (s['wtmec_raw'] > 0)];fc.append(('Прошли MEC-осмотр (вес MEC > 0)', len(s)))
    s = s[s['mortstat'].notna() & s['t'].notna()];        fc.append(('Известны статус и время наблюдения', len(s)))
    s = s[s['pregnant'] != 1];                            fc.append(('Исключены беременные (RIDEXPRG = 1)', len(s)))
    s = s[s['t'] > 0];                                    fc.append(('Исключены t ≤ 0', len(s)))
    coh = s.reset_index(drop=True)

    coh['egfr'] = egfr_ckdepi2021(coh['creat_mgdl'].values, coh['age'].values, coh['male'].values == 0)

    fc += [('ИТОГО когорта', len(coh)),
           ('  смертей от всех причин', int(coh['death_all'].sum())),
           ('  смертей от ССЗ (UCOD 001/005)', int(coh['death_cvd'].sum())),
           ('  САД взято по 1-му измерению (2-го и 3-го нет)', int(coh['sbp_only_first'].sum())),
           ('  денормальных нулей .XPT исправлено', ndenorm)]
    pd.DataFrame(fc, columns=['Шаг', 'N']).to_csv('flowchart.csv', index=False, encoding='utf-8-sig')
    coh.to_parquet('lai_analytic.parquet', index=False)
    coh.to_pickle('lai_analytic.pkl')
    for k, v in fc:
        print(f'{k:55s} {v:>8d}')
    print('\nколонок:', coh.shape[1])

if __name__ == '__main__':
    main()
