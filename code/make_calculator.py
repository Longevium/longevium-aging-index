"""LAI-Б v1.0 — шаг 7 протокола: файл весов в JSON и калькулятор для клиники."""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import penalties as P

TRANSFORM = {
 'crp_high':    'pos(ln(CRP+0.1) - ln(2.1)), CRP мг/л',
 'egfr_low':    'pos(90 - eGFR)/10, CKD-EPI 2021 без расы',
 'rdw_high':    'pos(RDW - 14.5), %',
 'alp_high':    'pos(ЩФ - T)/10, Ед/л',
 'ggt_high':    'pos(ln ГГТ - ln T), Ед/л',
 'wbc_off':     'pos(WBC - 11) + pos(4 - WBC), 10^3/мкл',
 'lymph_low':   'pos(20 - ЛИМФ%), %',
 'albumin_low': 'pos(39.7 - альбумин), г/л',
 'hba1c_high':  'pos(HbA1c - 5.6)*10, %',
 'nonhdl_high': 'pos(не-ЛПВП - 130)/10, мг/дл',
 'hdl_low':     'pos(T - ЛПВП)/5, мг/дл',
 'tg_high':     'pos(ТГ - 150)/25, мг/дл',
 'sbp_high':    'pos(САД - 120)/10, мм рт. ст.',
 'whtr_high':   'pos(WHtR - 0.5)*10',
 'grip_def':    'clip(-(хват - медиана)/SD, -2, +2); хват = сумма лучших попыток обеих рук, кг',
 'vitd_low':    'pos(ln 20 - ln 25(OH)D), нг/мл',
 'b12_low':     'pos(ln 180 - ln B12), пг/мл',
 'folate_low':  'pos(ln 4 - ln фолат), нг/мл',
 'b6_low':      'pos(ln 20 - ln PLP), нмоль/л',
}
THR_MF = {
 'alp_high': (129.0, 104.0), 'ggt_high': (61.0, 36.0), 'hdl_low': (40.0, 50.0),
 'crp_high': (2.1, 2.1), 'egfr_low': (90.0, 90.0), 'rdw_high': (14.5, 14.5),
 'wbc_off': (11.0, 11.0), 'lymph_low': (20.0, 20.0), 'albumin_low': (39.7, 39.7),
 'hba1c_high': (5.6, 5.6), 'nonhdl_high': (130.0, 130.0), 'tg_high': (150.0, 150.0),
 'sbp_high': (120.0, 120.0), 'whtr_high': (0.5, 0.5), 'grip_def': (None, None),
 'vitd_low': (20.0, 20.0), 'b12_low': (180.0, 180.0), 'folate_low': (4.0, 4.0),
 'b6_low': (20.0, 20.0),
}

def build(weights_csv='tables_en/Table_2_index_weights.csv', out='LAI_B_v1.0_weights.json', version='LAI-B v1.0 (no vitamin B6)'):
    W = pd.read_csv(weights_csv)
    W = W.rename(columns={'feature':'признак','years_per_unit':'лет_на_единицу','outcome':'исход',
                          'CI_low':'ci_lo','CI_high':'ci_hi','FMI':'fmi'})
    meta = json.load(open('meta_final.json'))
    # центрирование по ЧИСТЫМ наборам: бланк пациента измерен полностью,
    # поэтому привязка не должна наследовать сдвиг от импутации с исходом
    C = json.load(open('centering_final.json'))
    FC = json.load(open('frozen_constants.json'))
    feats = []
    for _, r in W.iterrows():
        if r['признак'] not in THR_MF: continue
        tm, tf = THR_MF[r['признак']]
        feats.append({'name': r['признак'], 'transform': TRANSFORM[r['признак']],
                      'threshold_m': tm, 'threshold_f': tf,
                      'years_per_unit': round(float(r['лет_на_единицу']), 6),
                      'outcome': r['исход'],
                      'beta': round(float(r['beta']), 6),
                      'ci95': [None if pd.isna(r['ci_lo']) else round(float(r['ci_lo']), 6),
                               None if pd.isna(r['ci_hi']) else round(float(r['ci_hi']), 6)],
                      'fmi': None if pd.isna(r['fmi']) else round(float(r['fmi']), 4)})
    obj = {'version': version, 'seed': 20261105,
           'source': 'NHANES 1999-2018 + NCHS 2019 Public-Use Linked Mortality Files',
           'features': feats,
           'gamma_all': round(meta['gamma_all'], 6),
           'gamma_cv': round(meta['gamma_cv'], 6),
           'lambda_A': meta['lambda_A'], 'lambda_B': meta['lambda_B'],
           'center': {k: round(v, 6) for k, v in C.items()},
           'center_note': 'подогнано на здоровой подгруппе обучающей части, импутация без исхода',
           'winsor': FC['winsor'], 'grip_ref': FC['grip_ref']}
    json.dump(obj, open(out, 'w'), ensure_ascii=False, indent=1)
    return obj

if __name__ == '__main__':
    o = build()
    print(f"записано {len(o['features'])} признаков, gamma_all={o['gamma_all']}, gamma_cv={o['gamma_cv']}")
    print('центрирование:', o['center'])
