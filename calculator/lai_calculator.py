"""Калькулятор LAI-Б / LAI-Б+ для бланка пациента клиники.

Использование:
    from lai_calculator import lai
    res = lai({'age': 54, 'sex': 'м', 'albumin_gl': 41.0, ...})

Все показатели индекса обязательны. Если показатель не сдан, его штраф равен нулю,
то есть индекс ЗАНИЖАЕТСЯ. Калькулятор считает максимально возможное занижение
(res['max_understatement_years']) по границам усечения; если оно больше
MAX_UNDERSTATEMENT_OK, LAI-возраст в бланк не выводится.
"""
import json, numpy as np

MAX_UNDERSTATEMENT_OK = 1.0        # лет; больше — бланк считается неполным

# LAI_age_for_report = None, если выполнено хотя бы одно: возраст вне проверенного
# диапазона, бланк неполный сверх порога, есть неправдоподобные значения.
# Сам расчёт (LAI_raw, LAI_accel, LAI_age) возвращается всегда — он нужен базе.

UNITS = {
 'age': 'годы', 'sex': "'м' или 'ж'",
 'albumin_gl': 'г/л', 'creat_mgdl': 'мг/дл', 'alp': 'Ед/л', 'ggt': 'Ед/л',
 'crp_mgl': 'мг/л', 'wbc': '10^3/мкл', 'lymph_pct': '%', 'rdw': '%',
 'hba1c': '%', 'tc': 'мг/дл', 'hdl': 'мг/дл', 'tg': 'мг/дл',
 'sbp': 'мм рт. ст.', 'waist_cm': 'см', 'height_cm': 'см',
 'grip_kg': 'кг (сумма лучших попыток обеих рук)',
 'vitd_ngml': 'нг/мл', 'b12_pgml': 'пг/мл', 'folate_ngml': 'нг/мл',
 'phq9': 'баллы 0-27 (только LAI-Б+)', 'sleep_h': 'часов за ночь (только LAI-Б+)',
}
# Правило неполного бланка считает СУММУ максимальных занижений по несданным показателям,
# а не их количество: какие именно комбинации укладываются в порог, зависит от их весов.
# альтернативные единицы: ключ -> (целевой ключ, множитель, сдвиг)
# значение в основных единицах = множитель * значение + сдвиг
ALT_UNITS = {
 'creat_umol':    ('creat_mgdl', 1 / 88.4, 0.0),
 'tc_mmol':       ('tc',   38.67, 0.0),
 'hdl_mmol':      ('hdl',  38.67, 0.0),
 'tg_mmol':       ('tg',   88.57, 0.0),
 'vitd_nmol':     ('vitd_ngml', 1 / 2.496, 0.0),
 'b12_pmol':      ('b12_pgml', 1 / 0.7378, 0.0),
 'folate_nmol':   ('folate_ngml', 1 / 2.265, 0.0),
 'hba1c_mmolmol': ('hba1c', 0.09148, 2.152),   # IFCC ммоль/моль -> NGSP %
 'albumin_gdl':   ('albumin_gl', 10.0, 0.0),
}
# диапазоны правдоподобия в ОСНОВНЫХ единицах; выход за них -> предупреждение
PLAUSIBLE = {
 'creat_mgdl': (0.2, 15.0), 'tc': (50, 500), 'hdl': (10, 150), 'tg': (20, 2000),
 'vitd_ngml': (2, 150), 'b12_pgml': (50, 5000), 'folate_ngml': (0.5, 200),
 'albumin_gl': (15, 60), 'alp': (10, 1000), 'ggt': (3, 1000), 'crp_mgl': (0.05, 300),
 'wbc': (1, 50), 'lymph_pct': (1, 90), 'rdw': (10, 30), 'hba1c': (3, 20),
 'sbp': (60, 260), 'waist_cm': (40, 220), 'height_cm': (120, 220), 'grip_kg': (5, 180),
 'phq9': (0, 27), 'sleep_h': (1, 16),
}
pos = lambda x: max(x, 0.0)
GRIP_DEC_MIN, GRIP_DEC_MAX = 30, 70

def egfr_ckdepi2021(scr, age, female):
    k, a = (0.7, -0.241) if female else (0.9, -0.302)
    r = scr / k
    return 142 * min(r, 1) ** a * max(r, 1) ** (-1.200) * 0.9938 ** age * (1.012 if female else 1.0)

def _max_f(name, W, male):
    """Максимально возможный штраф f по границам усечения (см. Table S14)."""
    w = W['winsor']; g = lambda k, s: w[k][s]
    if name == 'crp_high':    return pos(np.log(g('crp_mgl', 'hi') + 0.1) - np.log(2.1))
    if name == 'egfr_low':    return pos(90 - g('egfr', 'lo')) / 10
    if name == 'rdw_high':    return pos(g('rdw', 'hi') - 14.5)
    if name == 'alp_high':    return pos(g('alp', 'hi') - (129 if male else 104)) / 10
    if name == 'ggt_high':    return pos(np.log(g('ggt', 'hi')) - np.log(61 if male else 36))
    if name == 'wbc_off':     return max(pos(g('wbc', 'hi') - 11), pos(4 - g('wbc', 'lo')))
    if name == 'lymph_low':   return pos(20 - g('lymph_pct', 'lo'))
    if name == 'albumin_low': return pos(39.7 - g('albumin_gl', 'lo'))
    if name == 'hba1c_high':  return pos(g('hba1c', 'hi') - 5.6) * 10
    if name == 'grip_def':    return 2.0                      # z зажат в [-2, +2]
    if name == 'vitd_low':    return pos(np.log(20) - np.log(g('vitd_ngml', 'lo')))
    if name == 'b12_low':     return pos(np.log(180) - np.log(g('b12', 'lo')))
    if name == 'folate_low':  return pos(np.log(4) - np.log(g('folate_ngml', 'lo')))
    if name == 'hdl_low':     return pos((40 if male else 50) - g('hdl', 'lo')) / 5
    if name == 'tg_high':     return pos(g('tg', 'hi') - 150) / 25
    if name == 'sbp_high':    return pos(g('sbp', 'hi') - 120) / 10
    if name == 'whtr_high':   return pos(g('whtr', 'hi') - 0.5) * 10
    if name == 'nonhdl_high': return pos(g('nonhdl', 'hi') - 130) / 10
    if name == 'phq9_high':   return (27 - 4) / 5             # максимум шкалы PHQ-9
    if name == 'sleep_off':   return 6.0                      # 1 ч сна: pos(7-1) = 6
    return np.nan

def max_understatement_table(weights_file='LAI_v1.0_weights.json', male=True):
    """Справочная таблица: максимальный вклад каждого признака в годах."""
    W = json.load(open(weights_file))
    ypu = {f['name']: f['years_per_unit'] for f in W['features']}
    return {k: _max_f(k, W, male) * v for k, v in ypu.items()}

def lai(p, weights_file='LAI_v1.0_weights.json', verbose=False):
    W = json.load(open(weights_file))
    ypu = {f['name']: f['years_per_unit'] for f in W['features']}
    wins = W['winsor']
    plus = ('phq9_high' in ypu) or ('sleep_off' in ypu)

    p = dict(p)
    warnings = []
    # --- альтернативные единицы
    for alt, (tgt, k, b0) in ALT_UNITS.items():
        if p.get(alt) is not None:
            if p.get(tgt) is not None:
                raise ValueError(f"заданы и '{tgt}', и '{alt}' — оставьте что-то одно")
            p[tgt] = float(p[alt]) * k + b0
            warnings.append(f"{alt} пересчитан в {tgt} ({UNITS.get(tgt, '')}): {p[tgt]:.4g}")
    # --- правдоподобие
    implausible = []
    for key, (lo_p, hi_p) in PLAUSIBLE.items():
        v = p.get(key)
        if v is not None and not (lo_p <= float(v) <= hi_p):
            implausible.append({'key': key, 'value': float(v), 'expected_min': lo_p,
                                'expected_max': hi_p, 'unit': UNITS.get(key, '')})
            warnings.append(f"{key} = {v} вне правдоподобного диапазона {lo_p}–{hi_p} "
                            f"({UNITS.get(key, '')}); проверьте единицы измерения")

    male = str(p['sex']).lower().startswith(('м', 'm'))
    age = float(p['age'])
    min_age = W.get('age_policy', {}).get('computable_from', 18)
    if age < min_age:
        raise ValueError(f"возраст {age:g} лет меньше {min_age}: индекс не рассчитывается. "
                         "LAI-Б построен на взрослой когорте, пороги и эталоны хвата "
                         "для детей и подростков не определены.")
    f, missing = {}, []

    def g(k):
        v = p.get(k)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)

    def clip(name, v):
        if v is None or name not in wins:
            return v
        b = wins[name]
        if b.get('lo') is not None: v = max(v, b['lo'])
        if b.get('hi') is not None: v = min(v, b['hi'])
        return v

    def add(key, val, fn):
        if val is None:
            f[key] = 0.0; missing.append(key)
        else:
            f[key] = float(fn(val))

    add('crp_high',    clip('crp_mgl', g('crp_mgl')),       lambda v: pos(np.log(v + 0.1) - np.log(2.1)))
    cr = g('creat_mgdl')
    eg = None if cr is None else clip('egfr', egfr_ckdepi2021(cr, age, not male))
    add('egfr_low',    eg,                                  lambda v: pos(90 - v) / 10)
    add('rdw_high',    clip('rdw', g('rdw')),               lambda v: pos(v - 14.5))
    add('alp_high',    clip('alp', g('alp')),               lambda v: pos(v - (129 if male else 104)) / 10)
    add('ggt_high',    clip('ggt', g('ggt')),               lambda v: pos(np.log(v) - np.log(61 if male else 36)))
    add('wbc_off',     clip('wbc', g('wbc')),               lambda v: pos(v - 11) + pos(4 - v))
    add('lymph_low',   clip('lymph_pct', g('lymph_pct')),   lambda v: pos(20 - v))
    add('albumin_low', clip('albumin_gl', g('albumin_gl')), lambda v: pos(39.7 - v))
    add('hba1c_high',  clip('hba1c', g('hba1c')),           lambda v: pos(v - 5.6) * 10)
    tc, hdl = g('tc'), g('hdl')
    nonhdl = None if (tc is None or hdl is None) else clip('nonhdl', tc - hdl)
    add('nonhdl_high', nonhdl,                              lambda v: pos(v - 130) / 10)
    add('hdl_low',     clip('hdl', hdl),                    lambda v: pos((40 if male else 50) - v) / 5)
    add('tg_high',     clip('tg', g('tg')),                 lambda v: pos(v - 150) / 25)
    add('sbp_high',    clip('sbp', g('sbp')),               lambda v: pos(v - 120) / 10)
    wc, ht = g('waist_cm'), g('height_cm')
    whtr = None if (wc is None or ht is None) else clip('whtr', wc / ht)
    add('whtr_high',   whtr,                                lambda v: pos(v - 0.5) * 10)

    gr = g('grip_kg')
    if gr is None:
        f['grip_def'] = 0.0; missing.append('grip_def')
    else:
        dec = int(min(max(age // 10 * 10, GRIP_DEC_MIN), GRIP_DEC_MAX))
        ref = W['grip_ref'].get(f"{1 if male else 0}_{dec}")
        if ref is None:
            f['grip_def'] = 0.0; missing.append('grip_def')
        else:
            f['grip_def'] = float(np.clip(-(clip('grip', gr) - ref['median']) / ref['sd'], -2, 2))

    add('vitd_low',   clip('vitd_ngml', g('vitd_ngml')),     lambda v: pos(np.log(20) - np.log(v)))
    add('b12_low',    clip('b12', g('b12_pgml')),            lambda v: pos(np.log(180) - np.log(v)))
    add('folate_low', clip('folate_ngml', g('folate_ngml')), lambda v: pos(np.log(4) - np.log(v)))

    # --- LAI-Б+: анкетные члены
    if plus:
        if g('phq9') is None or g('sleep_h') is None:
            raise ValueError(
                "подан файл весов LAI-Б+ (есть phq9_high / sleep_off), но не заданы 'phq9' и/или "
                "'sleep_h'. Передайте оба показателя либо используйте LAI_v1.0_weights.json.")
        add('phq9_high', g('phq9'),    lambda v: pos(v - 4) / 5)
        add('sleep_off', g('sleep_h'), lambda v: pos(7 - v) + pos(v - 9))
    else:
        for k in ('phq9', 'sleep_h'):
            if g(k) is not None:
                warnings.append(f"'{k}' задан, но файл весов — LAI-Б без анкетных членов; значение не использовано")

    years = {k: f[k] * ypu[k] for k in f}
    raw = float(sum(years.values()))
    C = W['center']
    c = C['a0'] + C['a1'] * age + C['a2'] * (1 if male else 0)
    accel = raw - c

    # --- неполный бланк: максимально возможное занижение
    per_missing = {k: float(_max_f(k, W, male) * ypu[k]) for k in missing}
    understate = float(sum(per_missing.values()))
    incomplete = understate > MAX_UNDERSTATEMENT_OK

    lo_v, hi_v = W.get('validated_age_range', [30, 80])
    out_age = not (lo_v <= age < hi_v)          # верхняя граница ИСКЛЮЧАЮЩАЯ: 30 <= age < 80

    notes = []
    if out_age:
        notes.append('рассчитано вне проверенного диапазона (30–79 лет включительно), только для динамики: '
                     'центрирование экстраполировано, эталон хвата взят по ближайшему десятилетию')
    if missing and not incomplete:
        notes.append('бланк неполный, но занижение LAI-возраста не превышает '
                     f'{understate:.2f} года; не сданы: ' + ', '.join(sorted(missing)))
    if incomplete:
        notes.append(f'бланк неполный: занижение LAI-возраста может достигать {understate:.2f} года. '
                     'Досдать: ' + ', '.join(f'{k} (до {per_missing[k]:.2f} г.)'
                                             for k in sorted(per_missing, key=per_missing.get, reverse=True)))

    if implausible:
        notes.append('значения вне правдоподобного диапазона: '
                     + ', '.join(f"{d['key']} = {d['value']:g} (ожидается {d['expected_min']}–{d['expected_max']} "
                                 f"{d['unit']})" for d in implausible)
                     + '. LAI-возраст в бланк не выводится до исправления; расчёт сохранён для базы.')
    report_age = None if (out_age or incomplete or implausible) else age + accel
    if verbose:
        print(f"{'признак':13s} {'f':>8s} {'лет/ед':>8s} {'вклад, лет':>11s}")
        for k in f:
            print(f'{k:13s} {f[k]:8.3f} {ypu[k]:8.3f} {years[k]:11.3f}')
        print(f"\nLAI_raw = {raw:.3f}; c(возраст,пол) = {c:.3f}; ускорение = {accel:+.2f}; "
              f"LAI-возраст = {age + accel:.1f}")
        for n in notes + warnings:
            print('  !', n)
    return {'f': f, 'years': years, 'LAI_raw': raw, 'c': c,
            'LAI_accel': accel, 'LAI_age': age + accel,
            'missing': missing, 'max_understatement_years': round(understate, 3),
            'missing_max_years': {k: round(v, 3) for k, v in per_missing.items()},
            'incomplete_panel': incomplete,
            'implausible_values': implausible,
            'out_of_validated_range': out_age,
            'LAI_age_for_report': report_age,
            'model': 'LAI-Б+' if plus else 'LAI-Б',
            'warnings': warnings, 'notes': notes}
