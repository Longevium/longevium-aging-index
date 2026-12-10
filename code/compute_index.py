"""LAI-Б v1.0 — шаги 5.7–5.9 протокола: сырой индекс, центрирование, LAI-возраст.

LAI_raw = sum_i (лет на единицу)_i * f_i по всем признакам шага 3.
Центрирование — взвешенная регрессия LAI_raw ~ возраст + пол по ЗДОРОВОЙ подгруппе
обучающей части; LAI-ускорение = LAI_raw - c(возраст, пол); LAI-возраст = возраст + ускорение.
"""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import penalties as P, validate as V
from train_models import load

def healthy_mask(d):
    """Шаг 5.8: ИМТ 18,5–30; без гипертензии и антигипертензивных; без диабета
    и сахароснижающей терапии; САД < 140; HbA1c < 6,5%."""
    return ((d.bmi.between(18.5, 30)) & (d.hypertension == 0) & (d.diabetes == 0)
            & (d.sbp < 140) & (d.hba1c < 6.5))

def main():
    D, L = load()
    W = pd.read_csv('vesa_LAI_B.csv')
    meta = json.load(open('model_meta.json'))
    ypu = dict(zip(W['признак'], W['лет_на_единицу']))
    feats = list(ypu)

    L['LAI_raw'] = sum(L[f].values * ypu[f] for f in feats)

    # центрирование: по здоровой подгруппе обучающей части, в каждом наборе, затем среднее
    cs = []
    for imp, g in L[L.split == 'train'].groupby('.imp'):
        h = g[healthy_mask(g)]
        cs.append(V.wls_center(h.LAI_raw.values, h.age.values, h.male.values, h.w.values))
    C = {k: float(np.mean([c[k] for c in cs])) for k in cs[0]}
    nh = int(healthy_mask(L[(L.split == 'train') & (L['.imp'] == 1)]).sum())
    print(f'здоровая подгруппа обучающей части: {nh} человек')
    print('центрирование:', {k: round(v, 4) for k, v in C.items()})

    L['LAI_accel'] = L.LAI_raw - (C['a0'] + C['a1'] * L.age + C['a2'] * L.male)
    L['LAI_age'] = L.age + L.LAI_accel

    # усреднение по 20 наборам -> одно значение на человека
    per = (L.groupby(['SEQN', 'cycle'])[['LAI_raw', 'LAI_accel', 'LAI_age']].mean().reset_index())
    out = D.merge(per, on=['SEQN', 'cycle'], how='left')

    # PhenoAge — только на НЕимпутированных значениях (шаг 6 протокола)
    need = ['albumin_gl','creat_umol','glucose_serum_mmol','crp_mgl','lymph_pct','mcv','rdw','alp','wbc']
    full = out[need].notna().all(axis=1)
    out['phenoage'] = np.nan
    out.loc[full, 'phenoage'] = V.phenoage(
        out.loc[full,'albumin_gl'], out.loc[full,'creat_umol'], out.loc[full,'glucose_serum_mmol'],
        out.loc[full,'crp_mgl']/10.0, out.loc[full,'lymph_pct'], out.loc[full,'mcv'],
        out.loc[full,'rdw'], out.loc[full,'alp'], out.loc[full,'wbc'], out.loc[full,'age'])
    out['phenoage_accel'] = np.nan
    out.loc[full, 'phenoage_accel'] = V.resid_accel(out.loc[full,'phenoage'].values,
                                                    out.loc[full,'age'].values)
    out['pheno_complete'] = full.astype(int)
    out['healthy'] = healthy_mask(out).astype(int)

    # вклад блоков в годах
    for blk, fs in P.BLOCKS.items():
        fs = [f for f in fs if f in feats]
        cont = L.groupby(['SEQN','cycle']).apply(
            lambda g: float(np.mean(sum(g[f].values * ypu[f] for f in fs))), include_groups=False)
        out[f'blk_{blk}'] = out.set_index(['SEQN','cycle']).index.map(cont)

    out.to_pickle('lai_scored.pkl')
    json.dump(C, open('centering.json', 'w'), indent=1)
    print(f"\nPhenoAge посчитан без импутации у {int(full.sum())} человек")
    print('LAI-ускорение, описание:')
    print(out.groupby('split')['LAI_accel'].describe().round(2).to_string())
    chk = out[(out.healthy == 1) & (out.split == 'train')].assign(dec=(out.age // 10 * 10))
    print('\nпроверка центрирования: ВЗВЕШЕННОЕ среднее LAI-ускорения у здоровых (обуч. часть)')
    print('всего:', round(float(np.average(chk.LAI_accel, weights=chk.w)), 4))
    print(chk.groupby(['dec', 'male']).apply(
        lambda g: np.average(g.LAI_accel, weights=g.w), include_groups=False).unstack().round(3).to_string())

if __name__ == '__main__':
    main()
