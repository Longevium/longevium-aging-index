"""Item 7: LAI-B+ complete-case analysis (block by block) and a standalone weights JSON."""
import numpy as np, pandas as pd, json, sys, os
sys.path.append(os.getcwd())
import model, penalties as P
from build_dataset import egfr_ckdepi2021
import pyarrow.parquet as pq
import warnings; warnings.filterwarnings('ignore')

pos = lambda x: np.maximum(x, 0.0)
D  = pd.read_pickle('lai_analytic_supp.pkl')
FC = json.load(open('frozen_constants.json'))
LPM= json.load(open('laib_plus_meta_final.json'))
W0 = pd.read_csv('tables_en/Table_2_index_weights.csv'); ypu0 = dict(zip(W0.feature, W0.years_per_unit))
W9 = pd.read_csv('tables_en/Table_S9_LAI_B_plus_weights.csv'); ypuP = dict(zip(W9.feature, W9.years_per_unit))
FEAT_A = [f for f in P.FEAT_ALL if f != 'b6_low']
FEAT_P = FEAT_A + ['phq9_high', 'sleep_off']
LAM = LPM['lambda_plus']

def prep(pfile):
    L = pq.read_table(pfile).to_pandas()
    L = L.drop(columns=[c for c in ('death_all','split','na_cumhaz') if c in L.columns])
    L = L.merge(D[['SEQN','cycle','t','death_all','death_cvd','w','strata','psu','split']],
                on=['SEQN','cycle'], how='left')
    for v in ['crp_mgl','ggt','tg','vitd_ngml','b12','folate_ngml','plp']:
        L[v] = np.exp(L[f'log_{v}'])
    L['nonhdl'] = L['tc'] - L['hdl']
    L['egfr'] = egfr_ckdepi2021(L['creat_mgdl'].values, L['age'].values, L['male'].values == 0)
    L = pd.concat([L.reset_index(drop=True),
                   P.compute_penalties(L, FC['winsor'], FC['grip_ref']).reset_index(drop=True)], axis=1)
    L['wn'] = L['w'] / D['w'].mean()
    L['phq9_high'] = pos(L.phq9 - 4) / 5
    L['sleep_off'] = pos(7 - L.sleep_h) + pos(L.sleep_h - 9)
    return L

TR = prep('mice_long.parquet')
r_main = lambda L: L.cycle >= 2005

def fit_pool(L, feats, lam, rows):
    d0 = L[(L.split == 'train') & rows(L)]
    Q = []
    for _, g in d0.groupby('.imp'):
        m = model.fit_gompertz(g[feats].values, g.age.values, g.male.values, g.t.values,
                               g.death_all.values, g.wn.values, lam)
        Q.append(np.r_[m['gamma'], m['beta']])
    q = np.mean(Q, axis=0)
    return q[0], dict(zip(feats, q[1:]))

SRC = {'crp_high':'crp_mgl','egfr_low':'creat_mgdl','rdw_high':'rdw','alp_high':'alp','ggt_high':'ggt',
       'wbc_off':'wbc','lymph_low':'lymph_pct','albumin_low':'albumin_gl','hba1c_high':'hba1c',
       'grip_def':'grip','vitd_low':'vitd_ngml','b12_low':'b12','folate_low':'folate_ngml',
       'phq9_high':'phq9','sleep_off':'sleep_h'}
obs = D.set_index(['SEQN','cycle'])
# how many in the LAI-B+ window have EVERY feature measured?
in_win = obs.index[(obs.index.get_level_values('cycle') >= 2005)]
sub = obs.loc[in_win]
n_all = int(sub[list(dict.fromkeys(SRC.values()))].notna().all(axis=1).sum())
print('LAI-B+ window 2005-2018: participants with ALL features measured =', n_all, flush=True)

rows_out = []
for pen, src in SRC.items():
    keys = set(obs.index[obs[src].notna()])
    rr = (lambda kk: (lambda L: r_main(L) & pd.Series(list(zip(L.SEQN, L.cycle)), index=L.index).isin(kk)))(keys)
    g_, b_ = fit_pool(TR, FEAT_P, LAM, rr)
    n_tr = int(rr(TR[TR.split == 'train']).sum()) // 20
    rows_out.append({'feature': pen, 'source_variable': src, 'n_training_measured': n_tr,
                     'years_complete_cases': round(b_[pen]/g_, 4),
                     'years_main_model': round(ypuP[pen], 4),
                     'ratio': round((b_[pen]/g_)/ypuP[pen], 3) if ypuP[pen] else np.nan})
    print(f"  {pen}: {b_[pen]/g_:.3f} vs {ypuP[pen]:.3f} (n={n_tr})", flush=True)

CC = pd.DataFrame(rows_out)
CC.to_csv('tables_en/Table_S16_LAI_B_plus_complete_cases.csv', index=False)

# standalone weights JSON for LAI-B+
base = json.load(open('LAI_B_v1.0_weights.json'))
EN = {f['name']: f.get('transform_en', '') for f in base['features']}
TH = {f['name']: (f['threshold_m'], f['threshold_f']) for f in base['features']}
EN['phq9_high'] = 'pos(PHQ-9 total - 4)/5; points'
EN['sleep_off'] = 'pos(7 - sleep) + pos(sleep - 9); hours per night'
TH['phq9_high'] = (4.0, 4.0); TH['sleep_off'] = (None, None)
feats = []
for k, v in ypuP.items():
    feats.append({'name': k, 'transform_en': EN.get(k, ''),
                  'threshold_m': TH.get(k, (None, None))[0], 'threshold_f': TH.get(k, (None, None))[1],
                  'years_per_unit': round(float(v), 6),
                  'outcome': 'external (CTT)' if k == 'nonhdl_high' else
                             ('CVD' if k in P.FEAT_CVD else 'all-cause')})
out = {'version': 'LAI-B+ v1.0 (PHQ-9 and sleep; no vitamin B6)',
       'seed': base['seed'], 'cycles': '2005-2018',
       'gamma_plus': LPM['gamma_plus'], 'lambda_plus': LPM['lambda_plus'],
       'center': {k: round(v, 6) for k, v in LPM['center'].items()},
       'center_note_en': 'fitted on the healthy subgroup of the training split, imputation without the outcome',
       'validated_age_range': base['validated_age_range'],
       'age_policy': base['age_policy'],
       'winsor': base['winsor'], 'grip_ref': base['grip_ref'],
       'features': feats,
       'note_en': ('PHQ-9 is available from 2005 onward, so LAI-B+ is defined on cycles 2005-2018. '
                   'Use LAI_B_v1.0_weights.json when the questionnaire items are unavailable.')}
json.dump(out, open('LAI_B_plus_v1.0_weights.json', 'w'), ensure_ascii=False, indent=1)
print('wrote LAI_B_plus_v1.0_weights.json with', len(feats), 'features', flush=True)
print('DONE', flush=True)
