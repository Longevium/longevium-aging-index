"""A2: calibration of LAI age for 10-year all-cause mortality, test split."""
import numpy as np, pandas as pd, json, os, sys
sys.path.append(os.getcwd())
import validate as V
from ci_common import mark, boot_idx
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.optimize import minimize_scalar
import warnings; warnings.filterwarnings('ignore')
SEED, NB = 20261105, 1000

S = pd.read_parquet('scores_v11.parquet')
MF = json.load(open('meta_final.json'))
gamma, bb, dd = MF['gamma_all'], MF['b'], MF['delta']

tr = S[S.split == 'train'].copy(); tr['wn'] = tr.w / S.w.mean()
eta_tr = gamma * tr.LAI_s2.values + dd * tr.male.values
nll_a = lambda a: -np.sum(tr.wn.values * (tr.death_all.values * (a + bb*tr.t.values + eta_tr)
                          - np.exp(a + eta_tr) * np.expm1(bb*tr.t.values)/bb))
a_hat = float(minimize_scalar(nll_a, bounds=(-20, 2), method='bounded').x)

te = S[S.split == 'test'].copy().reset_index(drop=True)
te['eta'] = a_hat + gamma*te.LAI_s2.values + dd*te.male.values
te['pred10'] = 1 - np.exp(-np.exp(te.eta.values) * np.expm1(bb*10)/bb)
print(f'a_hat={a_hat:.5f}  n={len(te)}  mean pred10={te.pred10.mean():.4f}', flush=True)

def rcs(x, k):
    k = np.asarray(k, float); t1, tk1, tk = k[0], k[-2], k[-1]; out = [x]
    pos = lambda z: np.maximum(z, 0.0)
    for j in range(len(k)-2):
        kj = k[j]
        out.append((pos(x-kj)**3 - pos(x-tk1)**3*(tk-kj)/(tk-tk1) + pos(x-tk)**3*(tk1-kj)/(tk-tk1))/(tk-t1)**2)
    return np.column_stack(out)

KN = np.quantile(te.eta.values, [0.05, 0.275, 0.50, 0.725, 0.95])
GRID = np.quantile(te.eta.values, np.linspace(0.01, 0.99, 60))

def fit_metrics(d):
    """slope, O/E and smoothed observed risk on GRID for one sample."""
    X = pd.DataFrame({'t': d.t.values, 'e': d.death_all.values, 'eta': d.eta.values})
    slope = CoxPHFitter().fit(X, 't', 'e').params_['eta']
    obs10 = 1 - float(KaplanMeierFitter().fit(d.t.values, d.death_all.values).predict(10.0))
    oe = obs10 / d.pred10.mean()
    B = rcs(d.eta.values, KN)
    Z = pd.DataFrame(B, columns=[f's{j}' for j in range(B.shape[1])])
    Z['t'] = d.t.values; Z['e'] = d.death_all.values
    cf = CoxPHFitter(penalizer=1e-4).fit(Z, 't', 'e')
    G = pd.DataFrame(rcs(GRID, KN), columns=[f's{j}' for j in range(B.shape[1])])
    sf = cf.predict_survival_function(G, times=[10.0])
    return slope, obs10, oe, 1 - sf.values[0]

slope, obs10, oe, curve = fit_metrics(te)
print(f'slope={slope:.4f}  observed10={obs10:.4f}  O/E={oe:.4f}', flush=True)

bs, bo, bc = [], [], []
for ii in boot_idx(te.strata.values, te.psu.values, NB, SEED):
    d = te.iloc[ii]
    try:
        s_, o_, oe_, c_ = fit_metrics(d)
    except Exception:
        continue
    bs.append(s_); bo.append(oe_); bc.append(c_)
bs, bo, bc = np.array(bs), np.array(bo), np.array(bc)
print(f'bootstrap reps kept: {len(bs)}', flush=True)

M = pd.DataFrame([
    {'metric': 'calibration slope', 'estimate': slope,
     'CI_low': np.percentile(bs, 2.5), 'CI_high': np.percentile(bs, 97.5)},
    {'metric': 'observed/expected 10-year mortality', 'estimate': oe,
     'CI_low': np.percentile(bo, 2.5), 'CI_high': np.percentile(bo, 97.5)},
    {'metric': 'observed 10-year mortality (Kaplan-Meier)', 'estimate': obs10,
     'CI_low': np.nan, 'CI_high': np.nan},
    {'metric': 'mean predicted 10-year mortality', 'estimate': float(te.pred10.mean()),
     'CI_low': np.nan, 'CI_high': np.nan}])
M['n'] = len(te); M['events'] = int(te.death_all.sum()); M['n_boot'] = len(bs)
M.to_csv('tables_en/Table_S21_calibration_metrics.csv', index=False)

pred_grid = 1 - np.exp(-np.exp(GRID) * np.expm1(bb*10)/bb)
C = pd.DataFrame({'predicted_10y_mortality': pred_grid, 'observed_10y_mortality': curve,
                  'CI_low': np.percentile(bc, 2.5, axis=0), 'CI_high': np.percentile(bc, 97.5, axis=0)})
C.to_csv('tables_en/Table_S21b_calibration_curve.csv', index=False)
json.dump({'a_hat': a_hat, 'gamma': gamma, 'b': bb, 'delta': dd, 'knots_eta': KN.tolist(),
           'slope': slope, 'OE': oe, 'observed10': obs10, 'pred10_mean': float(te.pred10.mean()),
           'n': len(te), 'events': int(te.death_all.sum())}, open('calibration_v11.json','w'), indent=1)
mark('A2_calibration', ['tables_en/Table_S21_calibration_metrics.csv',
                        'tables_en/Table_S21b_calibration_curve.csv', 'calibration_v11.json'])
print(M.round(4).to_string(index=False), flush=True)
print('A2 DONE', flush=True)
