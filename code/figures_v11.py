"""Figures for LAI v1.1. Each figure is saved as PNG (300 dpi) and PDF.
Usage: python figures_v11.py [fig1 fig2 ...]   (no arguments = all)
"""
import numpy as np, pandas as pd, json, sys, os
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
sys.path.append(os.getcwd())
import warnings; warnings.filterwarnings('ignore')
try:                      # the house style helper, when this file is run inside the session kernel
    apply_figure_style
except NameError:         # stand-alone fallback, so the script also runs outside that kernel
    def apply_figure_style(sizes=(8, 7, 6)):
        mpl.rcParams.update({
            'font.family': 'sans-serif', 'font.size': sizes[0], 'axes.titlesize': sizes[0],
            'axes.labelsize': sizes[0], 'legend.fontsize': sizes[1], 'xtick.labelsize': sizes[2],
            'ytick.labelsize': sizes[2], 'axes.spines.top': False, 'axes.spines.right': False,
            'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
            'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})

OUT = 'figures_v11'
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, RED, GREY = '#2f6f9f', '#d98b35', '#9f3b38', '#55585c'

def save(fig, name, width_mm):
    fig.savefig(f'{OUT}/{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight')
    print(f'{name}: {width_mm} mm target width', flush=True)

# ---------------------------------------------------------------- Figure 1
def fig1():
    """TRIPOD+AI participant flow, carried through to the analyzed samples."""
    fig, ax = plt.subplots(figsize=(6.9, 5.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
    BX, BW = 6, 46          # main column
    SX, SW = 58, 40         # side column
    box_kw = dict(boxstyle='round,pad=0.45', facecolor='#eef2f6', edgecolor='#34495e', linewidth=0.8)
    side_kw = dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=GREY, linewidth=0.6)

    def mainbox(y, h, title, n, sub=None):
        txt = f'$\\bf{{{n.replace(chr(44),chr(123)+chr(44)+chr(125))}}}$  {title}' if sub is None else f'$\\bf{{{n.replace(chr(44),chr(123)+chr(44)+chr(125))}}}$  {title}\n{sub}'
        ax.text(BX + BW/2, y, txt, ha='center', va='center', fontsize=7.4, bbox=box_kw, zorder=3)
        return y

    def arrow(y0, y1, x=BX + BW/2):
        ax.annotate('', xy=(x, y1), xytext=(x, y0),
                    arrowprops=dict(arrowstyle='-|>', color='#34495e', linewidth=0.9))

    def sidebox(y, lines):
        ax.text(SX, y, lines, ha='left', va='center', fontsize=6.6, color='#20262c',
                bbox=side_kw, zorder=3)
        ax.annotate('', xy=(SX - 0.8, y), xytext=(BX + BW/2, y),
                    arrowprops=dict(arrowstyle='-|>', color=GREY, linewidth=0.7,
                                    connectionstyle='angle,angleA=0,angleB=90,rad=0'))

    ys = [96, 83.5, 71, 58.5]
    mainbox(ys[0], 0, 'NHANES participants, 1999–2018 (10 cycles)', '101,316')
    mainbox(ys[1], 0, 'Aged 30–79 years at examination', '41,267')
    mainbox(ys[2], 0, 'Eligible for mortality linkage', '41,151')
    mainbox(ys[3], 0, 'Examined in the mobile examination center', '39,471')
    for a, b in zip(ys[:-1], ys[1:]):
        arrow(a - 3.2, b + 3.2)
    sidebox((ys[0] + ys[1])/2, 'Excluded 60,049: age outside 30–79 years')
    sidebox((ys[1] + ys[2])/2, 'Excluded 116: not eligible for linkage\n(NCHS eligibility status $\\neq$ 1)')
    sidebox((ys[2] + ys[3])/2, 'Excluded 1,680: no examination\n(zero examination weight)')

    y_an = 44.5
    arrow(ys[3] - 3.2, y_an + 4.4)
    sidebox((ys[3] + y_an)/2 - 0.5, 'Excluded 549: pregnant at examination (544),\nfollow-up time $\\leq$ 0 (5)')
    ax.text(BX + BW/2, y_an, '$\\bf{38{,}922}$  Analytic cohort\n5,630 all-cause deaths · 1,621 cardiovascular deaths\nmedian follow-up 9.2 years',
            ha='center', va='center', fontsize=7.4,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#dce7f0', edgecolor='#34495e', linewidth=1.1), zorder=3)

    # split
    y_sp, LX, RX = 29, 24, 74
    ax.annotate('', xy=(LX, y_sp + 4.0), xytext=(BX + BW/2, y_an - 4.6),
                arrowprops=dict(arrowstyle='-|>', color='#34495e', linewidth=0.9,
                                connectionstyle='angle,angleA=-90,angleB=180,rad=6'))
    ax.annotate('', xy=(RX, y_sp + 4.0), xytext=(BX + BW/2, y_an - 4.6),
                arrowprops=dict(arrowstyle='-|>', color='#34495e', linewidth=0.9,
                                connectionstyle='angle,angleA=-90,angleB=0,rad=6'))
    ax.text(LX, y_sp, '$\\bf{27{,}243}$  Development split (70%)\n3,940 all-cause · 1,167 cardiovascular deaths\nweights estimated here',
            ha='center', va='center', fontsize=7.2, bbox=box_kw, zorder=3)
    ax.text(RX, y_sp, '$\\bf{11{,}679}$  Validation split (30%)\n1,690 all-cause · 454 cardiovascular deaths\nnever used for estimation',
            ha='center', va='center', fontsize=7.2, bbox=box_kw, zorder=3)

    # analyzed samples
    y_s1 = 11.0
    ax.annotate('', xy=(76, y_s1 + 4.1), xytext=(RX + 2, y_sp - 4.4),
                arrowprops=dict(arrowstyle='-|>', color='#34495e', linewidth=0.9))
    ax.text(76, y_s1, '$\\bf{8{,}594}$  Comparison with PhenoAge\nall nine PhenoAge inputs measured\n1,368 all-cause · 374 cardiovascular deaths',
            ha='center', va='center', fontsize=7.2,
            bbox=dict(boxstyle='round,pad=0.45', facecolor='#fdf0e3', edgecolor=ORANGE, linewidth=0.9), zorder=3)
    ych = y_sp - 7.4
    ax.plot([RX - 16, RX - 16], [y_sp - 4.4, ych], color='#34495e', linewidth=0.9, zorder=2)
    ax.plot([RX - 16, 24], [ych, ych], color='#34495e', linewidth=0.9, zorder=2)
    ax.annotate('', xy=(24, y_s1 + 4.1), xytext=(24, ych),
                arrowprops=dict(arrowstyle='-|>', color='#34495e', linewidth=0.9))
    ax.text(24, y_s1, '$\\bf{7{,}761}$  LAI+ sample (2005–2018)\nPHQ-9 and sleep duration measured\n710 all-cause · 178 cardiovascular deaths',
            ha='center', va='center', fontsize=7.2,
            bbox=dict(boxstyle='round,pad=0.45', facecolor='#eaf3ec', edgecolor='#4a7c59', linewidth=0.9), zorder=3)
    ax.set_title('Participant flow from NHANES 1999–2018 to the analyzed samples', fontsize=8.4, loc='left', pad=6)
    save(fig, 'Fig1_cohort_flow', 175)
    plt.close(fig)

# ---------------------------------------------------------------- Figure 3
def fig3():
    """Smoothed individual-level calibration for 10-year all-cause mortality."""
    C = pd.read_csv('tables_en/Table_S21b_calibration_curve.csv')
    M = pd.read_csv('tables_en/Table_S21_calibration_metrics.csv')
    D4 = pd.read_csv('tables_en/Table_S4_calibration.csv')
    cal = json.load(open('calibration_v11.json'))
    slope = M.loc[M.metric == 'calibration slope'].iloc[0]
    oe = M.loc[M.metric == 'observed/expected 10-year mortality'].iloc[0]

    fig = plt.figure(figsize=(3.6, 3.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[5.2, 1.0], hspace=0.08)
    ax, axh = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    lim = 0.72
    ax.plot([0, lim], [0, lim], color=GREY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.text(lim*0.985, lim*0.885, 'perfect calibration', fontsize=6, color=GREY, ha='right', va='top', rotation=38, rotation_mode='anchor')
    ax.fill_between(C.predicted_10y_mortality, C.CI_low, C.CI_high, color=BLUE, alpha=0.20, linewidth=0)
    ax.plot(C.predicted_10y_mortality, C.observed_10y_mortality, color=BLUE, linewidth=1.6, zorder=3)
    ax.plot(D4.predicted_10y_mortality, D4.observed_10y_mortality, 'o', color=ORANGE,
            markersize=3.4, markeredgecolor='white', markeredgewidth=0.4, zorder=4, label='deciles of predicted risk')
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_ylabel('Observed 10-year mortality')
    ax.set_xticklabels([])
    ax.legend(frameon=False, loc='lower right', fontsize=6, handletextpad=0.4)
    ax.text(0.02, lim*0.95,
            f'calibration slope {slope.estimate:.2f} ({slope.CI_low:.2f}–{slope.CI_high:.2f})\n'
            f'observed/expected {oe.estimate:.2f} ({oe.CI_low:.2f}–{oe.CI_high:.2f})',
            fontsize=6.2, va='top', ha='left')
    ax.set_title('Predicted versus observed 10-year mortality,\nvalidation split (n = 11,679)', fontsize=8, loc='left', pad=5)

    S = pd.read_parquet('scores_v11.parquet'); te = S[S.split == 'test']
    pred = 1 - np.exp(-np.exp(cal['a_hat'] + cal['gamma']*te.LAI_s2.values + cal['delta']*te.male.values)
                      * np.expm1(cal['b']*10)/cal['b'])
    axh.hist(np.clip(pred, 0, lim), bins=60, range=(0, lim), color=BLUE, alpha=0.55, linewidth=0)
    axh.set_xlim(0, lim); axh.set_yticks([])
    axh.set_xlabel('Predicted 10-year mortality from LAI age')
    for s in ('left', 'right', 'top'): axh.spines[s].set_visible(False)
    axh.text(lim*0.99, axh.get_ylim()[1]*0.75, 'participants', fontsize=6, color=GREY, ha='right', va='center')
    save(fig, 'Fig3_calibration', 90)
    plt.close(fig)

# ---------------------------------------------------------------- Figure 5
def fig5():
    """Worked example: contributions, LAI_raw, the age/sex reference and the gap."""
    W = json.load(open('worked_example.json'))
    yrs = W['years']; inp = W['input']
    lab = {'grip_def': f"Grip strength ({inp['grip_kg']:.0f} kg)",
           'nonhdl_high': f"Non-HDL cholesterol ({inp['tc']-inp['hdl']:.0f} mg/dL)",
           'sbp_high': f"Systolic blood pressure ({inp['sbp']:.0f} mmHg)",
           'vitd_low': f"25(OH)D ({inp['vitd_ngml']:.0f} ng/mL)",
           'whtr_high': f"Waist-to-height ratio ({inp['waist_cm']/inp['height_cm']:.2f})",
           'ggt_high': f"GGT ({inp['ggt']:.0f} U/L)",
           'egfr_low': "eGFR (84.4 mL/min/1.73 m$^2$)",
           'crp_high': f"C-reactive protein ({inp['crp_mgl']:.1f} mg/L)",
           'hdl_low': f"HDL cholesterol ({inp['hdl']:.0f} mg/dL)",
           'hba1c_high': f"HbA1c ({inp['hba1c']:.1f}%)",
           'tg_high': f"Triglycerides ({inp['tg']:.0f} mg/dL)"}
    items = [(k, v) for k, v in sorted(yrs.items(), key=lambda kv: -kv[1]) if v > 0]
    fig, ax = plt.subplots(figsize=(6.9, 4.3))
    cum = 0.0
    for i, (k, v) in enumerate(items):
        ax.barh(i, v, left=cum, height=0.62, color=BLUE, edgecolor='white', linewidth=0.5, zorder=3)
        ax.text(cum + v + 0.22, i, f'+{v:.2f}', va='center', ha='left', fontsize=6.8)
        cum += v
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lab[k] for k in [k for k, _ in items]], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel('Cumulative contribution to LAI$_{raw}$, years')
    ax.set_xlim(0, 24.5)
    n = len(items)
    yb = n + 0.35                      # bracket row, below the bars
    c, raw = W['c'], W['LAI_raw']
    for x, txt, col in [(c, f'age/sex reference\nc(54, male) = {c:.2f}', GREY),
                        (raw, f'LAI$_{{raw}}$ = {raw:.2f}', BLUE)]:
        ax.plot([x, x], [yb - 0.26, yb + 0.26], color=col, linewidth=1.2, zorder=4, clip_on=False)
        ax.text(x, yb + 0.42, txt, ha='center', va='top', fontsize=6.8, color=col, clip_on=False)
    ax.annotate('', xy=(raw, yb), xytext=(c, yb),
                arrowprops=dict(arrowstyle='<|-|>', color=RED, linewidth=1.0, mutation_scale=7), clip_on=False)
    ax.text((c + raw)/2, yb - 0.20, f"acceleration +{W['LAI_accel']:.1f} years", ha='center', va='bottom',
            fontsize=7.2, color=RED, clip_on=False)
    ax.set_ylim(n + 2.05, -0.7)
    ax.set_title('Worked example: how LAI age is assembled for a man aged 54\n'
                 'LAI age = 54 + 12.2 = 66.2 years', fontsize=8.2, loc='left', pad=6)
    save(fig, 'Fig5_worked_example', 175)
    plt.close(fig)

# ---------------------------------------------------------------- Figure 7
def fig7():
    """Outcome leakage through imputation."""
    L = pd.read_csv('tables_en/Table_S20_leakage_C_CI.csv')
    main = L[L['sample'].str.startswith('test split')].copy()
    grip = L[L['sample'].str.startswith('2011')].copy()
    order = ['LAI, scheme 1 (outcome in imputation)', 'LAI without grip, scheme 1',
             'LAI, scheme 2 (no outcome)', 'LAI without grip, scheme 2', 'PhenoAge']
    main = main.set_index('label').loc[order].reset_index()
    short = {'LAI, scheme 1 (outcome in imputation)': 'LAI\nscheme 1',
             'LAI without grip, scheme 1': 'LAI without grip\nscheme 1',
             'LAI, scheme 2 (no outcome)': 'LAI\nscheme 2',
             'LAI without grip, scheme 2': 'LAI without grip\nscheme 2',
             'PhenoAge': 'PhenoAge'}
    cols = [RED, '#c99a98', BLUE, '#9fc0d8', ORANGE]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.5), gridspec_kw={'width_ratios': [5, 2], 'wspace': 0.30})
    ax = axes[0]
    for i, (r, col) in enumerate(zip(main.itertuples(), cols)):
        ax.bar(i, r.C, 0.68, color=col, edgecolor='white', linewidth=0.6, zorder=3)
        ax.errorbar(i, r.C, yerr=[[r.C - r.CI_low], [r.CI_high - r.C]], color='#20262c',
                    capsize=2.4, linewidth=0.9, zorder=4)
        ax.text(i, r.CI_high + 0.004, f'{r.C:.4f}', ha='center', va='bottom', fontsize=6.6)
    ax.set_xticks(range(5)); ax.set_xticklabels([short[l] for l in main.label], fontsize=6.8)
    ax.set_ylim(0.75, 0.892); ax.set_ylabel('C-index, all-cause mortality')
    ax.set_title('C-index under the two imputation schemes,\nwith and without the grip term', fontsize=8.2, loc='left', pad=6)
    ax.text(0.02, 0.975, 'validation split, n = 8,594', transform=ax.transAxes, fontsize=6.4, color=GREY, va='top')
    ax2 = axes[1]
    g = grip.set_index('label').loc[['LAI, scheme 2 (no outcome)', 'LAI without grip, scheme 2']].reset_index()
    for i, (r, col) in enumerate(zip(g.itertuples(), [BLUE, '#9fc0d8'])):
        ax2.bar(i, r.C, 0.62, color=col, edgecolor='white', linewidth=0.6, zorder=3)
        ax2.errorbar(i, r.C, yerr=[[r.C - r.CI_low], [r.CI_high - r.C]], color='#20262c',
                     capsize=2.4, linewidth=0.9, zorder=4)
        ax2.text(i, r.CI_high + 0.004, f'{r.C:.4f}', ha='center', va='bottom', fontsize=6.6)
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(['with grip', 'without grip'], fontsize=6.8)
    ax2.set_ylim(0.75, 0.892); ax2.set_ylabel('C-index, all-cause mortality')
    ax2.set_title('Where grip was measured', fontsize=8.2, loc='left', pad=6)
    ax2.text(0.03, 0.975, '2011–2014, n = 2,237', transform=ax2.transAxes, fontsize=6.4, color=GREY, va='top')
    save(fig, 'Fig7_outcome_leakage', 175)
    plt.close(fig)




LABELS = {
 'crp_high': 'C-reactive protein, per log unit above 2.1 mg/L',
 'egfr_low': 'eGFR, per 10 mL/min/1.73 m$^2$ below 90',
 'rdw_high': 'Red cell distribution width, per 1% above 14.5',
 'alp_high': 'Alkaline phosphatase, per 10 U/L above the sex threshold',
 'ggt_high': 'GGT, per log unit above the sex threshold',
 'wbc_off': 'White blood cells, per 10$^3$/$\\mu$L outside 4–11',
 'lymph_low': 'Lymphocytes, per 1% below 20',
 'albumin_low': 'Albumin, per 1 g/L below 39.7',
 'hba1c_high': 'HbA1c, per 0.1% above 5.6',
 'grip_def': 'Grip strength, per 1 SD below the age/sex median',
 'vitd_low': '25(OH)D, per log unit below 20 ng/mL',
 'b12_low': 'Vitamin B12, per log unit below 180 pg/mL',
 'folate_low': 'Serum folate, per log unit below 4 ng/mL',
 'hdl_low': 'HDL cholesterol, per 5 mg/dL below the sex threshold',
 'tg_high': 'Triglycerides, per 25 mg/dL above 150',
 'sbp_high': 'Systolic blood pressure, per 10 mm Hg above 120',
 'whtr_high': 'Waist-to-height ratio, per 0.1 above 0.5',
 'nonhdl_high': 'Non-HDL cholesterol, per 10 mg/dL above 130'}

# ---------------------------------------------------------------- Figure 2
def fig2():
    """Index weights with bootstrap intervals, in years per unit of penalty."""
    B = pd.read_csv('tables_en/Table_2b_weights_and_constants.csv')
    B = B[B.section == 'weight'].copy()
    B['lab'] = B.key.map(LABELS)
    B = B.sort_values('value')
    cmap = {'all-cause': BLUE, 'CVD': ORANGE, 'external (CTT)': GREY}
    fig, ax = plt.subplots(figsize=(6.9, 4.6))
    for i, r in enumerate(B.itertuples()):
        col = cmap[r.trained_on]
        FLOOR = 0.016
        lo_raw = r.CI_low_years if not np.isnan(r.CI_low_years) else r.value
        hi = r.CI_high_years if not np.isnan(r.CI_high_years) else r.value
        lo = max(lo_raw, FLOOR)
        if r.trained_on != 'external (CTT)':
            ax.plot([lo, hi], [i, i], color=col, linewidth=1.3, solid_capstyle='butt', zorder=2)
            if lo_raw < FLOOR:
                ax.plot(FLOOR, i, '<', color=col, markersize=3.4, zorder=3)
        ax.plot(r.value, i, 'o', color=col, markersize=4.6, markeredgecolor='white',
                markeredgewidth=0.5, zorder=3)
        ax.text(hi*1.14 if r.trained_on != 'external (CTT)' else r.value*1.14, i,
                f'{r.value:.2f}', va='center', ha='left', fontsize=6.4, color='#20262c')
    ax.set_yticks(range(len(B))); ax.set_yticklabels(B.lab, fontsize=6.9)
    ax.set_xscale('log'); ax.set_xlim(0.0135, 45)
    ax.set_xticks([0.02, 0.1, 0.5, 2, 10]); ax.set_xticklabels(['0.02', '0.1', '0.5', '2', '10'])
    ax.set_xlabel('Years of biological age per unit of penalty (log scale)')
    ax.set_ylim(-0.8, len(B) - 0.2)
    hs = [plt.Line2D([], [], color=c, marker='o', linestyle='-', markersize=4.2, label=l)
          for l, c in [('estimated on all-cause mortality', BLUE), ('estimated on cardiovascular mortality', ORANGE),
                       ('external weight (CTT meta-analysis, no interval)', GREY)]]
    ax.legend(handles=hs, frameon=False, loc='lower right', fontsize=6.3, handletextpad=0.5)
    ax.set_title('Index weights with 95% cluster-bootstrap intervals', fontsize=8.4, loc='left', pad=6)
    save(fig, 'Fig2_weights_forest', 175)
    plt.close(fig)

# ---------------------------------------------------------------- Figure 4
def fig4():
    """Survey-weighted distribution of LAI acceleration by clinical group."""
    import compute_index as CIX
    D = pd.read_parquet('lai_analytic.parquet')
    S = pd.read_parquet('scores_v11.parquet')
    W = json.load(open('LAI_B_v1.0_weights.json'))['center']
    A = S[['SEQN','age','male','w','raw_s2']].merge(
        D[['SEQN','bmi','hypertension','diabetes','sbp','hba1c']], on='SEQN')
    A['acc'] = A.raw_s2 - (W['a0'] + W['a1']*A.age + W['a2']*A.male)
    groups = [('Whole cohort', pd.Series(True, index=A.index), '#5b7c99'),
              ('Healthy subgroup', CIX.healthy_mask(A), '#2e7d5b'),
              ('Obesity (BMI $\\geq$ 30)', A.bmi >= 30, ORANGE),
              ('Diabetes', A.diabetes == 1, RED)]
    fig, axes = plt.subplots(4, 1, figsize=(6.9, 5.4), sharex=True)
    bins = np.arange(-20, 46, 1.25)
    for ax, (lab, m, col) in zip(axes, groups):
        d = A[m.values]
        wm = np.average(d.acc, weights=d.w)
        srt = d.sort_values('acc'); cw = np.cumsum(srt.w.values) / srt.w.values.sum()
        med = float(np.interp(0.5, cw, srt.acc.values))
        ax.hist(d.acc, bins=bins, weights=d.w/d.w.sum()/1.25, color=col, alpha=0.30,
                histtype='stepfilled', linewidth=0)
        ax.hist(d.acc, bins=bins, weights=d.w/d.w.sum()/1.25, color=col, histtype='step', linewidth=1.0)
        ax.axvline(0, color=GREY, linewidth=0.8, linestyle=':')
        ax.axvline(wm, ymax=0.55, color=col, linewidth=1.4)
        ax.set_ylabel('density')
        ax.text(0.995, 0.92, lab, transform=ax.transAxes, ha='right', va='top', fontsize=7.6)
        ax.text(0.995, 0.70, f'n = {len(d):,}   weighted mean {wm:+.2f} y   weighted median {med:+.2f} y',
                transform=ax.transAxes, ha='right', va='top', fontsize=6.6, color='#20262c')
        ax.margins(y=0.02)
    axes[0].text(0.012, 0.92, 'dotted line: zero\nsolid line: weighted mean', transform=axes[0].transAxes,
                 ha='left', va='top', fontsize=6.2, color=GREY)
    axes[-1].set_xlabel('LAI acceleration, years')
    axes[-1].set_xlim(-20, 45)
    fig.suptitle('Survey-weighted distribution of LAI acceleration by clinical group',
                 fontsize=8.4, x=0.085, ha='left', y=0.975)
    fig.subplots_adjust(hspace=0.16, top=0.9)
    save(fig, 'Fig4_acceleration_distributions', 175)
    plt.close(fig)

# ---------------------------------------------------------------- Figure 6
def fig6():
    """Dose-response for B12 and folate, three model variants."""
    NC = json.load(open('nutrient_curves.json'))
    DM = pd.read_parquet('lai_analytic.parquet')
    panels = [('b12', 'Vitamin B12, pg/mL (= ng/L)', 180.0, [150, 250, 370, 800, 1200], (120, 1800)),
              ('folate_ngml', 'Serum folate, ng/mL', 4.0, [3, 6, 10, 20, 40], (2.6, 55))]
    variants = [('main', 'Main model'), ('excl_2y', 'Excluding deaths in the\nfirst 2 years'),
                ('supp_adj', 'Adjusted for\nsupplement use')]
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.1), sharey='row')
    for r, (key, xlab, thr, marks, xlim) in enumerate(panels):
        for c, (vk, vlab) in enumerate(variants):
            ax = axes[r, c]
            cu = NC[f'{key}|{vk}']
            xs, lhr, se = np.array(cu['xs']), np.array(cu['lhr']), np.array(cu['se'])
            hr, lo, hi = np.exp(lhr), np.exp(lhr - 1.96*se), np.exp(lhr + 1.96*se)
            ax.axvspan(xlim[0], thr, color=RED, alpha=0.07, linewidth=0)
            ax.axvline(thr, color=RED, linewidth=1.0, linestyle=(0, (5, 3)))
            ax.axhline(1.0, color=GREY, linewidth=0.7, linestyle=':')
            ax.fill_between(xs, lo, hi, color=BLUE, alpha=0.18, linewidth=0)
            ax.plot(xs, hr, color=BLUE, linewidth=1.5)
            p1, p99 = np.percentile(DM[key].dropna().values, [1, 99])
            for mv in marks:
                j = int(np.argmin(np.abs(xs - mv)))
                inside = p1 <= mv <= p99
                ax.plot(xs[j], hr[j], 'o', color=BLUE, markersize=3.6,
                        markerfacecolor=BLUE if inside else 'white',
                        markeredgecolor=BLUE, markeredgewidth=0.9, zorder=4)
                if not inside:
                    ax.plot([xs[j], xs[j]], [lo[j], hi[j]], color=BLUE, linewidth=0.9, zorder=3)
            ax.set_xscale('log'); ax.set_xlim(*xlim)
            ax.set_xticks(marks); ax.set_xticklabels([str(m) for m in marks])
            ax.minorticks_off()
            if r == 0: ax.set_title(vlab, fontsize=7.6, loc='left', pad=4)
            if c == 0: ax.set_ylabel(f"HR versus the median ({cu['ref']:.0f})")
            ax.set_xlabel(xlab)
        axes[r, 0].set_ylim(0.6, 1.5 if r == 0 else 2.05)
    axes[0, 0].text(0.04, 0.95, 'shaded: below the frozen threshold', transform=axes[0, 0].transAxes,
                    fontsize=6.0, color=RED, va='top')
    axes[1, 0].text(0.04, 0.95, 'open marker: outside the spline range\n(linear extrapolation)',
                    transform=axes[1, 0].transAxes, fontsize=6.0, color=BLUE, va='top')
    fig.suptitle('Adjusted hazard ratios for serum B12 and folate, restricted cubic splines',
                 fontsize=8.4, x=0.072, ha='left', y=1.0)
    fig.subplots_adjust(hspace=0.62, wspace=0.10, top=0.82)
    save(fig, 'Fig6_nutrient_doseresponse', 175)
    plt.close(fig)

# ---------------------------------------------------------------- Figure S1
def figS1():
    """Appendix diagnostics: penalty selection, centering, imputation, coverage."""
    D = pd.read_parquet('lai_analytic.parquet')
    L = pd.read_parquet('mice_long_noout.parquet')
    S12 = pd.read_csv('tables_en/Table_S12_lambda_cv.csv')
    S11 = pd.read_csv('tables_en/Table_S11_centering_check_test.csv')
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.2))
    # a: ridge penalty
    ax = axes[0, 0]
    A = S12[S12.model.str.startswith('A ')].sort_values('lambda')
    ax.plot(A['lambda'] + 0.1, A.cv_loglik, '-o', color=BLUE, markersize=3.4, linewidth=1.1)
    sel = A[A['lambda'] == 3.0].iloc[0]
    ax.plot(sel['lambda'] + 0.1, sel.cv_loglik, 'o', markersize=8, markerfacecolor='none',
            markeredgecolor=RED, markeredgewidth=1.2)
    ax.annotate('selected $\\lambda$ = 3', xy=(sel['lambda'] + 0.1, sel.cv_loglik),
                xytext=(6, -14), textcoords='offset points', fontsize=6.4, color=RED)
    ax.set_xscale('log'); ax.set_xlabel('$\\lambda$ + 0.1 (log scale)')
    ax.set_ylabel('Held-out log-likelihood')
    ax.set_title('Ridge penalty chosen by 10-fold cross-validation', fontsize=7.6, loc='left', pad=4)
    # b: centering check
    ax = axes[0, 1]
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.plot(S11.age_decade, S11.women, '-o', color=BLUE, markersize=3.6, linewidth=1.1, label='women')
    ax.plot(S11.age_decade, S11.men, '--s', color=ORANGE, markersize=3.4, linewidth=1.1, label='men')
    ax.set_xticks(S11.age_decade); ax.set_xticklabels(['30–39','40–49','50–59','60–69','70–79'])
    ax.set_xlabel('Age decade'); ax.set_ylabel('Mean LAI acceleration, years')
    ax.legend(frameon=False, fontsize=6.4, loc='upper right')
    ax.set_title('Mean acceleration in the healthy subgroup (validation split)', fontsize=7.6, loc='left', pad=4)
    # c: observed vs imputed
    ax = axes[1, 0]
    specs = [('grip', 'grip', 'Grip, kg'), ('log_b12', 'log_b12', 'ln B12'),
             ('log_crp_mgl', 'log_crp_mgl', 'ln CRP'), ('log_tg', 'log_tg', 'ln TG')]
    miss = D.set_index('SEQN')
    data, pos, ticks = [], [], []
    for i, (dc, lc, lab) in enumerate(specs):
        obs = D[dc].dropna().values
        mu, sd = obs.mean(), obs.std()
        was_missing = L.SEQN.map(miss[dc].isna())
        imp = L.loc[was_missing.values, lc].values
        data += [(obs - mu)/sd, (imp - mu)/sd]
        pos += [i*1.0 - 0.17, i*1.0 + 0.17]; ticks.append(i*1.0)
    bp = ax.boxplot(data, positions=pos, widths=0.28, showfliers=False, patch_artist=True,
                    medianprops=dict(color='#20262c', linewidth=0.9))
    for j, b in enumerate(bp['boxes']):
        b.set_facecolor(BLUE if j % 2 == 0 else ORANGE); b.set_alpha(0.65); b.set_linewidth(0.7)
    ax.axhline(0, color=GREY, linewidth=0.7, linestyle=':')
    ax.set_xticks(ticks); ax.set_xticklabels([s[2] for s in specs], fontsize=6.4)
    ax.set_ylabel('z-score vs observed')
    ax.set_ylim(-3.2, 3.2)
    ax.text(0.02, 0.03, 'blue: observed    orange: imputed', transform=ax.transAxes, fontsize=6.2, color=GREY)
    ax.set_title('Observed and imputed distributions', fontsize=7.6, loc='left', pad=4)
    # d: coverage heatmap
    ax = axes[1, 1]
    feats = [('crp_mgl','CRP'), ('grip','Grip'), ('b12','B12'), ('folate_ngml','Folate'),
             ('vitd_ngml','Vitamin D'), ('tg','Triglycerides'), ('phq9','PHQ-9'), ('sleep_h','Sleep')]
    cycles = sorted(D.cycle.unique())
    M = np.array([[100*D.loc[D.cycle == c, f].notna().mean() for c in cycles] for f, _ in feats])
    im = ax.imshow(M, cmap='viridis', vmin=0, vmax=100, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=5.6,
                    color='white' if M[i, j] < 60 else '#20262c')
    ax.set_xticks(range(len(cycles))); ax.set_xticklabels([str(c)[2:] for c in cycles], fontsize=6.2)
    ax.set_yticks(range(len(feats))); ax.set_yticklabels([n for _, n in feats], fontsize=6.4)
    ax.set_xlabel('NHANES cycle (start year, 20xx)')
    ax.set_title('Share measured, % — features with gaps', fontsize=7.6, loc='left', pad=4)
    for k, axx in zip('abcd', axes.ravel()):
        axx.text(-0.20, 1.17, k, transform=axx.transAxes, fontsize=9, fontweight='bold', va='top')
    fig.subplots_adjust(hspace=0.42, wspace=0.30)
    save(fig, 'FigS1_appendix_diagnostics', 175)
    plt.close(fig)

# ---------------------------------------------------------------- Figure S2
def figS2():
    """Exploratory spline model of the nutrient block (sensitivity row 11)."""
    SP = json.load(open('splines_nutrients.json'))
    D = pd.read_parquet('lai_analytic.parquet')
    pos = lambda z: np.maximum(z, 0.0)
    def rcs(x, k):
        k = np.asarray(k, float); t1, tk1, tk = k[0], k[-2], k[-1]; out = [x]
        for j in range(len(k)-2):
            kj = k[j]
            out.append((pos(x-kj)**3 - pos(x-tk1)**3*(tk-kj)/(tk-tk1) + pos(x-tk)**3*(tk1-kj)/(tk-tk1))/(tk-t1)**2)
        return np.column_stack(out)
    spec = [('vitd_low', 'vitd_ngml', '25(OH)D, ng/mL', 20.0, 'Vitamin D'),
            ('b12_low', 'b12', 'B12, pg/mL', 180.0, 'B12'),
            ('folate_low', 'folate_ngml', 'Serum folate, ng/mL', 4.0, 'Folate')]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.4))
    g = SP['gamma']
    for ax, (pen, src, xlab, thr, nm) in zip(axes, spec):
        kn = SP['knots'][pen]
        co = np.array([SP['coefs'][f'{pen}_s{j}'] for j in range(len(kn)-1)])
        v = D[src].dropna().values
        xs = np.exp(np.linspace(np.log(np.percentile(v, 0.5)), np.log(np.percentile(v, 99.5)), 200))
        lp = rcs(np.log(xs), kn) @ co
        yrs = (lp - lp.min()) / g
        ax.plot(xs, yrs, color=BLUE, linewidth=1.6)
        ax.axvline(thr, color=RED, linewidth=1.0, linestyle=(0, (5, 3)))
        ax.set_xscale('log'); ax.set_xlabel(xlab)
        ax.set_title(f'{nm}  (threshold {thr:g})', fontsize=7.6, loc='left', pad=4)
        ax.minorticks_off()
        tk = [t for t in [4, 10, 20, 50, 200, 500, 1000, 2000] if xs.min() <= t <= xs.max()]
        ax.set_xticks(tk); ax.set_xticklabels([str(t) for t in tk])
    axes[0].set_ylabel('Contribution to risk, years')
    fig.suptitle('Exploratory spline model of the nutrient block; dashed line = frozen threshold',
                 fontsize=8.2, x=0.055, ha='left', y=1.0)
    fig.subplots_adjust(wspace=0.28, top=0.82)
    save(fig, 'FigS2_nutrient_splines', 175)
    plt.close(fig)

FIGS = {k: v for k, v in list(globals().items()) if k.startswith('fig') and callable(v)}
if __name__ == '__main__':
    apply_figure_style()
    for w in (sys.argv[1:] or ['fig1','fig2','fig3','fig4','fig5','fig6','fig7','figS1','figS2']):
        FIGS[w]()
