"""v1.4 table assembly: the new within-imputation delta C table (S34) and the
updated Table 5, in which the likelihood-ratio test of LAI+ against LAI is replaced
by its D3 (Meng-Rubin) pooled version. C-indices and delta C are unchanged.

Output: posthoc/tables_v14/
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'tables_v14')
os.makedirs(OUT, exist_ok=True)
ENC = 'utf-8-sig'

S34 = pd.read_csv(os.path.join(ROOT, 'within_imputation_delta_c.csv'))
S34 = S34[['outcome', 'scale', 'imputation', 'n', 'C_LAI_age', 'C_PhenoAge', 'delta_C',
           'non_inferiority_margin', 'below_margin_minus_0.02', 'note']]
S34.to_csv(os.path.join(OUT, 'Table_S34_within_imputation_delta_C.csv'),
           index=False, encoding=ENC)

LP = pd.read_csv(os.path.join(ROOT, 'lai_plus_d3.csv'))
OLD5 = pd.read_csv(os.path.join(ROOT, 'tables_en', 'Table_5_LAI_plus.csv'))
T5 = OLD5.merge(LP[['outcome', 'D3_statistic', 'df1', 'df2', 'new_p_value', 'new_method',
                    'Wald_chi2_cross_check', 'Wald_p_value_cross_check',
                    'FMI_LAI_plus_coef', 'imputations']], on='outcome')
T5 = T5.rename(columns={'LRT_chi2': 'v1.3_LRT_chi2', 'p_value': 'v1.3_p_value',
                        'D3_statistic': 'test_statistic', 'new_p_value': 'p_value',
                        'new_method': 'method'})
T5['C_note'] = ('C_LAI_plus, C_LAI, C_PhenoAge and delta_C are unchanged from v1.3 and '
                'are computed on the imputation-averaged index')
T5['v1.3_method'] = 'single LRT on the imputation-averaged index'
T5 = T5[['outcome', 'n', 'C_LAI_plus', 'C_LAI', 'C_PhenoAge', 'delta_C', 'CI_low',
         'CI_high', 'test_statistic', 'df1', 'df2', 'p_value', 'method',
         'Wald_chi2_cross_check', 'Wald_p_value_cross_check', 'FMI_LAI_plus_coef',
         'imputations', 'v1.3_LRT_chi2', 'v1.3_p_value', 'v1.3_method', 'C_note']]
T5.to_csv(os.path.join(OUT, 'Table_5_LAI_plus.csv'), index=False, encoding=ENC)

for f in sorted(os.listdir(OUT)):
    print(f, len(pd.read_csv(os.path.join(OUT, f))), 'rows')
print()
print(T5[['outcome', 'v1.3_LRT_chi2', 'v1.3_p_value', 'test_statistic', 'p_value',
          'delta_C']].to_string(index=False))
