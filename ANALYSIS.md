# Research analysis and verification
Use the continuous NHANES two-year cycles 1999–2000 through 2017–2018 and the 2019 public-use mortality linkage (follow-up through December 31, 2019).
- NHANES survey files and documentation: https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx
- Mortality inputs: https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/ (NHANES_*_MORT_2019_PUBLIC.dat)
- Mortality linkage methods: https://www.cdc.gov/nchs/data/datalinkage/2019ndi-linkage-methods-and-analytic-considerations-508.pdf

## Input preparation
build_dataset.py expects nhanes/xpt/ with cycle-prefixed XPT files and nchs/ with the mortality files. The authors' source describes 176 survey files. The variable audit in reference/ records coverage. Link survey and mortality observations by respondent identifier and follow the eligibility rules in the script. It writes lai_analytic.parquet and participant flow. A separate preparation step supplies the 70:30 split stratified by cycle and death status before imputation and writes for_mice.csv. A verified executable for that step has not been identified in this distribution. Both R scripts read for_mice.csv. Scheme 1 includes outcomes for estimating weights. Scheme 2 excludes outcomes for evaluation. Both use 20 imputations. The study seed is 20261105.

## Analysis scripts
The original sequence includes build_dataset.py, penalties.py, mice_impute.R and mice_impute_noout.R, train_models.py, compute_index.py, validate_run2.py, the sensitivity analyses and LAI+ analysis. Some scripts expect earlier filenames or write into the working directory. Use a separate working copy for regeneration; preserve the released weights. Once the prepared cohort and scheme-2 imputations are available at the repository root, ph0_scores.py reads them together with the frozen constants and writes per-imputation and averaged scores. ph4_rubin_hr.py and ph5_d3_lrt.py address pooling. ph13_v14.py produces the within-imputation comparison and the corrected LAI+ D3 analysis. It also reads earlier tables under tables_en/. ph14_v14_tables.py requires their original schema. The reference CSVs are final comparison targets.

## Recorded analysis software
The v1.4 source README records Python 3.11.18, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, lifelines 0.30.3, matplotlib 3.11.2 and pyarrow 26.0.0 on Darwin arm64. The manuscript also reports R 4.5.3, mice 3.19.0, survival 3.8.12 and survey 4.5. R scripts use arrow. These are provenance records; the calculator uses a separate tested environment. A clean installation and end-to-end rerun of the study have not yet been verified for this distribution.

## Primary verification targets
- Eligible cohort: 38,922 adults and 5,630 deaths. Comparison subset: 8,594 people, 1,368 all-cause deaths, 374 cardiovascular deaths.
- All-cause C on averaged scores: LAI 0.8140036126, PhenoAge 0.8217472159 and chronological age 0.7846050206. Paired difference −0.0077437459.
- Added value of LAI acceleration alongside PhenoAge: D3 F 39.56 (all-cause) and 17.62 (cardiovascular). For LAI+ versus LAI, cardiovascular D3 F 5.64, p 0.01758. These are different comparisons.
- Check confidence intervals against reference/Table_3b_delta_C.csv and within-imputation differences against reference/Table_S34_within_imputation_delta_C.csv. Compare independent rerun outputs; reading back supplied CSVs does not reproduce an analysis.
