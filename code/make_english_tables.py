"""LAI-B v1.0 — English versions of every result table, numbered for the manuscript."""
import pandas as pd, numpy as np, json, os

OUT = 'tables_en'
os.makedirs(OUT, exist_ok=True)

COL = {
 'признак':'feature','исход':'outcome','beta':'beta','se':'SE','ci_lo':'CI_low','ci_hi':'CI_high',
 'fmi':'FMI','лет_на_единицу':'years_per_unit','показатель':'measure','C':'C_index','n':'n',
 'dC':'delta_C','не_хуже_PhenoAge':'non_inferior_to_PhenoAge',
 'не_хуже_PhenoAge (нижняя > -0.02)':'non_inferior_to_PhenoAge','HR_1SD':'HR_per_1SD','p':'p_value',
 'LRT_chi2':'LRT_chi2','logLik_без_LAI':'logLik_without_LAI','logLik_с_LAI':'logLik_with_LAI',
 'дециль':'decile','ожидаемая_10лет':'predicted_10y_mortality','наблюдаемая_10лет':'observed_10y_mortality',
 'разрез':'stratifier','группа':'group','смертей':'deaths','C_LAI':'C_LAI','C_PhenoAge':'C_PhenoAge',
 'блок':'block','среднее_лет':'mean_years','доля_с_ненулевым_%':'pct_with_nonzero',
 'доля_суммы_%':'pct_of_total','среднее':'mean','SD':'SD','медиана':'median',
 'анализ':'analysis','n_test':'n_test','C_все':'C_all_cause','C_ССЗ':'C_CVD','dC_все':'delta_C_all_cause',
 'dC_ССЗ':'delta_C_CVD','что_изменилось':'what_changed','C_база_та_же_подвыборка':'C_base_same_subsample',
 'источник':'source_variable','n_обуч_измерено':'n_training_measured',
 'лет_полные_случаи':'years_complete_cases','лет_основная_модель':'years_main_model','отношение':'ratio',
 'вариант':'variant','примечание':'note','C_LAI_B_plus':'C_LAI_B_plus','C_LAI_B':'C_LAI_B',
 'phq9_лет':'PHQ9_years','sleep_лет':'sleep_years','Шаг':'step','N':'n',
 'по протоколу':'per_protocol','фактически':'observed_in_data','циклов_измерено':'cycles_measured',
 'нет_в_циклах':'absent_in_cycles','n_измерено':'n_measured','доля_когорты_%':'pct_of_cohort',
 'вердикт':'verdict','переменные':'variables','циклов':'n_cycles','циклы':'cycles','доля_%':'pct','n_изм':'n_measured','C_все_причины':'C_all_cause','C_ССЗ':'C_CVD',
}
VAL = {
 'все причины':'all-cause','ССЗ':'CVD','внешний (CTT)':'external (CTT)',
 'LAI-возраст':'LAI age','PhenoAge':'PhenoAge','паспортный возраст':'chronological age',
 'LAI-ускорение':'LAI acceleration','PhenoAge-ускорение':'PhenoAge acceleration',
 'пол':'sex','возраст':'age','раса/этничность':'race/ethnicity','здоровая подгруппа':'healthy subgroup',
 'женщины':'women','мужчины':'men','здоровые':'healthy','остальные':'others',
 'вся выборка':'whole cohort','ожирение (ИМТ>=30)':'obesity (BMI≥30)','диабет':'diabetes',
 'воспаление':'inflammation','почки':'kidney','печень':'liver','кровь':'blood',
 'метаболизм':'metabolism','липиды':'lipids','давление и состав тела':'BP & body composition',
 'сила':'strength','нутриенты':'nutrients',
 'LAI с силой хвата':'LAI including grip strength','LAI без силы хвата':'LAI excluding grip strength',
 'без смертей первых 2 лет':'excluding deaths in first 2 years',
 'с поправкой на курение':'adjusted for smoking',
 'только измеренные PHQ-9 и сон':'measured PHQ-9 and sleep only',
 'Альбумин':'Albumin','Креатинин':'Creatinine','ЩФ':'Alkaline phosphatase','ГГТ':'GGT',
 'hs-CRP':'hs-CRP','Лейкоциты':'WBC','Лимфоциты %':'Lymphocytes %','RDW':'RDW','MCV':'MCV',
 'Глюкоза сыворотки':'Glucose (serum)','Глюкоза натощак':'Glucose (fasting)','HbA1c':'HbA1c',
 'Общий холестерин':'Total cholesterol','ЛПВП':'HDL cholesterol','Триглицериды':'Triglycerides',
 'Сила хвата':'Grip strength','25(OH)D':'25(OH)D','B12':'Vitamin B12','Фолат сыворотки':'Serum folate',
 'B6 (PLP)':'Vitamin B6 (PLP)','Талия':'Waist circumference','Рост':'Height','ИМТ':'BMI',
 'САД':'Systolic BP','Сон, часов':'Sleep, hours','PHQ-9 (сумма 9 пунктов)':'PHQ-9 (sum of 9 items)',
 'совпало':'matches protocol',
}
TXT = [
 ('Всего участников NHANES 1999–2018 (10 циклов)','All NHANES participants 1999–2018 (10 cycles)'),
 ('Возраст на осмотре 30–79 лет','Age at examination 30–79 years'),
 ('ELIGSTAT = 1','ELIGSTAT = 1 (eligible for mortality linkage)'),
 ('Прошли MEC-осмотр (вес MEC > 0)','Completed MEC examination (MEC weight > 0)'),
 ('Известны статус и время наблюдения','Vital status and follow-up time known'),
 ('Исключены беременные (RIDEXPRG = 1)','Pregnant participants excluded (RIDEXPRG = 1)'),
 ('Исключены t ≤ 0','Follow-up time t ≤ 0 excluded'),
 ('ИТОГО когорта','Analytic cohort'),
 ('смертей от всех причин','All-cause deaths'),
 ('смертей от ССЗ (UCOD 001/005)','CVD deaths (UCOD 001 / 005)'),
 ('САД взято по 1-му измерению (2-го и 3-го нет)','Systolic BP from reading 1 (readings 2 and 3 absent)'),
 ('денормальных нулей .XPT исправлено','Denormal .XPT zeros corrected'),
 ('РАСХОЖДЕНИЕ: в 2001–2002 переменная называется LBDSCR, не LBXSCR',
  'DISCREPANCY: named LBDSCR in 2001–2002, not LBXSCR'),
 ('РАСХОЖДЕНИЕ: в 2001–2002 переменная называется LBDSAPSI, не LBXSAPSI',
  'DISCREPANCY: named LBDSAPSI in 2001–2002, not LBXSAPSI'),
 ('РАСХОЖДЕНИЕ: в 2003–2004 переменная LBXHDD, а не LBDHDD; LBDHDD только с 2005',
  'DISCREPANCY: LBXHDD in 2003–2004, not LBDHDD; LBDHDD only from 2005'),
 ('РАСХОЖДЕНИЕ: в 2013–2014 переменная LBDB12, не LBXB12',
  'DISCREPANCY: named LBDB12 in 2013–2014, not LBXB12'),
 ('РАСХОЖДЕНИЕ: три метода и три имени; 2011–2018 это LBDFOT (LC-MS/MS), в протоколе не упомянут',
  'DISCREPANCY: three assays and three variable names; 2011–2018 is LBDFOT (LC-MS/MS), absent from protocol'),
 ('уточнение: LBDVIDMS в 2001–2006, LBXVIDMS в 2007–2018; в 1999–2000 не измерялся',
  'clarification: LBDVIDMS in 2001–2006, LBXVIDMS in 2007–2018; not measured in 1999–2000'),
 ('совпало (LBXSGTSI во всех 10 циклах)','matches protocol (LBXSGTSI in all 10 cycles)'),
 ('совпало: протокол верно указал отсутствие в 2011–2014 и смену единиц',
  'matches protocol, including the 2011–2014 gap and the change of units'),
 ('совпало (подвыборка натощак, ~46%)','matches protocol (fasting subsample, ~46%)'),
 ('совпало (MGDCGSZ, только 2011–2014)','matches protocol (MGDCGSZ, 2011–2014 only)'),
 ('совпало (LBXPLP, только 2005–2010)','matches protocol (LBXPLP, 2005–2010 only)'),
 ('совпало (SLD010H 2005–2014, SLD012 2015–2018)','matches protocol (SLD010H 2005–2014, SLD012 2015–2018)'),
 ('совпало; у 605 человек есть только 1-е измерение, у 1689 нет ни одного',
  'matches protocol; 605 participants have reading 1 only, 1689 have none'),
 ('исключены','excluded'),('только 2011–2014','2011–2014 only'),
 ('основная модель','main model'),('без нутриентов','without nutrients'),
 ('без внешнего веса не-ЛПВП','without the external non-HDL weight'),
 ('без смертей в первые 2 года','excluding deaths in the first 2 years'),
 ('eGFR порог 60 вместо 90','eGFR threshold 60 instead of 90'),
 ('хват по EWGSOP2, без награды','grip strength per EWGSOP2, no reward term'),
 ('глюкоза натощак + HbA1c','fasting glucose alongside HbA1c'),
 ('все признаки на всех причинах','all features trained on all-cause mortality'),
 ('только полные случаи (поблочно)','complete cases only (block by block)'),
 ('без весов выборки','without survey weights'),
 ('временная валидация','temporal validation'),
 ('нутриенты сплайнами','nutrients as splines'),
 ('nonhdl_high исключён из индекса','nonhdl_high removed from the index'),
 ('модель B не используется','model B not used'),
 ('обучение 1999–2010, проверка 2015–2018','trained on 1999–2010, tested on 2015–2018'),
 ('4 узла на ln-шкале','4 knots on the ln scale'),
 ('подвыборка натощак','fasting subsample'),
 ('глобально полных случаев','complete cases across all features'),
 ('веса по признакам в','per-feature weights in'),
 ('проверочная часть 2011–2014, хват измерен; PhenoAge недоступен (в этих циклах нет CRP)',
  'test set 2011–2014 with measured grip; PhenoAge unavailable (no CRP in these cycles)'),
 ('паспортный возраст','chronological age'),
 ('нет в','absent in'),
 ('phq9 (все 9 пунктов)','PHQ-9 (all 9 items)'),
]

def tr_text(s):
    if not isinstance(s, str):
        return s
    if s in VAL:
        return VAL[s]
    out = s
    for ru, en in sorted(TXT, key=lambda z: -len(z[0])):
        out = out.replace(ru, en)
    for ru, en in sorted(VAL.items(), key=lambda z: -len(z[0])):
        out = out.replace(ru, en)
    return out

def conv(src, dst, caption):
    d = pd.read_csv(src)
    d.columns = [COL.get(c, c) for c in d.columns]
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].map(tr_text)
    d.to_csv(f'{OUT}/{dst}', index=False, encoding='utf-8-sig')
    return dst, caption, d.shape

JOBS = [
 ('flowchart.csv','Table_1_cohort_flow.csv','Cohort selection, NHANES 1999–2018 linked to NCHS 2019 mortality'),
 ('vesa_LAI_B.csv','Table_2_index_weights.csv','LAI-B v1.0 weights: beta, 95% CI, FMI, years per penalty unit'),
 ('validaciya_C.csv','Table_3a_discrimination.csv',"Harrell's C-index on the held-out 30%"),
 ('validaciya_dC.csv','Table_3b_delta_C.csv','Difference in C-index versus PhenoAge, cluster bootstrap 1000'),
 ('validaciya_HR.csv','Table_3c_hazard_ratios.csv','Hazard ratio per 1 SD of acceleration, adjusted for age and sex'),
 ('validaciya_dobavochnaya.csv','Table_3d_added_value.csv','Likelihood-ratio test for value added beyond PhenoAge'),
 ('chuvstvitelnost.csv','Table_4_sensitivity.csv','Sensitivity analyses 1–11'),
 ('sravnenie_LAI_B_plus.csv','Table_5_LAI_B_plus.csv','LAI-B+ versus LAI-B and PhenoAge, cycles 2005–2018'),
 ('sverka_peremennykh.csv','Table_S1_variable_audit.csv','Variable audit against NHANES documentation, 26 measures x 10 cycles'),
 ('nhanes/coverage.csv','Table_S2_feature_coverage.csv','Share of the cohort with each feature measured'),
 ('polnye_sluchai_po_priznakam.csv','Table_S3_complete_case_weights.csv','Per-feature weights re-estimated on measured values only'),
 ('kalibrovka.csv','Table_S4_calibration.csv','Calibration by decile of predicted 10-year mortality'),
 ('podgruppy.csv','Table_S5_subgroups.csv','Discrimination by sex, age, race/ethnicity and health status'),
 ('vklad_blokov.csv','Table_S6_block_contributions.csv','Contribution of feature blocks, in years'),
 ('raspredelenie.csv','Table_S7_acceleration_distribution.csv','Distribution of LAI acceleration by clinical group'),
 ('grip_2011_2014.csv','Table_S8_grip_measured_cycles.csv','Discrimination in 2011–2014, where grip strength was measured'),
 ('vesa_LAI_B_plus.csv','Table_S9_LAI_B_plus_weights.csv','LAI-B+ weights'),
 ('chuvstvitelnost_LAI_B_plus.csv','Table_S10_LAI_B_plus_sensitivity.csv','LAI-B+ sensitivity analyses'),
]

if __name__ == '__main__':
    idx = []
    for src, dst, cap in JOBS:
        n, c, shape = conv(src, dst, cap)
        idx.append({'file': n, 'caption': c, 'rows': shape[0], 'cols': shape[1]})
        print(f'{n:44s} {shape[0]:>4d} x {shape[1]}')
    pd.DataFrame(idx).to_csv(f'{OUT}/Table_index.csv', index=False, encoding='utf-8-sig')
