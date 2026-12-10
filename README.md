# Longevium Aging Index (LAI)
Research software for the NHANES 1999–2018 development and internal validation study. The frozen LAI and LAI+ scoring models are version 1.0. The associated analytical materials are from release 1.4.

## Run the calculator example
From the repository root, using Python 3.12:
```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r calculator/requirements.txt
python calculator/verify_example.py
```
On Windows activate with `.venv\Scripts\activate`. The example uses no network service or database after installation. Expected LAI age is 66.1607 years for the supplied 54-year-old example; LAI acceleration is 12.1607 years. The CSV in calculator/ gives the individual contributions. The LAI+ check varies questionnaire values in a synthetic example.

## Calculate a score
From the calculator directory:
```python
import json
from pathlib import Path
from lai_calculator import lai
inputs = json.loads(Path("worked_example.json").read_text())["input"]
score = lai(inputs, weights_file="LAI_v1.0_weights.json")
print(score["LAI_age_for_report"], score["notes"], score["years"])
```
Retain the input units in the example and the UNITS definitions in lai_calculator.py. For LAI+, supply phq9 and sleep_h and select LAI_plus_v1.0_weights.json. The calculator distinguishes the numerical score from LAI_age_for_report, which can be None for incomplete or implausible inputs or ages outside the validated range.

## Analytical materials
The code directory contains study analysis scripts. The reference directory contains selected aggregate outputs and the survey-variable audit. The file names retain analysis-package numbering; Table_S34 corresponds to manuscript Table S18. See ANALYSIS.md for inputs, recorded environments, verification targets and reproduction status. Only the local calculator checks have been executed for this distribution.

## License
Copyright © 2026 Longevium FZ-LLC.

The code, the frozen LAI and LAI+ model weights (JSON), the calculator, the worked example and the documentation in this repository are licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0); see LICENSE. Non-commercial use, including research and verification, is permitted with attribution. Commercial use requires permission from Longevium FZ-LLC.

NHANES survey data and the NCHS linked mortality files are not included in this repository and are not covered by this license; they are distributed by the US National Center for Health Statistics (see ANALYSIS.md).

## Data and citation
Public survey and mortality data are distributed by NCHS. Links and release identifiers are in ANALYSIS.md. Cite the authors and the archived software version associated with the paper. See CITATION.cff for authorship information.
