"""Run the supplied example with the frozen models. Requires NumPy."""
import json
from math import isclose
from pathlib import Path
from lai_calculator import lai

HERE = Path(__file__).resolve().parent
example = json.loads((HERE / "worked_example.json").read_text())
weights = str(HERE / "LAI_v1.0_weights.json")
result = lai(example["input"], weights_file=weights)
for name in ("LAI_raw", "c", "LAI_accel", "LAI_age"):
    if not isclose(result[name], example[name], rel_tol=0, abs_tol=0.00001):
        raise ValueError(f"{name}: got {result[name]}, expected {example[name]}")
for name, expected in example["years"].items():
    if not isclose(result["years"][name], expected, rel_tol=0, abs_tol=0.00001):
        raise ValueError(f"Contribution mismatch for {name}")
if result["LAI_age_for_report"] != result["LAI_age"]:
    raise ValueError("The complete worked example should yield a reportable age")
missing = example["input"].copy()
del missing["grip_kg"]
if lai(missing, weights_file=weights)["LAI_age_for_report"] is not None:
    raise ValueError("Missing grip strength should suppress the reported age")
for changes in ({"age": 80}, {"albumin_gl": 410}):
    if lai(example["input"] | changes, weights_file=weights)["LAI_age_for_report"] is not None:
        raise ValueError(f"Report gate failed for {changes}")
plus_file = str(HERE / "LAI_plus_v1.0_weights.json")
baseline = lai(example["input"] | {"phq9": 4, "sleep_h": 8}, weights_file=plus_file)
raised = lai(example["input"] | {"phq9": 9, "sleep_h": 6}, weights_file=plus_file)
plus_weights = {x["name"]: x["years_per_unit"] for x in json.loads(Path(plus_file).read_text())["features"]}
increment = plus_weights["phq9_high"] + plus_weights["sleep_off"]
if not isclose(raised["LAI_age"] - baseline["LAI_age"], increment, rel_tol=0, abs_tol=0.00001):
    raise ValueError("LAI+ incremental example failed")
print(f"PASS: LAI age {result['LAI_age']:.6f}; acceleration {result['LAI_accel']:.6f}")
print(f"PASS: report gates and LAI+ increment ({increment:.6f} years)")
