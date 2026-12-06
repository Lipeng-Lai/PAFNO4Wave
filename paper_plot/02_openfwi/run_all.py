import json
from pathlib import Path
import runpy


OUTPUT_DIR = Path(__file__).resolve().parent
CASE_SCRIPTS = (
    "01CurveVel-A.py",
    "02FlatFault-B.py",
    "03FlatFault-A.py",
    "04CurveVel-B.py",
)


metrics_path = OUTPUT_DIR / "metrics.json"
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.pop("05Marmousi", None)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

for script_name in CASE_SCRIPTS:
    runpy.run_path(str(OUTPUT_DIR / script_name), run_name="__main__")
