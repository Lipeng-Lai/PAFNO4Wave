from pathlib import Path

from ood_common import PAPER_CASE_NAMES, prune_metrics, run_case


prune_metrics(Path(__file__).resolve().with_name("metrics.json"))
for case_name in PAPER_CASE_NAMES:
    run_case(case_name, resolution=70)
