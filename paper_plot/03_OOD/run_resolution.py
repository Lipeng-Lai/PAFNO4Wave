import argparse
from pathlib import Path

from ood_common import CASE_SPECS, PAPER_CASE_NAMES, prune_metrics, run_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 140x140 OOD evaluations")
    parser.add_argument("--case", choices=("all", *CASE_SPECS), default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prune_metrics(Path(__file__).resolve().with_name("resolution_metrics.json"))
    case_names = PAPER_CASE_NAMES if args.case == "all" else (args.case,)
    for case_name in case_names:
        run_case(case_name, resolution=140)


if __name__ == "__main__":
    main()
