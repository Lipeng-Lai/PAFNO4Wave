from __future__ import annotations

import argparse

from autoregressive_common import plot_combined_70, run_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 2x4 autoregressive Rel L2 paper figures"
    )
    parser.add_argument(
        "--suite",
        choices=("combined", "all", "openfwi", "ood"),
        default="combined",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.suite == "combined":
        plot_combined_70()
        return
    suites = ("openfwi", "ood") if args.suite == "all" else (args.suite,)
    for suite in suites:
        run_suite(suite)


if __name__ == "__main__":
    main()
