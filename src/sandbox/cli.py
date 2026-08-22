"""CLI entry point for end-to-end sandbox validation.

Examples:
    python -m src.sandbox.cli
    python -m src.sandbox.cli --scenario healthy_internal_arb --cycles 5
    python -m src.sandbox.cli --list
    python -m src.sandbox.cli --suite --report-dir data/sandbox_reports
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import List, Optional

from src.sandbox.harness import configure_logging, run_scenario, run_suite
from src.sandbox.scenarios import list_scenarios


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run end-to-end sandbox validation for the arbitrage bot",
    )
    parser.add_argument(
        "--scenario",
        default="healthy_internal_arb",
        help="Scenario name (default: healthy_internal_arb)",
    )
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Run all built-in scenarios",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=3,
        help="Scan/execute cycles per scenario (default: 3)",
    )
    parser.add_argument(
        "--report-dir",
        default="data/sandbox_reports",
        help="Directory for JSON validation reports",
    )
    parser.add_argument(
        "--seed-daily-loss-cents",
        type=int,
        default=0,
        help="Pre-seed portfolio daily PnL (negative losses) for risk tests",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        dest="list_scenarios",
        help="List available scenarios and exit",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_out",
        help="Print full report JSON to stdout",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (default: INFO)",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    configure_logging(args.log_level)

    if args.list_scenarios:
        for item in list_scenarios():
            print(f"{item['name']:28}  {item['description']}")
        return 0

    if args.suite:
        reports = await run_suite(
            cycles=args.cycles,
            report_dir=args.report_dir,
        )
        failed = [r for r in reports if not r.passed]
        if args.json_out:
            print(json.dumps([r.to_dict() for r in reports], indent=2))
        else:
            print("\n=== Suite Summary ===")
            for r in reports:
                mark = "PASS" if r.passed else "FAIL"
                print(f"  [{mark}] {r.scenario}")
            print(
                f"\n{len(reports) - len(failed)}/{len(reports)} scenarios passed"
            )
        return 1 if failed else 0

    report = await run_scenario(
        args.scenario,
        cycles=args.cycles,
        seed_daily_loss_cents=args.seed_daily_loss_cents,
        report_dir=args.report_dir,
    )
    if args.json_out:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print()
        for line in report.summary_lines():
            print(line)
    return 0 if report.passed else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    sys.exit(main())
