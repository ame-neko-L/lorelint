#!/usr/bin/env python3
"""Run the three-way evaluation and write eval/last_results.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lorelint.cli import run_eval  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare LoreLint audit modes.")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--repo", default=str(ROOT / "sample_game_repo"))
    parser.add_argument("--ground-truth", default=str(ROOT / "eval" / "ground_truth.json"))
    parser.add_argument("--out", default=str(ROOT / "eval" / "last_results.json"))
    args = parser.parse_args()
    run_eval(args.mock, Path(args.repo), Path(args.ground_truth), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
