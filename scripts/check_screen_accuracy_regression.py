#!/usr/bin/env python3
"""Regression guard for the measured laptop-screen accuracy baseline.

The values here are the audited 2026-11-06 production (`universal150`) results
on the three laptop frames. They are pinned so a future benchmark change cannot
silently "fix" a number by changing corners, labels or sampling. Missing JSON
is reported as skipped, never as a pass.

This tool is screen-domain only. It does not claim physical-board accuracy and
does not imply the vivo corpus has been captured.

Usage:
  py -3 scripts/check_screen_accuracy_regression.py
  py -3 scripts/check_screen_accuracy_regression.py --selftest
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

DEFAULT_JSON = Path("dist/milestone_54i5_screen_benchmark.json")
MODEL = "universal150_prod"

# Audited device-path values from docs/MILESTONE_54I5_SCREEN_BENCHMARK_AUDIT.md.
EXPECTED = {
    "brown_start_device": {
        "per_square_exact_n": 51,
        "occ": 64,
        "occupied_exact": "19/32",
        "colour": "32/32",
        "uncertain": 16,
    },
    "green_start_device": {
        "per_square_exact_n": 23,
        "uncertain": 43,
    },
    "green_e4e5_device": {
        "per_square_exact_n": 31,
        "uncertain": 39,
    },
}


def parse_fraction(value: object) -> tuple[int, int] | None:
    """Parses the 'numerator/denominator' strings the benchmark emits."""
    if not isinstance(value, str) or value.count("/") != 1:
        return None
    numerator, denominator = value.split("/")
    if not (numerator.isdigit() and denominator.isdigit()):
        return None
    return int(numerator), int(denominator)


def check_report(data: dict) -> list[str]:
    """Returns a list of failures; empty means the measured baseline is intact."""
    failures: list[str] = []
    results = data.get("results", {})
    if not isinstance(results, dict):
        return ["'results' must be an object"]
    model = results.get(MODEL)
    if not isinstance(model, dict):
        return [f"missing results for {MODEL}"]
    if data.get("asset_equals_universal150") is not True:
        failures.append("asset_equals_universal150 is not true")
    rate_keys = ("per_square_exact_rate", "occupancy_rate", "occupied_exact_rate",
                 "empty_exact_rate", "colour_rate")
    for board, expected in EXPECTED.items():
        metric = model.get(board)
        if not metric:
            failures.append(f"missing {board}")
            continue
        for key in rate_keys:
            value = metric.get(key)
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                failures.append(f"{board}.{key} is not numeric: {value!r}")
                continue
            if not 0.0 <= numeric <= 1.0:
                failures.append(f"{board}.{key} outside [0,1]: {value!r}")
        for key, value in expected.items():
            if metric.get(key) != value:
                failures.append(
                    f"{board}.{key} changed: got {metric.get(key)!r}, expected {value!r}"
                )
        for key in ("occupied_exact", "colour"):
            raw = metric.get(key)
            if raw is None:
                continue
            parsed = parse_fraction(raw)
            if parsed is None:
                failures.append(f"{board}.{key} is not a numerator/denominator string: {raw!r}")
            elif parsed[0] > parsed[1]:
                failures.append(f"{board}.{key} has numerator > denominator: {raw!r}")
        for class_name, raw in (metric.get("per_class_recall") or {}).items():
            parsed = parse_fraction(raw)
            if parsed is None or parsed[0] > parsed[1]:
                failures.append(
                    f"{board}.per_class_recall[{class_name}] is invalid: {raw!r}"
                )
        if not isinstance(metric.get("board_exact"), bool):
            failures.append(f"{board}.board_exact must be a bool")
        if metric.get("board_exact") is True:
            failures.append(f"{board} unexpectedly claims a fully exact board")

    brown = model.get("brown_start_device", {}).get("per_square_exact_n")
    for board in EXPECTED:
        if model.get(board, {}).get("board_exact") is True:
            failures.append(f"{board} unexpectedly claims a fully exact board")
    if isinstance(brown, int):
        for name, entry in results.items():
            if name == MODEL or not isinstance(entry, dict):
                continue
            for board in EXPECTED:
                if entry.get(board, {}).get("board_exact") is True:
                    failures.append(
                        f"candidate {name} {board} unexpectedly claims a fully exact board"
                    )
            for board, values in EXPECTED.items():
                candidate_exact = entry.get(board, {}).get("per_square_exact_n")
                if isinstance(candidate_exact, int) and not 0 <= candidate_exact <= 64:
                    failures.append(
                        f"candidate {name} {board} per-square exact out of range: {candidate_exact}"
                    )
            candidate = entry.get("brown_start_device", {}).get("per_square_exact_n")
            if isinstance(candidate, int) and candidate > brown:
                failures.append(
                    f"candidate {name} now beats production on brown_start_device "
                    f"({candidate} > {brown}); re-audit before quoting 'no swap justified'"
                )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--json", default=str(DEFAULT_JSON))
    parser.add_argument(
        "--require",
        action="store_true",
        help="fail when the benchmark JSON is absent (default: report SKIP and exit 0)",
    )
    args = parser.parse_args()

    if args.selftest:
        path = Path(tempfile.mkdtemp(prefix="i5accuracy_")) / "benchmark.json"
        good = {
            "asset_equals_universal150": True,
            "results": {MODEL: {board: dict(values) for board, values in EXPECTED.items()}},
        }
        for board in EXPECTED:
            good["results"][MODEL][board]["board_exact"] = False
        path.write_text(json.dumps(good), encoding="utf-8")
        if check_report(good):
            print("SELFTEST FAIL valid baseline rejected")
            return 1
        tampered = json.loads(json.dumps(good))
        tampered["results"][MODEL]["brown_start_device"]["per_square_exact_n"] = 64
        failures = check_report(tampered)
        if not any("per_square_exact_n changed" in failure for failure in failures):
            print("SELFTEST FAIL tampered baseline accepted")
            return 1
        path.unlink()
        path.parent.rmdir()
        print("SELFTEST OK accuracy baseline guard detects tampered metrics")
        return 0

    json_path = Path(args.json)
    if not json_path.is_file():
        if args.require:
            print(f"FAIL {json_path} is required but not present")
            return 1
        print(f"SKIP {json_path} not present; no laptop-screen result to check")
        return 0
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        print(f"FATAL {json_path} is not valid JSON: {error}")
        return 2
    failures = check_report(data)
    for failure in failures:
        print(f"FAIL {failure}")
    print(
        f"accuracy baseline {'INTACT' if not failures else 'CHANGED'} "
        f"({len(EXPECTED)} boards, {len(failures)} failures)"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
