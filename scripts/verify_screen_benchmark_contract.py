#!/usr/bin/env python3
"""Contract checks for the screen benchmark and the ONNX production asset.

These checks exist because the 5.4I.3 benchmark silently reported a
misleading "32/64 all-empty" result: corners fell back to non-board pixels,
metrics were mislabelled, and nothing asserted the pipeline contract. Each
check below fails loudly with a non-zero exit code instead.

Run:  py -3 scripts/verify_screen_benchmark_contract.py
Exit: 0 all checks pass, 1 any check failed, 2 required file missing.

Screen domain only. This does not claim physical-board accuracy.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_JSON = ROOT / "dist" / "milestone_54i5_screen_benchmark.json"
MANIFEST = ROOT / "dist" / "cache" / "digital_crops" / "manifest.json"
ASSET = ROOT / "modules/live-camera/android/src/main/assets/rgb_square_classifier_v1.onnx"
PRODUCTION = ROOT / "models/rgb_square_classifier_v1_balanced_strong_universal150.onnx"
KOTLIN = ROOT / "modules/live-camera/android/src/main/java/expo/modules/livecamera/ChessSquareClassifier.kt"
TRAIN = ROOT / "scripts/train_rgb_square_model.py"
EVALUATOR = ROOT / "scripts/evaluate_screen_capture_benchmark.py"
MANIFEST_BUILDER = ROOT / "scripts/build_screen_capture_manifest.py"
PREFLIGHT = ROOT / "scripts/preflight_vivo_capture.py"
REPORTER = ROOT / "scripts/report_screen_benchmark_i5.py"
ACCURACY_GUARD = ROOT / "scripts/check_screen_accuracy_regression.py"
CAMERA_VIEW = ROOT / "modules/live-camera/android/src/main/java/expo/modules/livecamera/LiveCameraView.kt"

EXPECTED_CLASSES = [
    "empty",
    "white_pawn", "white_knight", "white_bishop", "white_rook", "white_queen", "white_king",
    "black_pawn", "black_knight", "black_bishop", "black_rook", "black_queen", "black_king",
]

failures: list[str] = []
passes: list[str] = []


def check(condition: bool, name: str, detail: str = "") -> None:
    if condition:
        passes.append(name)
    else:
        failures.append(f"{name}{': ' + detail if detail else ''}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check_assets() -> None:
    if not ASSET.exists() or not PRODUCTION.exists():
        failures.append(f"asset missing: {ASSET if not ASSET.exists() else PRODUCTION}")
        return
    asset_hash = sha256(ASSET)
    production_hash = sha256(PRODUCTION)
    check(
        asset_hash == production_hash,
        "production asset is universal150",
        f"{asset_hash[:16]} != {production_hash[:16]}",
    )
    check(
        ASSET.stat().st_size == 235025,
        "production asset size pinned at 235025 bytes",
        str(ASSET.stat().st_size),
    )


def check_kotlin_contract() -> None:
    if not KOTLIN.exists():
        failures.append(f"missing {KOTLIN}")
        return
    text = read_text(KOTLIN)
    check("const val INPUT_SIZE = 64" in text, "Kotlin INPUT_SIZE is 64")
    check("const val CLASS_COUNT = 13" in text, "Kotlin CLASS_COUNT is 13")
    check(
        "const val TRAINING_CROP_RATIO = INPUT_SIZE / 72.0" in text,
        "Kotlin samples the central 64/72 window",
    )
    check(
        "const val SQUARE_INSET = (1.0 - TRAINING_CROP_RATIO) / 2.0" in text,
        "Kotlin inset matches the training crop",
    )
    check("NCHW" in text, "Kotlin documents NCHW layout")
    check("HWC -> CHW" in text or "Transpose HWC" in text, "Kotlin transposes HWC->CHW")

    class_block = re.search(r"val CLASSES = arrayOf\((.*?)\)", text, re.S)
    if not class_block:
        failures.append("Kotlin CLASSES array not found")
        return
    kotlin_classes = re.findall(r'"([a-z_]+)"', class_block.group(1))
    check(
        kotlin_classes == EXPECTED_CLASSES,
        "Kotlin class order matches benchmark class order",
        f"{kotlin_classes[:3]}... vs {EXPECTED_CLASSES[:3]}...",
    )


def check_training_contract() -> None:
    if not TRAIN.exists():
        failures.append(f"missing {TRAIN}")
        return
    text = read_text(TRAIN)
    check("LOGICAL_SIZE = 72" in text, "training logical size is 72")
    check("INPUT_SIZE = 64" in text, "training input size is 64")
    check(
        "tensor - 0.5) / 0.5" in text,
        "training normalization is (x/255-0.5)/0.5",
    )
    check(
        "offset_y = (batch.shape[1] - INPUT_SIZE) // 2" in text,
        "training evaluation centre-crops 64 of 72",
    )
    check("permute(0, 3, 1, 2)" in text, "training uses NCHW tensors")


def check_manifest() -> None:
    if not MANIFEST.exists():
        failures.append(f"missing {MANIFEST}")
        return
    records = json.loads(read_text(MANIFEST))
    check(len(records) == 2600, "digital manifest has 2600 crops", str(len(records)))
    per_class: dict[str, int] = {}
    for record in records:
        per_class[record["class_name"]] = per_class.get(record["class_name"], 0) + 1
    check(
        set(per_class) == set(EXPECTED_CLASSES),
        "digital manifest covers all 13 classes",
        str(sorted(set(EXPECTED_CLASSES) - set(per_class))),
    )
    check(
        all(count == 200 for count in per_class.values()),
        "digital manifest has 200 crops per class",
        str({k: v for k, v in per_class.items() if v != 200}),
    )
    paths = [record["path"] for record in records]
    check(len(paths) == len(set(paths)), "digital manifest has no duplicate paths")
    import cv2

    shapes = {cv2.imread(path).shape for path in paths[:50] if cv2.imread(path) is not None}
    check(shapes == {(72, 72, 3)}, "digital crops are 72x72x3", str(shapes))
    check(
        all(Path(path).exists() for path in paths[:50]),
        "digital manifest paths resolve (sampled 50)",
    )


def check_benchmark_output() -> None:
    if not BENCHMARK_JSON.exists():
        # Not fatal: the benchmark may not have been re-run on this machine.
        passes.append("benchmark JSON absent (skipped result checks)")
        return
    data = json.loads(read_text(BENCHMARK_JSON))
    check(data.get("asset_equals_universal150") is True, "JSON records asset==universal150")
    corners = data.get("corners", {})
    check(
        set(corners) == {"green_start", "green_e4e5", "brown_start"},
        "JSON covers the three screen boards",
        str(sorted(corners)),
    )
    for name, entry in corners.items():
        pts = entry.get("corners") or []
        check(len(pts) == 4, f"{name} has 4 corners", str(len(pts)))
        if len(pts) != 4:
            continue
        check(entry.get("method") not in ("manual_fallback",), f"{name} did not use last-resort fallback")
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        check(max(xs) - min(xs) > 300 and max(ys) - min(ys) > 800, f"{name} quad is board-sized")
        check(
            pts[0][0] < pts[1][0] and pts[3][0] < pts[2][0],
            f"{name} corners are ordered TL,TR,BR,BL by column",
        )
        check(pts[0][1] < pts[3][1] and pts[1][1] < pts[2][1], f"{name} corners are ordered by row")
        # Convexity: every consecutive cross product has the same sign.
        cross = []
        for index in range(4):
            ax, ay = pts[index]
            bx, by = pts[(index + 1) % 4]
            cx, cy = pts[(index + 2) % 4]
            cross.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
        check(all(value > 0 for value in cross) or all(value < 0 for value in cross), f"{name} quad is convex")

    results = data.get("results", {})
    check("universal150_prod" in results, "JSON includes universal150 results")
    for model, entry in results.items():
        for board in ("green_start", "green_e4e5", "brown_start"):
            for mode in ("device", "warp"):
                metric = entry.get(f"{board}_{mode}")
                check(metric is not None, f"{model} {board} {mode} present")
                if not metric:
                    continue
                check(0 <= metric["per_square_exact_n"] <= 64, f"{model} {board} {mode} exact in range")
                check(
                    isinstance(metric.get("board_exact"), bool),
                    f"{model} {board} {mode} labels board_exact as bool",
                )
                check(
                    "per_square_exact_n" in metric and "board_exact" in metric,
                    f"{model} {board} {mode} separates per-square and board-exact metrics",
                )
        digital = entry.get("digital_crops", {})
        check(digital.get("n") == 2600, f"{model} digital eval uses all 2600 crops", str(digital.get("n")))

    # Regression guard: the old bug produced "all empty" on green_e4e5. An
    # all-empty warp is possible only if corners or sampling broke again.
    universal = results.get("universal150_prod", {}).get("green_e4e5_device", {})
    if universal:
        recall = universal.get("per_class_recall", {})
        occupied = {k: v for k, v in recall.items() if k != "empty"}
        check(
            any(not v.startswith("0/") for v in occupied.values()),
            "green_e4e5 is not an all-empty warp artifact",
            str(occupied),
        )


def check_tooling_contract() -> None:
    """Pins the offline capture/eval/report tools against silent drift."""
    tools = {
        "evaluator": EVALUATOR,
        "manifest builder": MANIFEST_BUILDER,
        "preflight": PREFLIGHT,
        "reporter": REPORTER,
        "accuracy guard": ACCURACY_GUARD,
    }
    texts: dict[str, str] = {}
    for name, path in tools.items():
        if not path.exists():
            failures.append(f"missing {name}: {path}")
            continue
        texts[name] = read_text(path)

    evaluator_text = texts.get("evaluator", "")
    for snippet, label in (
        ("UNCERT_CONF = 0.55", "evaluator uncertainty confidence pinned at 0.55"),
        ("UNCERT_MARGIN = 0.08", "evaluator uncertainty margin pinned at 0.08"),
        ("START_MAX_UNCERTAIN = 3", "evaluator start prior ceiling pinned at 3"),
        ("CONTRADICTION_PROB = 0.80", "evaluator contradiction probability pinned at 0.80"),
        ("CONTRADICTION_MARGIN = 0.40", "evaluator contradiction margin pinned at 0.40"),
        ('SOURCE_VALUES = ("native-dump", "screencap")', "evaluator source values pinned"),
        ('"holdout_screen" not in splits', "evaluator holdout guard present"),
        ('def burst_gate(', "evaluator exposes burst-averaged start gate"),
        ('"counts_use_prior"', "evaluator reports prior usage in start gate"),
        ('"--strict-coverage"', "evaluator strict coverage guard present"),
        ('"--list-models"', "evaluator model listing present"),
        ('chosen = source or sources[0]', "evaluator source selection is explicit"),
        ("record must be a JSON object", "evaluator rejects non-object records"),
        ("frame_size mismatch", "evaluator verifies PNG frame size"),
        ("dict.fromkeys", "evaluator deduplicates requested splits"),
        ("duplicate frame entry", "evaluator rejects duplicate frames"),
        ("def parse_chunk_size(", "evaluator validates chunk size"),
        ("invalid orientation", "evaluator validates orientation early"),
        ("positive integers", "evaluator requires integer frame sizes"),
        ("position_id must be a non-empty string", "evaluator checks position ids"),
        ("invalid source", "evaluator checks capture sources"),
        ("session_id must be a non-empty string", "evaluator checks session ids"),
        ("apk_sha256 must be 64 lowercase hex", "evaluator checks APK hash format"),
        ("theme must be one of", "evaluator checks board theme"),
        ("distance must be near/nominal/far", "evaluator checks distance"),
        ("brightness_pct must be 0-100", "evaluator checks brightness"),
        ("angle_deg must be within -180..180", "evaluator checks camera angle"),
        ("must have shape (64, 13)", "evaluator validates burst probability shapes"),
        ("contains non-finite probabilities", "evaluator rejects non-finite burst values"),
        ("non-empty 'models' object", "evaluator rejects empty freeze manifests"),
        ("frozen_at", "evaluator requires a freeze timestamp"),
        ("invalid split" , "evaluator rejects invalid session split values"),
    ):
        check(snippet in evaluator_text, label)

    builder_text = texts.get("manifest builder", "")
    check("MIN_BURST_FRAMES = 10" in builder_text, "manifest builder burst target pinned at 10")
    check(
        'SOURCE_VALUES = {"native-dump", "screencap"}' in builder_text,
        "manifest builder source values pinned",
    )
    check(
        "corners_norm must be a flat list of 8 numbers" in builder_text,
        "manifest builder enforces the flat corner schema",
    )
    check("invalid castling rights" in builder_text, "manifest builder validates castling rights")
    check("captured_at_warning" in builder_text, "manifest builder validates capture timestamps")
    check("exceeds the {MIN_BURST_FRAMES}-frame burst" in builder_text, "manifest builder flags oversized bursts")
    check("inconsistent with White to move" in builder_text, "manifest builder validates en-passant side")
    check("precedes the previous frame" in builder_text, "manifest builder checks capture time order")
    check("different FEN" in builder_text, "manifest builder checks FEN consistency per position")
    check("position_id must be a non-empty string" in builder_text, "manifest builder validates position ids")
    check("ORIENTATIONS" in builder_text, "manifest builder validates camera orientation")
    check("two position ids" in builder_text, "manifest builder flags FEN label reuse")
    check("bare file name" in builder_text, "manifest builder validates frame names")
    check("def session_id_error(" in builder_text, "manifest builder validates session ids")
    check("def brightness_error(" in builder_text, "manifest builder validates brightness")
    check("def angle_error(" in builder_text, "manifest builder validates angle")
    check("def distance_error(" in builder_text, "manifest builder validates distance")
    check("device must be a non-empty string" in builder_text, "manifest builder validates device ids")
    check("is not one of {sorted(THEMES)}" in builder_text, "manifest builder warns on unknown themes")
    check('"frame_size": sidecar.get' in builder_text, "manifest builder carries frame size")
    check('sources = sorted({str(record.get("source"))' in builder_text, "manifest builder tolerates missing sources")

    preflight_text = texts.get("preflight", "")
    for snippet, label in (
        ('os.environ.get("ANDROID_SERIAL")', "preflight reads serial from environment"),
        ('PACKAGE = "com.anonymous.aichessnavigator"', "preflight package pinned"),
        (
            'PRODUCTION_MODEL_SHA256 = "4a78b7ad6145f2849f6d7ef18be6c1c4b124f909f984131f860820f90ddfffab"',
            "preflight production model hash pinned",
        ),
        ('"dump-target"', "preflight checks capture dump target writability"),
        ('"--fail-on-warning"', "preflight strict CI mode present"),
        ("def safe_adb(", "preflight survives mid-run adb failures"),
        ("capture-root-writable", "preflight checks host capture root writability"),
        ("def argument_errors(", "preflight validates CLI arguments"),
        ("def session_id_error(", "preflight validates session ids"),
    ):
        check(snippet in preflight_text, label)

    check(
        CAMERA_VIEW.exists() and "FLAG_DEBUGGABLE" in read_text(CAMERA_VIEW),
        "capture dump is hard-gated to debuggable builds",
    )

    reporter_text = texts.get("reporter", "")
    check('PRODUCTION = "universal150_prod"' in reporter_text, "reporter production model pinned")
    check("def promotion_verdict(" in reporter_text, "reporter promotion rule present")
    check('"--decision-json"' in reporter_text, "reporter machine-readable decision present")
    check("def validate_report(" in reporter_text, "reporter validates evaluator JSON")
    check("except (TypeError, ValueError)" in reporter_text, "reporter tolerates malformed rates")
    check("def required_report_fields(" in reporter_text, "reporter requires provenance fields")
    check("milestone must be 5.4I.5" in reporter_text, "reporter pins the milestone tag")
    check("entry is None" in reporter_text, "reporter tolerates empty model entries")
    check("lack wrong-colour diagnostics" in reporter_text, "reporter blocks promotion without safety data")
    check("holdout_used_once" in reporter_text, "reporter records holdout one-shot status")
    check('"thresholds": report.get' in reporter_text, "reporter records pinned thresholds")
    check('"frame_weighted", "cell_weighted", "burst"' in reporter_text, "reporter validates burst metrics shape")
    check('"splits", "models"' in reporter_text, "reporter validates top-level field types")
    check("unknown split" in reporter_text, "reporter rejects unknown split keys")
    check("one-shot use log" in reporter_text, "reporter requires holdout lock marker")

    guard_text = texts.get("accuracy guard", "")
    check("def parse_fraction(" in guard_text, "accuracy guard parses fraction metrics")
    check("is not numeric" in guard_text, "accuracy guard rejects non-numeric rates")
    check("per_class_recall[" in guard_text, "accuracy guard validates per-class recall")
    check('"brown_start_device"' in guard_text, "accuracy guard pins brown baseline")
    check('"green_start_device"' in guard_text, "accuracy guard pins green baseline")
    check('"--require"' in guard_text, "accuracy guard has a strict CI mode")
    check("fully exact board" in guard_text, "accuracy guard rejects false board-exact claims")
    check("'results' must be an object" in guard_text, "accuracy guard validates result shape")
    check("out of range" in guard_text, "accuracy guard validates candidate metric ranges")
    check("outside [0,1]" in guard_text, "accuracy guard validates rate ranges")
    check("candidate {name} {board} unexpectedly" in guard_text, "accuracy guard rejects candidate board-exact claims")

    for name, path in tools.items():
        if not path.exists():
            continue
        try:
            result = subprocess.run(
                [sys.executable, str(path), "--selftest"],
                capture_output=True,
                timeout=120,
                check=False,
            )
            output = result.stdout.decode("utf-8", "replace")
            check(result.returncode == 0, f"{name} self-test passes", output.strip()[-200:])
            check("SELFTEST OK" in output, f"{name} self-test reports success", output.strip()[-200:])
        except (OSError, subprocess.TimeoutExpired) as error:
            check(False, f"{name} self-test passes", str(error))


def main() -> int:
    missing_required = [
        str(path)
        for path in (ASSET, PRODUCTION, KOTLIN, TRAIN, MANIFEST, EVALUATOR, MANIFEST_BUILDER, PREFLIGHT, REPORTER, ACCURACY_GUARD, CAMERA_VIEW)
        if not path.exists()
    ]
    if missing_required:
        for path in missing_required:
            print(f"MISSING {path}")
        return 2

    check_assets()
    check_kotlin_contract()
    check_training_contract()
    check_manifest()
    check_benchmark_output()
    check_tooling_contract()

    for name in passes:
        print(f"PASS {name}")
    for failure in failures:
        print(f"FAIL {failure}")
    print(f"\n{len(passes)} passed, {len(failures)} failed")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
