#!/usr/bin/env python3
"""Unit tests for the Milestone 5.4I.5 screen tooling.

These are synthetic software tests. They validate manifest, evaluator and
preflight logic only; they are not vivo capture evidence and never produce
accuracy claims for the physical board.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_screen_i5 as benchmark  # noqa: E402

import build_screen_capture_manifest as manifest  # noqa: E402
import evaluate_screen_capture_benchmark as evaluator  # noqa: E402
import preflight_vivo_capture as preflight  # noqa: E402
import report_screen_benchmark_i5 as reporter  # noqa: E402
import check_screen_accuracy_regression as accuracy_guard  # noqa: E402
import verify_screen_benchmark_contract as contract  # noqa: E402

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class BenchmarkHelperTests(unittest.TestCase):
    def test_order_points_normalises_rotated_quad(self):
        points = np.array([[3, 3], [0, 3], [0, 0], [3, 0]], dtype=np.float32)
        ordered = benchmark.order_points(points)
        self.assertEqual(ordered.tolist(), [[0, 0], [3, 0], [3, 3], [0, 3]])

    def test_stable_softmax_sums_to_one(self):
        logits = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        probs = benchmark.stable_softmax(logits)
        self.assertTrue(np.allclose(probs.sum(axis=1), [1.0, 1.0]))
        self.assertGreater(probs[0][0], probs[0][1])
        self.assertTrue(np.allclose(probs[1], [1 / 3, 1 / 3, 1 / 3]))

    def test_stable_softmax_handles_large_logits(self):
        logits = np.array([[1000.0, 999.0, -1000.0]], dtype=np.float32)
        probs = benchmark.stable_softmax(logits)
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertAlmostEqual(float(probs.sum()), 1.0)
        self.assertEqual(int(np.argmax(probs)), 0)

    def test_constants_match_training_and_kotlin_contract(self):
        self.assertEqual(benchmark.TRAINING_CROP_RATIO, 64.0 / 72.0)
        self.assertAlmostEqual(benchmark.SQUARE_INSET, (1 - 64 / 72) / 2)
        self.assertEqual(benchmark.UNCERT_CONF, 0.55)
        self.assertEqual(benchmark.UNCERT_MARGIN, 0.08)


class ManifestBuilderTests(unittest.TestCase):
    def test_load_sessions_rejects_invalid_json_and_split_values(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_sessions_load_"))
        try:
            (temp / "sessions.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(manifest.FatalError):
                manifest.load_sessions(temp)
            (temp / "sessions.json").write_text(
                json.dumps({"s01": "bogus"}), encoding="utf-8"
            )
            with self.assertRaises(manifest.FatalError):
                manifest.load_sessions(temp)
            (temp / "sessions.json").write_text("[]", encoding="utf-8")
            with self.assertRaises(manifest.FatalError):
                manifest.load_sessions(temp)
            (temp / "sessions.json").write_text(
                json.dumps({"bad/session": "train_screen"}), encoding="utf-8"
            )
            with self.assertRaises(manifest.FatalError) as token_error:
                manifest.load_sessions(temp)
            self.assertIn("session_id", str(token_error.exception))
            with self.assertRaises(manifest.FatalError) as missing_error:
                manifest.load_sessions(temp / "absent")
            self.assertIn("missing", str(missing_error.exception))
            (temp / "sessions.json").write_text("{}", encoding="utf-8")
            self.assertEqual(manifest.load_sessions(temp), {})
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_sha256_file_matches_known_empty_digest(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_sha256_"))
        try:
            empty = temp / "empty.bin"
            empty.write_bytes(b"")
            self.assertEqual(
                manifest.sha256_file(empty),
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_png_size_reads_header_only(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_pngsize_"))
        try:
            path = temp / "f.png"
            manifest.write_png(path, 12, 9)
            self.assertEqual(manifest.png_size(path), (12, 9))
            broken = temp / "broken.png"
            broken.write_bytes(b"not a png")
            self.assertIsNone(manifest.png_size(broken))
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_fen_validation_checks_fields_and_illegal_layout(self):
        self.assertEqual(manifest.validate_fen(START_FEN), [])
        self.assertTrue(any("6 fields" in error for error in manifest.validate_fen(" ".join(START_FEN.split()[:5]))))
        no_kings = "8/8/8/8/8/8/8/8 w - - 0 1"
        self.assertTrue(any("king" in error for error in manifest.validate_fen(no_kings)))
        pawns_back = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".replace(
            "RNBQKBNR", "PNBRQKNP"
        )
        self.assertTrue(any("back rank" in error for error in manifest.validate_fen(pawns_back)))
        bad_castling = START_FEN.replace("KQkq", "KKQQ")
        self.assertTrue(any("castling" in error for error in manifest.validate_fen(bad_castling)))
        too_many = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR/P7 w KQkq - 0 1"
        self.assertTrue(any("8 ranks" in error for error in manifest.validate_fen(too_many)))
        seventeen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".replace(
            "8/8/8/8", "8/8/8/P7"
        )
        self.assertTrue(any("too many pieces" in error for error in manifest.validate_fen(seventeen)))
        bad_ep = START_FEN.replace("KQkq -", "KQkq i3")
        self.assertTrue(any("en-passant" in error for error in manifest.validate_fen(bad_ep)))
        empty_rights = START_FEN.replace("KQkq", "")
        self.assertTrue(any("6 fields" in error for error in manifest.validate_fen(empty_rights)))
        impossible_right = START_FEN.replace("/RNBQKBNR", "/1NBQKBNR")
        self.assertTrue(
            any("home square" in error for error in manifest.validate_fen(impossible_right))
        )
        # Compressed ranks must not crash the rights check (they are rejected
        # for other reasons, e.g. missing kings).
        manifest.validate_fen("8/8/8/8/8/8/8/8 w KQkq - 0 1")
        self.assertTrue(
            any("inconsistent" in error for error in manifest.validate_fen(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e3 0 1"
            ))
        )
        self.assertTrue(
            any("inconsistent" in error for error in manifest.validate_fen(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq e6 0 1"
            ))
        )

    def test_manifest_rejects_inconsistent_fen_for_one_position(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_fenconsistency_"))
        try:
            (temp / "sessions.json").write_text(
                json.dumps({"s01": "train_screen"}), encoding="utf-8"
            )
            session = temp / "s01"
            session.mkdir()
            e4_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
            for index, fen in enumerate([START_FEN, e4_fen]):
                frame = session / f"f{index:03d}.png"
                manifest.write_png(frame, 8, 8, shade=16 + index)
                sidecar = {
                    "frame": frame.name, "frame_size": [8, 8],
                    "session_id": "s01", "split": "train_screen",
                    "position_id": "start", "fen": fen,
                    "corners_norm": [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9],
                    "orientation": "white_bottom", "theme": "brown",
                    "brightness_pct": 70, "distance": "nominal", "angle_deg": 0,
                    "source": "native-dump", "device": "synthetic",
                    "apk_sha256": "0" * 64,
                    "captured_at": f"2026-11-30T10:0{index}:00+05:30",
                }
                frame.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            _issue_count, summary = manifest.build(temp, temp / "out")
            self.assertTrue(
                any("different FEN" in error
                    for issue in summary["errors"] for error in issue["errors"])
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_manifest_flags_decreasing_capture_times(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_timeorder_"))
        try:
            (temp / "sessions.json").write_text(
                json.dumps({"s01": "train_screen"}), encoding="utf-8"
            )
            session = temp / "s01"
            session.mkdir()
            stamps = ["2026-11-30T10:01:00+05:30", "2026-11-30T10:00:00+05:30"]
            for index, stamp in enumerate(stamps):
                frame = session / f"f{index:03d}.png"
                manifest.write_png(frame, 8, 8, shade=16 + index)
                sidecar = {
                    "frame": frame.name, "frame_size": [8, 8],
                    "session_id": "s01", "split": "train_screen",
                    "position_id": "start", "fen": START_FEN,
                    "corners_norm": [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9],
                    "orientation": "white_bottom", "theme": "brown",
                    "brightness_pct": 70, "distance": "nominal", "angle_deg": 0,
                    "source": "native-dump", "device": "synthetic",
                    "apk_sha256": "0" * 64, "captured_at": stamp,
                }
                frame.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            _issues, summary = manifest.build(temp, temp / "out")
            self.assertTrue(
                any("precedes the previous frame" in warning for warning in summary["warnings"])
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_manifest_handles_naive_timestamp_without_crashing(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_naive_"))
        try:
            (temp / "sessions.json").write_text(
                json.dumps({"s01": "train_screen"}), encoding="utf-8"
            )
            session = temp / "s01"
            session.mkdir()
            stamps = ["2026-12-08T10:01:00+05:30", "2026-12-08T09:00:00"]
            for index, stamp in enumerate(stamps):
                frame = session / f"f{index:03d}.png"
                manifest.write_png(frame, 8, 8, shade=16 + index)
                sidecar = {
                    "frame": frame.name, "frame_size": [8, 8],
                    "session_id": "s01", "split": "train_screen",
                    "position_id": "start", "fen": START_FEN,
                    "corners_norm": [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9],
                    "orientation": "white_bottom", "theme": "brown",
                    "brightness_pct": 70, "distance": "nominal", "angle_deg": 0,
                    "source": "native-dump", "device": "synthetic",
                    "apk_sha256": "0" * 64, "captured_at": stamp,
                }
                frame.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            _issue_count, summary = manifest.build(temp, temp / "out")
            self.assertTrue(
                any("no timezone" in warning for warning in summary["warnings"])
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_manifest_warns_when_one_fen_has_two_position_ids(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_fenreuse_"))
        try:
            (temp / "sessions.json").write_text(
                json.dumps({"s01": "train_screen"}), encoding="utf-8"
            )
            session = temp / "s01"
            session.mkdir()
            for index, position in enumerate(["start", "start_again"]):
                frame = session / f"f{index:03d}.png"
                manifest.write_png(frame, 8, 8, shade=16 + index)
                sidecar = {
                    "frame": frame.name, "frame_size": [8, 8],
                    "session_id": "s01", "split": "train_screen",
                    "position_id": position, "fen": START_FEN,
                    "corners_norm": [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9],
                    "orientation": "white_bottom", "theme": "brown",
                    "brightness_pct": 70, "distance": "nominal", "angle_deg": 0,
                    "source": "native-dump", "device": "synthetic",
                    "apk_sha256": "0" * 64,
                    "captured_at": f"2026-12-07T10:0{index}:00+05:30",
                }
                frame.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            _issue_count, summary = manifest.build(temp, temp / "out")
            self.assertTrue(
                any("two position ids" in warning for warning in summary["warnings"])
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_manifest_flags_oversized_bursts(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_burst_"))
        try:
            (temp / "sessions.json").write_text(
                json.dumps({"s01": "train_screen"}), encoding="utf-8"
            )
            session = temp / "s01"
            session.mkdir()
            for index in range(11):
                frame = session / f"f{index:03d}.png"
                manifest.write_png(frame, 8, 8, shade=16 + index)
                sidecar = {
                    "frame": frame.name, "frame_size": [8, 8],
                    "session_id": "s01", "split": "train_screen",
                    "position_id": "start", "fen": START_FEN,
                    "corners_norm": [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9],
                    "orientation": "white_bottom", "theme": "brown",
                    "brightness_pct": 70, "distance": "nominal", "angle_deg": 0,
                    "source": "native-dump", "device": "synthetic",
                    "apk_sha256": "0" * 64,
                    "captured_at": "2026-11-30T10:00:00+05:30",
                }
                frame.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            _issues, summary = manifest.build(temp, temp / "out")
            self.assertTrue(
                any("exceeds the 10-frame burst" in warning for warning in summary["warnings"])
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_manifest_flags_unknown_theme(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_theme_"))
        try:
            (temp / "sessions.json").write_text(
                json.dumps({"s01": "train_screen"}), encoding="utf-8"
            )
            session = temp / "s01"
            session.mkdir()
            frame = session / "f000.png"
            manifest.write_png(frame, 8, 8, shade=16)
            sidecar = {
                "frame": frame.name, "frame_size": [8, 8],
                "session_id": "s01", "split": "train_screen",
                "position_id": "start", "fen": START_FEN,
                "corners_norm": [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9],
                "orientation": "white_bottom", "theme": "purple",
                "brightness_pct": 70, "distance": "nominal", "angle_deg": 0,
                "source": "native-dump", "device": "synthetic",
                "apk_sha256": "0" * 64,
                "captured_at": "2026-12-02T10:00:00+05:30",
            }
            frame.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            _issue_count, summary = manifest.build(temp, temp / "out")
            self.assertTrue(any("theme 'purple'" in warning for warning in summary["warnings"]))
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_frame_name_error_rejects_paths(self):
        self.assertIsNone(manifest.frame_name_error(None))
        self.assertIsNone(manifest.frame_name_error("f000.png"))
        self.assertIn("bare file name", manifest.frame_name_error("s01/f000.png"))
        self.assertIn("bare file name", manifest.frame_name_error("s01\\f000.png"))
        self.assertIn("non-empty", manifest.frame_name_error(""))

    def test_distance_error_requires_declared_value(self):
        self.assertIsNone(manifest.distance_error("near"))
        self.assertIsNone(manifest.distance_error("nominal"))
        self.assertIsNone(manifest.distance_error("far"))
        self.assertIn("required", manifest.distance_error(None))
        self.assertIn("near/nominal/far", manifest.distance_error("close"))

    def test_condition_domains_match_across_tools(self):
        self.assertEqual(
            manifest.SOURCE_VALUES | {"near", "nominal", "far"},
            {"native-dump", "screencap", "near", "nominal", "far"},
        )
        self.assertIsNone(manifest.distance_error("far"))
        self.assertEqual(
            manifest.SPLITS, {"train_screen", "val_screen", "holdout_screen"}
        )

    def test_angle_error_validates_range_and_type(self):
        self.assertIsNone(manifest.angle_error(-20))
        self.assertIsNone(manifest.angle_error(15))
        self.assertIn("required", manifest.angle_error(None))
        self.assertIn("numeric", manifest.angle_error(True))
        self.assertIn("-180..180", manifest.angle_error(181))

    def test_brightness_error_validates_range_and_type(self):
        self.assertIsNone(manifest.brightness_error(70))
        self.assertIsNone(manifest.brightness_error(0))
        self.assertIsNone(manifest.brightness_error(100))
        self.assertIn("required", manifest.brightness_error(None))
        self.assertIn("numeric", manifest.brightness_error(True))
        self.assertIn("0-100", manifest.brightness_error(101))
        self.assertIn("0-100", manifest.brightness_error(-1))

    def test_device_error_requires_a_real_string(self):
        self.assertIsNone(manifest.device_error("10BE2A1B5Q00054"))
        self.assertIn("non-empty", manifest.device_error(""))
        self.assertIn("non-empty", manifest.device_error(123))
        self.assertIn("non-empty", manifest.device_error(None))

    def test_position_id_error_requires_a_plain_token(self):
        self.assertIsNone(manifest.position_id_error("start"))
        self.assertIsNone(manifest.position_id_error("after_e4"))
        self.assertIn("non-empty", manifest.position_id_error(""))
        self.assertIn("non-empty", manifest.position_id_error(None))
        self.assertIn("path separators", manifest.position_id_error("a/b"))
        self.assertIn("whitespace", manifest.position_id_error(" start"))

    def test_session_id_error_reuses_token_rules(self):
        self.assertIsNone(manifest.session_id_error("s01"))
        self.assertIn("session_id", manifest.session_id_error(""))
        self.assertIn("session_id", manifest.session_id_error("s/01"))

    def test_orientation_error_rejects_unknown_values(self):
        self.assertIsNone(manifest.orientation_error(None))
        self.assertIsNone(manifest.orientation_error("white_bottom"))
        self.assertIsNone(manifest.orientation_error("black_bottom"))
        self.assertIn("orientation", manifest.orientation_error("sideways"))

    def test_captured_at_warning_checks_iso_timestamp(self):
        self.assertIsNone(
            manifest.captured_at_warning("2026-11-29T18:12:00+05:30")
        )
        self.assertIn("missing", manifest.captured_at_warning(None))
        self.assertIn("ISO-8601", manifest.captured_at_warning("yesterday"))

    def test_source_warnings_flag_unknown_and_mixed_sources(self):
        self.assertEqual(
            manifest.source_warnings([{"source": "native-dump"}, {"source": "native-dump"}]), []
        )
        warnings = manifest.source_warnings([{"source": "native-dump"}, {"source": "screencap"}])
        self.assertTrue(any("mixes sources" in warning for warning in warnings))
        warnings = manifest.source_warnings([{"source": "screenshot"}])
        self.assertTrue(any("unknown capture source" in warning for warning in warnings))
        warnings = manifest.source_warnings([{"source": None}, {"source": "native-dump"}])
        self.assertTrue(any("unknown capture source" in warning for warning in warnings))

    def test_corner_validation_rejects_tiny_quads(self):
        tiny = [0.4, 0.4, 0.5, 0.4, 0.5, 0.5, 0.4, 0.5]
        _corners, errors = manifest.validate_corners(tiny)
        self.assertTrue(any("too small" in error for error in errors))

    def test_corner_validation_rejects_non_numeric_values(self):
        bad = [0.1, 0.1, 0.9, 0.1, 0.9, "x", 0.1, 0.9]
        _corners, errors = manifest.validate_corners(bad)
        self.assertTrue(any("must be a number" in error for error in errors))
        _corners, errors = manifest.validate_corners([0.1, 0.1, 0.9, 0.1, True, 0.9, 0.1, 0.9])
        self.assertTrue(any("must be a number" in error for error in errors))

    def test_corner_validation_rejects_out_of_frame_values(self):
        outside = [0.1, 0.1, 1.4, 0.1, 0.9, 0.9, 0.1, 0.9]
        _corners, errors = manifest.validate_corners(outside)
        self.assertTrue(any("outside the normalized frame" in error for error in errors))

    def test_order_corners_normalises_shuffled_input(self):
        points = [[0.9, 0.9], [0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]
        ordered = manifest.order_corners(points)
        self.assertEqual(ordered, [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])

    def test_convexity_rejects_concave_quads(self):
        square = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
        self.assertTrue(manifest.is_convex(square))
        concave = [[0.1, 0.1], [0.9, 0.1], [0.5, 0.5], [0.1, 0.9]]
        self.assertFalse(manifest.is_convex(concave))

    def test_corner_validation_requires_flat_ordered_quad(self):
        flat = [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]
        corners, errors = manifest.validate_corners(flat)
        self.assertEqual(errors, [])
        self.assertEqual(corners, flat)
        _, errors = manifest.validate_corners([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
        self.assertTrue(any("flat list" in error for error in errors))
        _, errors = manifest.validate_corners([0.9, 0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.9])
        self.assertTrue(any("ordered" in error for error in errors))

    def test_build_keeps_sessions_in_their_declared_split(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_manifest_"))
        try:
            sessions = {"s01": "train_screen", "s05": "val_screen"}
            (temp / "sessions.json").write_text(json.dumps(sessions), encoding="utf-8")
            for session, split in sessions.items():
                folder = temp / session
                folder.mkdir()
                frame = folder / "f000.png"
                manifest.write_png(frame, 8, 8, shade=32 if session == "s01" else 64)
                sidecar = {
                    "frame": frame.name,
                    "frame_size": [8, 8],
                    "session_id": session,
                    "split": split,
                    "position_id": "start",
                    "fen": START_FEN,
                    "corners_norm": [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9],
                    "orientation": "white_bottom",
                    "theme": "brown",
                    "brightness_pct": 70,
                    "distance": "nominal",
                    "angle_deg": 0,
                    "source": "native-dump",
                    "device": "synthetic",
                    "apk_sha256": "0" * 64,
                    "captured_at": "2026-11-08T10:00:00+05:30",
                }
                frame.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            issues, summary = manifest.build(temp, temp / "out")
            self.assertEqual(issues, 0)
            self.assertEqual(summary["frames"], 2)
            lines = [json.loads(line) for line in (temp / "out" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({record["session_id"]: record["split"] for record in lines}, sessions)
            self.assertTrue(all(record["relpath"].startswith(record["session_id"]) for record in lines))
            self.assertTrue(all(record["frame_size"] == [8, 8] for record in lines))
            self.assertEqual(summary["per_split"]["train_screen"], 1)
            self.assertEqual(summary["per_split"]["val_screen"], 1)
        finally:
            shutil.rmtree(temp, ignore_errors=True)


class EvaluatorTests(unittest.TestCase):
    def test_algebraic_square_covers_both_orientations(self):
        for row in range(8):
            for col in range(8):
                white = evaluator.algebraic_square(row, col, "white_bottom")
                black = evaluator.algebraic_square(row, col, "black_bottom")
                self.assertEqual(white[0], chr(97 + col))
                self.assertEqual(int(white[1]), 8 - row)
                self.assertEqual(black[0], chr(97 + (7 - col)))
                self.assertEqual(int(black[1]), row + 1)
                self.assertEqual(evaluator.square_grid_index(row, col, "white_bottom"), row * 8 + col)

    def test_truth_parser_maps_black_bottom_rotation(self):
        white = evaluator.parse_fen_to_classes(START_FEN)
        black = evaluator.orient_truth(white, "black_bottom")
        # black_bottom row 0 is rank 1 seen from file h to a.
        self.assertEqual(black[0], "white_rook")
        self.assertEqual(black[7], "white_rook")
        self.assertEqual(black[3], "white_king")
        self.assertEqual(black[63], "black_rook")
        with self.assertRaises(evaluator.FatalError):
            evaluator.orient_truth(white, "sideways")

    def test_finalize_counts_boards_and_per_class_recall(self):
        acc = evaluator.new_accumulator()
        probs = evaluator.perfect_start_probs()
        truth = evaluator.parse_fen_to_classes(START_FEN)
        evaluator.add_frame(acc, evaluator.square_metrics(probs, truth),
                            evaluator.start_gate(probs, "white_bottom"))
        finished = evaluator.finalize(acc)
        self.assertEqual(finished["board_exact"], "1/1")
        self.assertEqual(finished["per_square_exact_n"], "64/64")
        self.assertEqual(finished["per_class_recall"]["white_pawn"], "8/8")
        self.assertEqual(finished["start_gate"]["pass"], "1/1")
        empty = evaluator.finalize(evaluator.new_accumulator())
        self.assertEqual(empty["board_exact"], "0/0")
        self.assertIsNone(empty["per_square_exact_rate"])

    def test_square_metrics_counts_low_margin_uncertainty(self):
        truth = evaluator.parse_fen_to_classes(START_FEN)
        probs = evaluator.perfect_start_probs()
        narrow = probs.copy()
        narrow[0] = 0.01 / 12.0
        narrow[0][evaluator.CLASS_TO_INDEX["black_rook"]] = 0.56
        narrow[0][evaluator.CLASS_TO_INDEX["black_knight"]] = 0.50
        metrics = evaluator.square_metrics(narrow, truth)
        self.assertGreaterEqual(metrics["uncertain"], 1)

    def test_square_metrics_reports_per_class_recall(self):
        truth = evaluator.parse_fen_to_classes(START_FEN)
        probs = evaluator.perfect_start_probs()
        probs[60] = 0.01 / 12.0
        probs[60][evaluator.CLASS_TO_INDEX["white_pawn"]] = 0.99
        metrics = evaluator.square_metrics(probs, truth)
        self.assertEqual(metrics["per_class_true"][evaluator.CLASS_TO_INDEX["white_king"]], 1)
        self.assertEqual(metrics["per_class_correct"].get(evaluator.CLASS_TO_INDEX["white_king"], 0), 0)
        self.assertEqual(metrics["per_class_correct"][evaluator.CLASS_TO_INDEX["white_pawn"]], 8)
        self.assertEqual(metrics["per_class_correct"][evaluator.CLASS_TO_INDEX["empty"]], 32)

    def test_square_metrics_handles_empty_board(self):
        empty_truth = ["empty"] * 64
        probs = evaluator.perfect_start_probs()
        probs[:, :] = 0.01 / 12.0
        probs[:, evaluator.CLASS_TO_INDEX["empty"]] = 0.99
        metrics = evaluator.square_metrics(probs, empty_truth)
        self.assertEqual(metrics["correct"], 64)
        self.assertEqual(metrics["empty_n"], 64)
        self.assertEqual(metrics["occupied_n"], 0)
        self.assertEqual(metrics["colour_n"], 0)
        self.assertEqual(metrics["colour_correct"], 0)

    def test_square_metrics_separates_occupancy_from_identity(self):
        truth = evaluator.parse_fen_to_classes(START_FEN)
        probs = evaluator.perfect_start_probs()
        # Turn e2 into a black pawn: occupancy stays correct, colour flips.
        probs[54] = 0.01 / 12.0
        probs[54][evaluator.CLASS_TO_INDEX["black_pawn"]] = 0.99
        metrics = evaluator.square_metrics(probs, truth)
        self.assertEqual(metrics["correct"], 63)
        self.assertEqual(metrics["occupancy_correct"], 64)
        self.assertEqual(metrics["colour_correct"], 31)
        self.assertEqual(metrics["occupied_n"], 32)

    def test_perfect_start_probs_are_normalised_start_layout(self):
        probs = evaluator.perfect_start_probs()
        truth = evaluator.parse_fen_to_classes(START_FEN)
        self.assertEqual(probs.shape, (64, 13))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))
        self.assertEqual(
            [benchmark.CLASSES.index(truth[index]) for index in range(64)],
            [int(index) for index in np.argmax(probs, axis=1)],
        )

    def test_truth_orientation_and_metrics(self):
        white_grid = evaluator.parse_fen_to_classes(START_FEN)
        self.assertEqual(white_grid[0], "black_rook")
        self.assertEqual(evaluator.algebraic_square(7, 4, "white_bottom"), "e1")
        self.assertEqual(evaluator.algebraic_square(7, 7, "black_bottom"), "a8")
        black_grid = evaluator.orient_truth(white_grid, "black_bottom")
        self.assertEqual(black_grid[0], "white_rook")
        probs = evaluator.perfect_start_probs()
        metrics = evaluator.square_metrics(probs, white_grid)
        self.assertEqual(metrics["correct"], 64)
        self.assertTrue(metrics["board_exact"])
        self.assertEqual(len(metrics["calibration"]), 64)
        self.assertTrue(all(confidence > 0.98 and correct for confidence, correct
                            in metrics["calibration"]))
        self.assertEqual(metrics["colour_correct"], 32)
        one_wrong = probs.copy()
        one_wrong[60] = 0.01 / 12.0
        one_wrong[60][evaluator.CLASS_TO_INDEX["white_pawn"]] = 0.99
        metrics = evaluator.square_metrics(one_wrong, white_grid)
        self.assertEqual(metrics["correct"], 63)
        self.assertFalse(metrics["board_exact"])

    def test_start_gate_rejects_inverted_colours_and_missing_pieces(self):
        probs = evaluator.perfect_start_probs()
        inverted = probs.copy()
        for row in range(8, 0, -1):
            for column in range(8):
                source = (row - 1) * 8 + column
                target = (7 - (row - 1)) * 8 + (7 - column)
                inverted[source], inverted[target] = probs[target].copy(), probs[source].copy()
        gate = evaluator.start_gate(inverted, "white_bottom")
        self.assertFalse(gate["ok"])
        self.assertGreater(gate["wrong_colour_home"], 0)
        sparse = probs.copy()
        for index in range(8):
            sparse[index] = 0.01 / 12.0
            sparse[index][evaluator.CLASS_TO_INDEX["empty"]] = 0.99
        gate = evaluator.start_gate(sparse, "white_bottom")
        self.assertFalse(gate["ok"])
        self.assertLess(gate["total_occupied"], 32)

    def test_square_uncertainty_thresholds(self):
        probs = evaluator.perfect_start_probs()
        centre = probs.copy()
        centre[28] = 0.01 / 12.0
        centre[28][evaluator.CLASS_TO_INDEX["empty"]] = 0.40
        self.assertTrue(evaluator.square_uncertainty(centre[28], "e4"))
        centre[28][evaluator.CLASS_TO_INDEX["empty"]] = 0.90
        self.assertFalse(evaluator.square_uncertainty(centre[28], "e4"))

        home = probs.copy()
        home[56] = 0.01 / 12.0
        home[56][evaluator.CLASS_TO_INDEX["white_rook"]] = 0.65
        home[56][evaluator.CLASS_TO_INDEX["empty"]] = 0.35
        self.assertTrue(evaluator.square_uncertainty(home[56], "a1"))
        home[56][evaluator.CLASS_TO_INDEX["white_rook"]] = 0.85
        home[56][evaluator.CLASS_TO_INDEX["empty"]] = 0.15
        self.assertFalse(evaluator.square_uncertainty(home[56], "a1"))

    def test_top_two_handles_tied_probabilities(self):
        top, probability, margin = evaluator.top_two(np.array([0.5, 0.5, 0.0], dtype=np.float32))
        self.assertIn(top, (0, 1))
        self.assertAlmostEqual(probability, 0.5, places=5)
        self.assertAlmostEqual(margin, 0.0, places=5)

    def test_top_two_returns_probability_and_margin(self):
        probs = np.array([0.6, 0.3, 0.1], dtype=np.float32)
        top, probability, margin = evaluator.top_two(probs)
        self.assertEqual(top, 0)
        self.assertAlmostEqual(probability, 0.6, places=5)
        self.assertAlmostEqual(margin, 0.3, places=5)

    def test_start_gate_reports_whether_counts_used_the_prior(self):
        probs = evaluator.perfect_start_probs()
        one = probs.copy()
        one[56] = 0.01 / 12.0
        one[56][evaluator.CLASS_TO_INDEX["black_pawn"]] = 0.60
        one[56][evaluator.CLASS_TO_INDEX["empty"]] = 0.40
        gate = evaluator.start_gate(one, "white_bottom")
        self.assertTrue(gate["counts_use_prior"])
        self.assertEqual(gate["white_home"], 16)

        four = probs.copy()
        for index in (56, 57, 58, 59):
            four[index] = 0.01 / 12.0
            four[index][evaluator.CLASS_TO_INDEX["black_pawn"]] = 0.60
            four[index][evaluator.CLASS_TO_INDEX["empty"]] = 0.40
        gate = evaluator.start_gate(four, "white_bottom")
        self.assertFalse(gate["counts_use_prior"])
        self.assertEqual(gate["white_home"], 12)

    def test_start_gate_allows_exactly_three_prior_resolved_squares(self):
        probs = evaluator.perfect_start_probs()
        for index in (56, 57, 58):
            probs[index] = 0.01 / 12.0
            probs[index][evaluator.CLASS_TO_INDEX["black_pawn"]] = 0.60
            probs[index][evaluator.CLASS_TO_INDEX["empty"]] = 0.40
        gate = evaluator.start_gate(probs, "white_bottom")
        self.assertEqual(gate["uncertain"], 3)
        self.assertEqual(len(gate["prior_resolved"]), 3)
        self.assertTrue(gate["ok"])

    def test_start_gate_confident_contradiction_needs_full_margin(self):
        probs = evaluator.perfect_start_probs()
        near = probs.copy()
        # Black pawn on a1 with a large top probability but a narrow margin:
        # it is uncertain, yet must not be treated as a confident contradiction.
        near[56] = 0.01 / 12.0
        near[56][evaluator.CLASS_TO_INDEX["black_pawn"]] = 0.52
        near[56][evaluator.CLASS_TO_INDEX["white_rook"]] = 0.48
        gate = evaluator.start_gate(near, "white_bottom")
        self.assertEqual(gate["confident_contradictions"], [])
        self.assertTrue(gate["ok"])

    def test_start_gate_counts_wrong_colour_home_squares(self):
        probs = evaluator.perfect_start_probs()
        inverted = probs.copy()
        for index in (56, 57, 58, 59):
            inverted[index] = 0.01 / 12.0
            inverted[index][evaluator.CLASS_TO_INDEX["black_rook"]] = 0.95
        gate = evaluator.start_gate(inverted, "white_bottom")
        self.assertFalse(gate["ok"])
        self.assertEqual(gate["wrong_colour_home"], 4)
        self.assertEqual(gate["white_home"], 12)
        self.assertEqual(gate["black_home"], 16)

    def test_start_gate_prior_and_confident_contradiction(self):
        probs = evaluator.perfect_start_probs()
        gate = evaluator.start_gate(probs, "white_bottom")
        self.assertTrue(gate["ok"])
        self.assertEqual((gate["white_home"], gate["black_home"], gate["total_occupied"]), (16, 16, 32))
        weak = probs.copy()
        for index in (56, 57, 58, 59):
            weak[index] = 0.01 / 12.0
            weak[index][evaluator.CLASS_TO_INDEX["black_pawn"]] = 0.60
            weak[index][evaluator.CLASS_TO_INDEX["empty"]] = 0.40
        gate = evaluator.start_gate(weak, "white_bottom")
        self.assertEqual(gate["uncertain"], 4)
        self.assertFalse(gate["ok"])
        inverted = probs.copy()
        inverted[56] = 0.01 / 12.0
        inverted[56][evaluator.CLASS_TO_INDEX["black_pawn"]] = 0.95
        gate = evaluator.start_gate(inverted, "white_bottom")
        self.assertFalse(gate["ok"])
        self.assertEqual(gate["confident_contradictions"], ["a1"])

    def test_list_models_cli_prints_pinned_hashes(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/evaluate_screen_capture_benchmark.py"),
             "--list-models", "--models", "universal150_prod"],
            capture_output=True, timeout=60, check=False,
        )
        output = (result.stdout + result.stderr).decode("utf-8", "replace")
        self.assertEqual(result.returncode, 0, output)
        self.assertIn("universal150_prod", output)
        self.assertIn("4a78b7ad6145f2849f6d7ef18be6c1c4b124f909f984131f860820f90ddfffab", output)

    def test_fen_parser_rejects_illegal_labels(self):
        with self.assertRaises(evaluator.FatalError):
            evaluator.parse_fen_to_classes("8/8/8/8/8/8/8/8 w - - 0 1")
        with self.assertRaises(evaluator.FatalError):
            evaluator.parse_fen_to_classes("too few fields")

    def test_burst_probabilities_rejects_bad_shapes_and_non_finite_values(self):
        with self.assertRaises(evaluator.FatalError):
            evaluator.burst_probabilities([np.ones((63, 13), dtype=np.float32)])
        bad = evaluator.perfect_start_probs()
        bad[0, 0] = np.nan
        with self.assertRaises(evaluator.FatalError):
            evaluator.burst_probabilities([bad])

    def test_burst_metrics_on_disagreeing_frames(self):
        truth = evaluator.parse_fen_to_classes(START_FEN)
        good = evaluator.perfect_start_probs()
        bad = good.copy()
        bad[60] = 0.01 / 12.0
        bad[60][evaluator.CLASS_TO_INDEX["white_pawn"]] = 0.99
        metrics = evaluator.burst_metrics([good, bad], truth)
        self.assertLessEqual(metrics["correct"], 64)
        self.assertGreaterEqual(metrics["correct"], 63)
        self.assertFalse(metrics["board_exact"])

    def test_burst_probabilities_sum_to_one_per_square(self):
        probs = evaluator.perfect_start_probs()
        averaged = evaluator.burst_probabilities([probs, probs.copy()])
        self.assertEqual(averaged.shape, (64, 13))
        self.assertTrue(np.allclose(averaged.sum(axis=1), np.ones(64), atol=1e-5))

    def test_burst_averaged_metrics_and_gate(self):
        probs = evaluator.perfect_start_probs()
        truth = evaluator.parse_fen_to_classes(START_FEN)
        metrics = evaluator.burst_metrics([probs, probs.copy()], truth)
        self.assertEqual(metrics["correct"], 64)
        self.assertTrue(evaluator.burst_gate([probs, probs.copy()], "white_bottom")["ok"])
        weak = probs.copy()
        for index in (56, 57, 58, 59):
            weak[index] = 0.01 / 12.0
            weak[index][evaluator.CLASS_TO_INDEX["black_pawn"]] = 0.60
            weak[index][evaluator.CLASS_TO_INDEX["empty"]] = 0.40
        self.assertFalse(evaluator.burst_gate([weak, weak.copy()], "white_bottom")["ok"])
        with self.assertRaises(evaluator.FatalError):
            evaluator.burst_probabilities([])

    def test_load_manifest_rejects_non_object_json_lines(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_manifest_shape_"))
        try:
            root = temp / "capture"
            root.mkdir()
            (root / "sessions.json").write_text(
                json.dumps({"s01": "train_screen"}), encoding="utf-8"
            )
            manifest_path = temp / "manifest.jsonl"
            manifest_path.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaises(evaluator.FatalError) as error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("must be a JSON object", str(error.exception))
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_load_manifest_rejects_tampered_frames_and_splits(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_loadmanifest_"))
        try:
            root = temp / "capture"
            session = root / "s01"
            session.mkdir(parents=True)
            (root / "sessions.json").write_text(
                json.dumps({"s01": "train_screen"}), encoding="utf-8"
            )
            frame = session / "f000.png"
            manifest.write_png(frame, 8, 8, shade=16)
            sidecar = {
                "frame": frame.name,
                "frame_size": [8, 8],
                "session_id": "s01",
                "split": "train_screen",
                "position_id": "start",
                "fen": START_FEN,
                "corners_norm": [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9],
                "orientation": "white_bottom",
                "theme": "brown",
                "brightness_pct": 70,
                "distance": "nominal",
                "angle_deg": 0,
                "source": "native-dump",
                "device": "synthetic",
                "apk_sha256": "0" * 64,
                "captured_at": "2026-11-29T10:00:00+05:30",
            }
            frame.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
            out = temp / "out"
            self.assertEqual(manifest.build(root, out)[0], 0)
            manifest_path = out / "manifest.jsonl"
            original_lines = manifest_path.read_text(encoding="utf-8")

            manifest.write_png(frame, 8, 8, shade=32)
            with self.assertRaises(evaluator.FatalError) as hash_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("hash changed", str(hash_error.exception))

            manifest.write_png(frame, 8, 8, shade=16)
            records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
            records[0]["split"] = "val_screen"
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
            )
            with self.assertRaises(evaluator.FatalError) as split_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("sessions.json", str(split_error.exception))

            position_records = [json.loads(line) for line in original_lines.splitlines()]
            position_records[0]["position_id"] = ""
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in position_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as position_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("position_id must be a non-empty string", str(position_error.exception))

            angle_records = [json.loads(line) for line in original_lines.splitlines()]
            angle_records[0]["angle_deg"] = 400
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in angle_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as angle_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("angle_deg must be within -180..180", str(angle_error.exception))

            brightness_records = [json.loads(line) for line in original_lines.splitlines()]
            brightness_records[0]["brightness_pct"] = 120
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in brightness_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as brightness_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("brightness_pct must be 0-100", str(brightness_error.exception))

            distance_records = [json.loads(line) for line in original_lines.splitlines()]
            distance_records[0]["distance"] = "macro"
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in distance_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as distance_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("distance must be near/nominal/far", str(distance_error.exception))

            theme_records = [json.loads(line) for line in original_lines.splitlines()]
            theme_records[0]["theme"] = "purple"
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in theme_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as theme_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("theme must be one of", str(theme_error.exception))

            apk_records = [json.loads(line) for line in original_lines.splitlines()]
            apk_records[0]["apk_sha256"] = "not-a-hash"
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in apk_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as apk_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("apk_sha256 must be 64 lowercase hex", str(apk_error.exception))

            device_records = [json.loads(line) for line in original_lines.splitlines()]
            device_records[0]["device"] = ""
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in device_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as device_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("device must be a non-empty string", str(device_error.exception))

            session_records = [json.loads(line) for line in original_lines.splitlines()]
            session_records[0]["session_id"] = ""
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in session_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as session_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("session_id must be a non-empty string", str(session_error.exception))

            source_records = [json.loads(line) for line in original_lines.splitlines()]
            source_records[0]["source"] = "screencap_jpeg"
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in source_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as source_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("invalid source", str(source_error.exception))

            orientation_records = [json.loads(line) for line in original_lines.splitlines()]
            orientation_records[0]["orientation"] = "sideways"
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in orientation_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as orientation_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("invalid orientation", str(orientation_error.exception))

            copy_frame = session / "f001.png"
            shutil.copyfile(frame, copy_frame)
            copy_record = json.loads(original_lines.splitlines()[0])
            copy_record.pop("sha256", None)
            copy_record["frame"] = copy_frame.name
            copy_record["relpath"] = f"s01/{copy_frame.name}"
            manifest_path.write_text(
                original_lines + json.dumps(copy_record) + "\n", encoding="utf-8"
            )
            with self.assertRaises(evaluator.FatalError) as content_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("duplicate frame content", str(content_error.exception))

            duplicate_records = original_lines.splitlines()
            manifest_path.write_text(
                "\n".join(duplicate_records + [duplicate_records[0]]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as duplicate_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("duplicate frame entry", str(duplicate_error.exception))

            bad_size_records = [json.loads(line) for line in original_lines.splitlines()]
            bad_size_records[0]["frame_size"] = ["8", "8"]
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in bad_size_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(evaluator.FatalError) as type_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("positive integers", str(type_error.exception))

            size_records = [json.loads(line) for line in original_lines.splitlines()]
            size_records[0]["frame_size"] = [64, 64]
            manifest_path.write_text(
                "\n".join(json.dumps(record) for record in size_records) + "\n", encoding="utf-8"
            )
            with self.assertRaises(evaluator.FatalError) as size_error:
                evaluator.load_manifest(manifest_path, root)
            self.assertIn("frame_size mismatch", str(size_error.exception))
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_coverage_report_warns_on_missing_condition_values(self):
        records = [
            {"split": "train_screen", "theme": "brown", "position_id": "start",
             "brightness_pct": 70, "distance": "nominal", "angle_deg": 0, "source": "native-dump"},
            {"split": "val_screen", "theme": "green", "position_id": "e4",
             "brightness_pct": 70, "distance": "nominal", "angle_deg": 0, "source": "native-dump"},
        ]
        coverage, warnings = evaluator.coverage_report(
            records, ["train_screen", "val_screen"]
        )
        self.assertEqual(coverage["train_screen"]["frames"], 1)
        self.assertTrue(any("theme=brown missing" in warning for warning in warnings))
        self.assertTrue(any("theme=green missing" in warning for warning in warnings))
        self.assertTrue(
            any("position_id=start missing" in warning for warning in warnings)
            or any("position_id=e4 missing" in warning for warning in warnings)
        )

    def test_coverage_report_with_no_frames_is_zeroed(self):
        coverage, warnings = evaluator.coverage_report([], ["train_screen", "val_screen"])
        self.assertEqual(coverage["train_screen"]["frames"], 0)
        self.assertEqual(coverage["val_screen"]["conditions"]["theme"], {})
        self.assertEqual(warnings, [])

    def test_add_to_groups_routes_one_frame_to_every_view(self):
        groups = evaluator.structure_groups()
        record = {
            "session_id": "s05", "position_id": "e4", "theme": "green",
            "brightness_pct": 70, "distance": "far", "angle_deg": 15,
            "source": "screencap", "split": "val_screen",
        }
        probs = evaluator.perfect_start_probs()
        metrics = evaluator.square_metrics(
            probs, evaluator.parse_fen_to_classes(START_FEN)
        )
        evaluator.add_to_groups(groups, record, metrics, None)
        self.assertEqual(groups["by_session"]["s05"]["frames"], 1)
        self.assertEqual(groups["by_position"]["e4"]["frames"], 1)
        self.assertEqual(groups["by_condition"]["theme"]["green"]["frames"], 1)
        self.assertEqual(
            groups["by_cell"][evaluator.cell_key(record)]["frames"], 1
        )
        self.assertEqual(
            groups["by_condition"]["source"]["screencap"]["frames"], 1
        )

        other = evaluator.structure_groups()
        self.assertEqual(other["by_session"], {})

    def test_cell_key_includes_session_position_and_condition(self):
        record = {
            "session_id": "s05", "position_id": "e4", "theme": "green",
            "brightness_pct": 70, "distance": "far", "angle_deg": 15,
            "source": "screencap",
        }
        key = evaluator.cell_key(record)
        self.assertEqual(key, ("s05", "e4", "green", "70", "far", "15", "screencap"))
        different = dict(record, theme="brown")
        self.assertNotEqual(evaluator.cell_key(different), key)

    def test_mean_or_none_ignores_missing_rates(self):
        self.assertEqual(evaluator.mean_or_none([0.5, None, 0.7]), 0.6)
        self.assertIsNone(evaluator.mean_or_none([None, None]))

    def test_strict_coverage_detects_missing_condition_values(self):
        records = [
            {"split": "train_screen", "theme": "brown"},
            {"split": "val_screen", "theme": "brown"},
            {"split": "holdout_screen", "theme": "green"},
        ]
        errors = evaluator.strict_coverage_errors(records, ["train_screen", "val_screen", "holdout_screen"])
        self.assertTrue(any("theme=brown missing" in error for error in errors))
        self.assertTrue(any("theme=green missing" in error for error in errors))
        self.assertEqual(
            evaluator.strict_coverage_errors(records[:2], ["train_screen", "val_screen"]), []
        )
        self.assertTrue(
            evaluator.strict_coverage_errors([{"theme": "brown"}], ["train_screen"])
        )

    def test_parse_splits_accepts_declared_splits_only(self):
        self.assertEqual(evaluator.parse_splits("val_screen, holdout_screen"),
                         ["val_screen", "holdout_screen"])
        with self.assertRaises(evaluator.FatalError):
            evaluator.parse_splits("train_screen,unknown")
        with self.assertRaises(evaluator.FatalError):
            evaluator.parse_splits("   ")
        self.assertEqual(
            evaluator.parse_splits("val_screen,val_screen,train_screen"),
            ["val_screen", "train_screen"],
        )

    def test_parse_chunk_size_rejects_non_positive(self):
        self.assertEqual(evaluator.parse_chunk_size(8), 8)
        self.assertEqual(evaluator.parse_chunk_size(1), 1)
        for bad in (0, -3):
            with self.assertRaises(evaluator.FatalError):
                evaluator.parse_chunk_size(bad)

    def test_batch_frames_preserves_order(self):
        records = [{"i": index} for index in range(7)]
        chunks = list(evaluator.batch_frames(records, 3))
        self.assertEqual([len(chunk) for chunk in chunks], [3, 3, 1])
        self.assertEqual([record["i"] for chunk in chunks for record in chunk], list(range(7)))

    def test_manifest_sessions_are_cross_checked(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_sessions_"))
        try:
            (temp / "sessions.json").write_text(
                json.dumps({"s01": "train_screen"}), encoding="utf-8"
            )
            records = [{"session_id": "s01", "split": "train_screen"}]
            self.assertEqual(evaluator.validate_manifest_sessions(records, temp), [])
            errors = evaluator.validate_manifest_sessions(
                [{"session_id": "s01", "split": "val_screen"}], temp
            )
            self.assertTrue(any("sessions.json" in error for error in errors))
            errors = evaluator.validate_manifest_sessions(
                [{"session_id": "s99", "split": "train_screen"}], temp
            )
            self.assertTrue(any("not declared" in error for error in errors))
            self.assertTrue(evaluator.validate_manifest_sessions(records, temp / "missing"))
            (temp / "sessions.json").write_text(
                json.dumps({"s01": "not_a_split"}), encoding="utf-8"
            )
            errors = evaluator.validate_manifest_sessions(records, temp)
            self.assertTrue(any("invalid split" in error for error in errors))
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_finalize_frame_has_no_start_gate(self):
        probs = evaluator.perfect_start_probs()
        metrics = evaluator.square_metrics(
            probs, evaluator.parse_fen_to_classes(START_FEN)
        )
        finished = evaluator.finalize_frame(metrics)
        self.assertEqual(finished["frames"], 1)
        self.assertEqual(finished["start_gate"]["frames"], 0)
        self.assertEqual(finished["start_gate"]["pass"], "0/0")
        self.assertIsNone(finished["start_gate"]["mean_uncertain"])

    def test_cell_weighted_with_no_cells(self):
        self.assertEqual(evaluator.cell_weighted([]), {"cells": 0})

    def test_finalize_frame_and_cell_weighted_averages(self):
        probs = evaluator.perfect_start_probs()
        truth = evaluator.parse_fen_to_classes(START_FEN)
        frame = evaluator.finalize_frame(evaluator.square_metrics(probs, truth))
        self.assertEqual(frame["per_square_exact_n"], "64/64")
        self.assertEqual(frame["start_gate"]["frames"], 0)

        perfect_acc = evaluator.new_accumulator()
        evaluator.add_frame(perfect_acc, evaluator.square_metrics(probs, truth), None)
        one_wrong = probs.copy()
        one_wrong[60] = 0.01 / 12.0
        one_wrong[60][evaluator.CLASS_TO_INDEX["white_pawn"]] = 0.99
        partial_acc = evaluator.new_accumulator()
        evaluator.add_frame(partial_acc, evaluator.square_metrics(one_wrong, truth), None)
        averaged = evaluator.cell_weighted(
            [evaluator.finalize(perfect_acc), evaluator.finalize(partial_acc)]
        )
        self.assertEqual(averaged["cells"], 2)
        self.assertAlmostEqual(averaged["per_square_exact_rate"], 0.9922, places=4)

    def test_calibration_reports_nonempty_bins_only(self):
        calibration = evaluator.expected_calibration_error(
            [(0.05, True), (0.95, False), (0.95, True)]
        )
        self.assertLessEqual(len(calibration["bins"]), evaluator.CALIBRATION_BINS)
        self.assertEqual(sum(bin["n"] for bin in calibration["bins"]), 3)
        self.assertTrue(all(bin["n"] > 0 for bin in calibration["bins"]))
        self.assertEqual(
            evaluator.expected_calibration_error([]),
            {"ece": None, "bins": []},
        )

    def test_model_hashes_are_stable_for_distinct_files(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_modelhashes_"))
        try:
            first = temp / "first.onnx"
            second = temp / "second.onnx"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            hashes = evaluator.model_hashes(
                {"first": str(first), "second": str(second)}
            )
            self.assertEqual(hashes["first"], evaluator.sha256_file(first))
            self.assertEqual(hashes["second"], evaluator.sha256_file(second))
            self.assertNotEqual(hashes["first"], hashes["second"])
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_calibration_source_and_holdout_guards(self):
        self.assertEqual(evaluator.expected_calibration_error([(1.0, True)] * 50)["ece"], 0.0)
        self.assertAlmostEqual(evaluator.expected_calibration_error([(1.0, False)] * 50)["ece"], 1.0)
        with self.assertRaises(evaluator.FatalError):
            evaluator.select_records(
                [{"source": "native-dump"}, {"source": "screencap"}], None
            )
        with self.assertRaises(evaluator.FatalError):
            evaluator.select_records([{"source": "native-dump"}], "screencap")
        with self.assertRaises(evaluator.FatalError):
            evaluator.select_records([{"source": "screenshot"}], None)
        chosen_records, chosen_source = evaluator.select_records(
            [{"source": "native-dump"}, {"source": "screencap"}], "screencap"
        )
        self.assertEqual(chosen_source, "screencap")
        self.assertEqual(chosen_records, [{"source": "screencap"}])
        self.assertEqual(
            evaluator.select_records([{"source": "native-dump"}], "native-dump")[1],
            "native-dump",
        )
        temp = Path(tempfile.mkdtemp(prefix="i5tool_eval_"))
        try:
            model = temp / "m.onnx"
            model.write_bytes(b"model")
            hashes = {"universal150_prod": evaluator.sha256_file(model)}
            freeze = temp / "freeze.json"
            use_log = temp / "used.json"
            with self.assertRaises(evaluator.FatalError):
                evaluator.check_holdout_guard(["holdout_screen"], hashes, None, use_log)
            with self.assertRaises(evaluator.FatalError) as missing_freeze_file:
                evaluator.check_holdout_guard(
                    ["holdout_screen"], hashes, temp / "absent.json", use_log
                )
            self.assertIn("freeze manifest not found", str(missing_freeze_file.exception))
            freeze.write_text(json.dumps({"frozen_at": "2026-11-08T12:00:00+00:00",
                                          "models": {}}), encoding="utf-8")
            with self.assertRaises(evaluator.FatalError) as empty_error:
                evaluator.check_holdout_guard(["holdout_screen"], hashes, freeze, use_log)
            self.assertIn("non-empty", str(empty_error.exception))
            freeze.write_text(json.dumps({"frozen_at": "2026-11-08T12:00:00+00:00",
                                          "models": hashes}), encoding="utf-8")
            freeze.write_text(json.dumps({"frozen_at": "yesterday", "models": hashes}), encoding="utf-8")
            with self.assertRaises(evaluator.FatalError) as time_error:
                evaluator.check_holdout_guard(["holdout_screen"], hashes, freeze, use_log)
            self.assertIn("frozen_at", str(time_error.exception))
            freeze.write_text(json.dumps({"frozen_at": "2026-11-08T12:00:00+00:00",
                                          "models": hashes}), encoding="utf-8")
            self.assertIsNotNone(evaluator.check_holdout_guard(["holdout_screen"], hashes, freeze, use_log))
            evaluator.record_holdout_use(use_log, {"models": hashes})
            with self.assertRaises(evaluator.FatalError):
                evaluator.check_holdout_guard(["holdout_screen"], hashes, freeze, use_log)
        finally:
            shutil.rmtree(temp, ignore_errors=True)


class PreflightTests(unittest.TestCase):
    def test_preflight_session_id_error_rejects_paths(self):
        self.assertIsNone(preflight.session_id_error("s01"))
        self.assertIn("non-empty", preflight.session_id_error(""))
        self.assertIn("path separators", preflight.session_id_error("s/01"))

    def test_argument_errors_reject_obvious_typos(self):
        self.assertEqual(preflight.argument_errors("10BE2A1B5Q00054", preflight.PACKAGE), [])
        self.assertTrue(preflight.argument_errors("", preflight.PACKAGE))
        self.assertTrue(preflight.argument_errors("bad serial", preflight.PACKAGE))
        self.assertTrue(preflight.argument_errors("serial", "not a package"))
        self.assertTrue(preflight.argument_errors("serial", "nodots"))

    def test_expected_hash_format_is_validated(self):
        self.assertTrue(preflight.is_sha256_hex(None))
        self.assertTrue(preflight.is_sha256_hex("A" * 64))
        self.assertFalse(preflight.is_sha256_hex("abc"))
        self.assertFalse(preflight.is_sha256_hex("g" * 64))

    def test_parse_devices_records_unauthorized_state(self):
        devices = preflight.parse_devices(
            "List of devices attached\n10BE2A1B5Q00054\tunauthorized\n\n"
        )
        self.assertEqual(devices[0]["state"], "unauthorized")

    def test_parse_devices_returns_empty_for_empty_output(self):
        self.assertEqual(preflight.parse_devices("List of devices attached\n\n \n"), [])

    def test_preflight_without_adb_blocks_without_crashing(self):
        def no_adb(args, timeout=60):
            raise AssertionError("run_adb must not be called when adb is unavailable")

        report = preflight.evaluate_preflight(
            serial="device-1", package=preflight.PACKAGE,
            apk=Path("missing.apk"), asset_model=Path("missing.onnx"),
            capture_root=Path("missing_root"), expect_apk_sha256=None,
            expect_model_sha256="0" * 64, run_adb=no_adb, adb_available=False,
        )
        self.assertFalse(report["ok"])
        self.assertTrue(any(check["name"] == "adb" for check in report["blockers"]))

    def test_parse_devices_ignores_daemon_chatter(self):
        devices = preflight.parse_devices(
            "* daemon not running; starting now at tcp:5037\n"
            "List of devices attached\n"
            "10BE2A1B5Q00054\tdevice product:vivo model:test\n\n"
        )
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["serial"], "10BE2A1B5Q00054")
        self.assertEqual(devices[0]["state"], "device")

    def test_device_and_package_parsing(self):
        devices = preflight.parse_devices(
            "List of devices attached\ndevice-1\tdevice product:vivo\nother\toffline\n\n"
        )
        self.assertEqual([device["serial"] for device in devices], ["device-1", "other"])
        self.assertEqual(
            preflight.parse_package_path("package:/data/app/base.apk\npackage:/data/app/split.apk\n"),
            "/data/app/base.apk",
        )

    def test_preflight_sha256_file_matches_bytes(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_hashfile_"))
        try:
            path = temp / "model.onnx"
            path.write_bytes(b"model bytes")
            self.assertEqual(preflight.sha256_file(path),
                             preflight.sha256_bytes(b"model bytes"))
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_installed_hash_falls_back_to_exec_out(self):
        apk_bytes = b"apk-contents"

        def runner(args, timeout=60):
            if "sha256sum" in args:
                return 1, b"", b"unavailable"
            if "exec-out" in args:
                self.assertEqual(args[-1], "/data/app/base.apk")
                return 0, apk_bytes, b""
            return 1, b"", b"unexpected"

        self.assertEqual(preflight.installed_apk_hash("serial", "/data/app/base.apk", runner),
                         preflight.sha256_bytes(apk_bytes))

    def test_installed_hash_returns_none_when_both_methods_fail(self):
        def runner(args, timeout=60):
            return 1, b"", b"unavailable"

        self.assertIsNone(
            preflight.installed_apk_hash("serial", "/data/app/base.apk", runner)
        )

    def test_installed_hash_accepts_uppercase_sha256_output(self):
        digest = "A" * 64

        def runner(args, timeout=60):
            if "sha256sum" in args:
                return 0, (digest + "  /data/app/base.apk\n").encode(), b""
            if "exec-out" in args:
                return 1, b"", b""
            return 1, b"", b"unexpected"

        self.assertEqual(preflight.installed_apk_hash("serial", "/data/app/base.apk", runner),
                         digest.lower())

    def test_parse_package_path_falls_back_to_first_split(self):
        self.assertEqual(
            preflight.parse_package_path(
                "package:/data/app/split_config.arm64_v8a.apk\n"
                "package:/data/app/split_configdensity.apk\n"
            ),
            "/data/app/split_config.arm64_v8a.apk",
        )
        self.assertIsNone(preflight.parse_package_path("no package here\n"))

    def test_fail_on_warning_cli_flag_is_exposed(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/preflight_vivo_capture.py"), "--help"],
            capture_output=True, timeout=60, check=False,
        )
        output = (result.stdout + result.stderr).decode("utf-8", "replace")
        self.assertEqual(result.returncode, 0, output)
        self.assertIn("--fail-on-warning", output)

    def test_init_capture_root_tolerates_invalid_sessions_json(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_init_bad_"))
        try:
            root = temp / "capture"
            root.mkdir()
            sessions_path = root / "sessions.json"
            sessions_path.write_text("{bad json", encoding="utf-8")
            preflight.ensure_capture_root(root)
            self.assertEqual(sessions_path.read_text(encoding="utf-8"), "{bad json")
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_init_capture_root_writes_non_overwriting_session_log(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_initroot_"))
        try:
            root = temp / "capture"
            preflight.ensure_capture_root(root)
            log_path = root / "session_log.md"
            self.assertTrue(log_path.exists())
            log_path.write_text("custom", encoding="utf-8")
            sessions_path = root / "sessions.json"
            sessions_path.write_text('{"s99":"holdout_screen"}', encoding="utf-8")
            preflight.ensure_capture_root(root)
            self.assertEqual(log_path.read_text(encoding="utf-8"), "custom")
            self.assertEqual(
                json.loads(sessions_path.read_text(encoding="utf-8")),
                {"s99": "holdout_screen"},
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_preflight_blocks_wrong_device_and_hash(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_preflight_"))
        try:
            model_bytes = b"model"
            model = temp / "model.onnx"
            model.write_bytes(model_bytes)
            apk = temp / "app.apk"
            with zipfile.ZipFile(apk, "w") as archive:
                archive.writestr(preflight.APK_ASSET_MODEL, model_bytes)
            apk_bytes = apk.read_bytes()
            apk_hash = preflight.sha256_bytes(apk_bytes)
            model_hash = preflight.sha256_bytes(model_bytes)
            root = temp / "capture"
            preflight.ensure_capture_root(root)

            def runner(args, timeout=60):
                if args == ["devices", "-l"]:
                    return 0, b"List of devices attached\ndevice-1\tdevice product:vivo\n\n", b""
                if args[-1] == "ro.product.model":
                    return 0, b"VivoTest\n", b""
                if "pm" in args and "path" in args:
                    return 0, b"package:/data/app/base.apk\n", b""
                if "sha256sum" in args:
                    return 0, (apk_hash + "  /data/app/base.apk\n").encode(), b""
                if "test" in args and "-w" in args:
                    return 0, b"", b""
                return 1, b"", b"unexpected"

            def run(**overrides):
                options = dict(
                    serial="device-1",
                    package=preflight.PACKAGE,
                    apk=apk,
                    asset_model=model,
                    capture_root=root,
                    expect_apk_sha256=apk_hash,
                    expect_model_sha256=model_hash,
                    run_adb=runner,
                    adb_available=True,
                )
                options.update(overrides)
                return preflight.evaluate_preflight(**options)

            self.assertTrue(run()["ok"])
            empty = lambda args, timeout=60: (0, b"List of devices attached\n\n", b"")
            self.assertFalse(run(run_adb=empty)["ok"])
            bad_hash = lambda args, timeout=60: (
                (0, ("0" * 64 + "  /data/app/base.apk\n").encode(), b"")
                if "sha256sum" in args else runner(args)
            )
            report = run(run_adb=bad_hash)
            self.assertFalse(report["ok"])
            self.assertTrue(any(check["name"] == "installed-matches-local" for check in report["blockers"]))

            partial_root = temp / "partial_capture"
            partial_root.mkdir()
            (partial_root / "sessions.json").write_text(
                json.dumps({"s01": "train_screen", "s05": "val_screen"}), encoding="utf-8"
            )
            (partial_root / "s01").mkdir()
            (partial_root / "s05").mkdir()
            report = run(capture_root=partial_root)
            self.assertFalse(report["ok"])
            self.assertTrue(any(check["name"] == "split-coverage" for check in report["blockers"]))

            bad_split_root = temp / "bad_split_root"
            bad_split_root.mkdir()
            (bad_split_root / "sessions.json").write_text(
                json.dumps({"s01": "not_a_split"}), encoding="utf-8"
            )
            (bad_split_root / "s01").mkdir()
            report = run(capture_root=bad_split_root)
            self.assertFalse(report["ok"])
            self.assertTrue(any(check["name"] == "sessions-json" for check in report["blockers"]))

            missing_dir_root = temp / "missing_dir_root"
            missing_dir_root.mkdir()
            (missing_dir_root / "sessions.json").write_text(
                json.dumps(preflight.CAPTURE_SESSIONS),
                encoding="utf-8",
            )
            report = run(capture_root=missing_dir_root)
            self.assertFalse(report["ok"])
            self.assertTrue(any(check["name"] == "session-dirs" for check in report["blockers"]))

            original_access = preflight.os.access
            preflight.os.access = lambda path, mode: (
                False if str(path) == str(root) else original_access(path, mode)
            )
            try:
                report = run()
                self.assertFalse(report["ok"])
                self.assertTrue(
                    any(check["name"] == "capture-root-writable" for check in report["blockers"])
                )
            finally:
                preflight.os.access = original_access

            unwritable = lambda args, timeout=60: (
                (1, b"", b"") if "test" in args and "-w" in args else runner(args)
            )
            report = run(run_adb=unwritable)
            self.assertFalse(report["ok"])
            self.assertTrue(any(check["name"] == "dump-target" for check in report["blockers"]))

            def adb_failure(args, timeout=60):
                if "getprop" in args:
                    raise preflight.PreflightError("adb connection lost")
                return runner(args, timeout=timeout)

            report = run(run_adb=adb_failure)
            self.assertTrue(
                any(check["name"] == "device-model" and check["status"] == "warn"
                    for check in report["checks"]),
                report["checks"],
            )

            bad_model = temp / "wrong.onnx"
            bad_model.write_bytes(b"different-model")
            report = run(asset_model=bad_model)
            self.assertFalse(report["ok"])
            self.assertTrue(any(check["name"] == "model-asset" for check in report["blockers"]))
        finally:
            shutil.rmtree(temp, ignore_errors=True)


class ReportTests(unittest.TestCase):
    def test_required_report_fields_distinguishes_missing_and_wrong_milestone(self):
        self.assertEqual(
            reporter.required_report_fields({}),
            ["milestone must be 5.4I.5 (missing)"],
        )
        self.assertEqual(
            reporter.required_report_fields({"milestone": "5.4I.4"}),
            ["milestone must be 5.4I.5"],
        )
        self.assertEqual(
            reporter.required_report_fields({"milestone": "5.4I.5"}),
            ["generated_at", "manifest", "manifest_sha256", "source", "splits", "models", "results"],
        )
        complete = {
            "milestone": "5.4I.5", "generated_at": "now", "manifest": "m.jsonl",
            "manifest_sha256": "a" * 64, "source": "native-dump",
            "splits": [], "models": {}, "results": {},
        }
        self.assertEqual(reporter.required_report_fields(complete), [])

    def test_report_keeps_production_without_holdout_and_enforces_promotion_rule(self):
        def metrics(exact, occupied, colour, wrong=0.0):
            return {
                "frame_weighted": {
                    "frames": 10,
                    "per_square_exact_rate": exact,
                    "board_exact": "1/10",
                    "occupancy_rate": 0.9,
                    "occupied_exact": "20/32",
                    "occupied_exact_rate": occupied,
                    "colour": "30/32",
                    "colour_rate": colour,
                    "mean_confidence": 0.8,
                    "mean_uncertain": 4.0,
                    "calibration": {"ece": 0.08},
                    "start_gate": {"pass": "8/10", "mean_wrong_colour": wrong},
                }
            }

        report = {
            "milestone": "5.4I.5",
            "generated_at": "2026-11-30T10:00:00+00:00",
            "manifest": "m.jsonl",
            "manifest_sha256": "a" * 64,
            "source": "native-dump",
            "splits": ["val_screen"],
            "models": {"universal150_prod": {}},
            "results": {"val_screen": {"models": {"universal150_prod": metrics(0.8, 0.6, 0.9)}}},
        }
        empty_model = json.loads(json.dumps(report))
        empty_model["results"]["val_screen"]["models"]["universal150_prod"] = None
        self.assertIn("n/a", reporter.render(empty_model))

        text = reporter.render(report)
        self.assertIn("val_screen", text)
        self.assertIn("Production stays", text)
        self.assertEqual(reporter.promotion_verdict(report)["keep_production"], "universal150_prod")

        holdout = json.loads(json.dumps(report))
        holdout["results"]["holdout_screen"] = holdout["results"]["val_screen"]
        holdout["holdout"] = {"freeze_manifest": "f.json"}
        holdout["results"]["holdout_screen"]["models"]["candidate"] = metrics(0.7, 0.7, 0.95)
        self.assertEqual(reporter.promotion_verdict(holdout)["keep_production"], "universal150_prod")
        holdout["results"]["holdout_screen"]["models"]["candidate"] = metrics(0.9, 0.7, 0.95, wrong=1.0)
        self.assertEqual(reporter.promotion_verdict(holdout)["keep_production"], "universal150_prod")
        holdout["results"]["holdout_screen"]["models"]["candidate"] = metrics(0.9, 0.7, 0.95)
        self.assertEqual(reporter.promotion_verdict(holdout).get("promote"), "candidate")

        no_production = json.loads(json.dumps(holdout))
        del no_production["results"]["holdout_screen"]["models"]["universal150_prod"]
        verdict = reporter.promotion_verdict(no_production)
        self.assertEqual(verdict["keep_production"], "universal150_prod")
        self.assertIn("no production result", verdict["reason"])

        no_lock = json.loads(json.dumps(holdout))
        del no_lock["holdout"]
        verdict = reporter.promotion_verdict(no_lock)
        self.assertEqual(verdict["keep_production"], "universal150_prod")
        self.assertIn("one-shot use log", verdict["reason"])

        tied = json.loads(json.dumps(holdout))
        tied["results"]["holdout_screen"]["models"]["candidate"] = metrics(0.8, 0.6, 0.9)
        self.assertEqual(reporter.promotion_verdict(tied)["keep_production"], "universal150_prod")

        no_safety = json.loads(json.dumps(holdout))
        no_safety["results"]["holdout_screen"]["models"]["candidate"] = metrics(0.9, 0.7, 0.95)
        no_safety["results"]["holdout_screen"]["models"]["candidate"]["frame_weighted"]["start_gate"] = {}
        verdict = reporter.promotion_verdict(no_safety)
        self.assertEqual(verdict["keep_production"], "universal150_prod")
        self.assertIn("lack wrong-colour diagnostics", verdict["reason"])

        production_only = json.loads(json.dumps(holdout))
        del production_only["results"]["holdout_screen"]["models"]["candidate"]
        verdict = reporter.promotion_verdict(production_only)
        self.assertEqual(verdict["keep_production"], "universal150_prod")
        self.assertNotIn("promote", verdict)

        missing_metric = json.loads(json.dumps(holdout))
        del missing_metric["results"]["holdout_screen"]["models"]["candidate"]["frame_weighted"]["occupied_exact_rate"]
        verdict = reporter.promotion_verdict(missing_metric)
        self.assertEqual(verdict["keep_production"], "universal150_prod")


    def test_decision_json_cli_writes_machine_readable_verdict(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_decision_"))
        try:
            source = temp / "report.json"
            source.write_text(
                json.dumps(
                    {
                        "milestone": "5.4I.5",
                        "generated_at": "2026-11-30T10:00:00+00:00",
                        "manifest": "m.jsonl",
                        "manifest_sha256": "a" * 64,
                        "source": "native-dump",
                        "splits": ["val_screen"],
                        "models": {"universal150_prod": {}},
                        "results": {},
                    }
                ),
                encoding="utf-8",
            )
            decision = temp / "decision.json"
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/report_screen_benchmark_i5.py"),
                 "--json", str(source), "--decision-json", str(decision), "--out", str(temp / "report.md")],
                capture_output=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
            payload = json.loads(decision.read_text(encoding="utf-8"))
            self.assertEqual(payload["milestone"], "5.4I.5")
            self.assertEqual(payload["verdict"]["keep_production"], "universal150_prod")
            self.assertFalse(payload["holdout_used_once"])
            self.assertEqual(payload["thresholds"], {})
            self.assertTrue((temp / "report.md").exists())

            with_thresholds = json.loads(source.read_text(encoding="utf-8"))
            with_thresholds["thresholds"] = {"uncertain_conf": 0.55, "start_max_uncertain": 3}
            source.write_text(json.dumps(with_thresholds), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/report_screen_benchmark_i5.py"),
                 "--json", str(source), "--decision-json", str(decision)],
                capture_output=True, timeout=60, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
            self.assertEqual(
                json.loads(decision.read_text(encoding="utf-8"))["thresholds"],
                with_thresholds["thresholds"],
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_render_without_splits_or_models(self):
        report = {
            "milestone": "5.4I.5", "generated_at": "now", "manifest": "m",
            "manifest_sha256": "a" * 64, "source": "native-dump",
            "splits": [], "models": {}, "results": {},
        }
        text = reporter.render(report)
        self.assertIn("n/a", text)
        self.assertIn("Production stays", text)

    def test_metric_row_handles_empty_model_entry(self):
        row = reporter.metric_row("universal150_prod", None)
        self.assertTrue(row.startswith("| `universal150_prod`"))
        self.assertIn("n/a", row)
        escaped = reporter.metric_row("a|b", None)
        self.assertIn("a\\|b", escaped)
        self.assertNotIn("| `a|b`", escaped)

    def test_rate_and_count_format_missing_values(self):
        self.assertEqual(reporter.rate(None), "n/a")
        self.assertEqual(reporter.rate("broken"), "n/a")
        self.assertEqual(reporter.rate(0.87654), "0.8765")
        self.assertEqual(reporter.count(None), "n/a")
        self.assertEqual(reporter.count(float("nan")), "n/a")
        self.assertEqual(reporter.count(float("inf")), "n/a")
        self.assertEqual(reporter.count("51/64"), "51/64")

    def test_decision_payload_without_manifest_is_still_machine_readable(self):
        payload = reporter.decision_payload({"results": {}, "models": {}})
        self.assertIsNone(payload["manifest"])
        self.assertIsNone(payload["manifest_sha256"])
        self.assertFalse(payload["holdout_used_once"])
        self.assertEqual(payload["thresholds"], {})

    def test_decision_payload_marks_used_holdout(self):
        report = {
            "milestone": "5.4I.5", "generated_at": "now", "manifest": "m",
            "manifest_sha256": "a" * 64, "source": "native-dump",
            "splits": ["holdout_screen"], "models": {}, "results": {},
            "holdout": {"freeze_manifest": "f.json"},
            "thresholds": {"start_max_uncertain": 3},
        }
        payload = reporter.decision_payload(report)
        self.assertTrue(payload["holdout_used_once"])
        self.assertEqual(payload["coverage_warnings"], [])
        report_with_warnings = dict(report, coverage_warnings=["theme=brown missing"])
        self.assertEqual(
            reporter.decision_payload(report_with_warnings)["coverage_warnings"],
            ["theme=brown missing"],
        )
        self.assertEqual(payload["splits"], ["holdout_screen"])
        self.assertEqual(payload["thresholds"], {"start_max_uncertain": 3})

    def test_report_rejects_malformed_evaluator_json(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_report_bad_"))
        try:
            source = temp / "bad.json"
            source.write_text("{}", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/report_screen_benchmark_i5.py"),
                 "--json", str(source)],
                capture_output=True, timeout=60, check=False,
            )
            output = (result.stdout + result.stderr).decode("utf-8", "replace")
            self.assertEqual(result.returncode, 2, output)
            self.assertIn("invalid evaluator JSON", output)
            self.assertIn("milestone must be 5.4I.5 (missing)", output)
            bad_milestone = {"milestone": "5.4I.4"}
            errors = reporter.validate_report(bad_milestone)
            self.assertTrue(any("milestone must be 5.4I.5" in error for error in errors))
            nested = {
                "milestone": "5.4I.5", "generated_at": "now", "manifest": "m",
                "manifest_sha256": "a" * 64, "source": "native-dump",
                "splits": ["val_screen"], "models": {},
                "results": {"val_screen": {"models": {"universal150_prod": {
                    "frame_weighted": "not-an-object"
                }}}},
            }
            errors = reporter.validate_report(nested)
            self.assertTrue(any("frame_weighted must be an object" in error for error in errors))
            burst = json.loads(json.dumps(nested))
            burst["results"]["val_screen"]["models"]["universal150_prod"] = {
                "burst": "not-an-object"
            }
            errors = reporter.validate_report(burst)
            self.assertTrue(any("burst must be an object" in error for error in errors))
            malformed_split = dict(nested, results={"val_screen": "not-an-object"})
            errors = reporter.validate_report(malformed_split)
            self.assertTrue(any("must be an object" in error for error in errors))
            missing_models = dict(nested, results={"val_screen": {}})
            errors = reporter.validate_report(missing_models)
            self.assertTrue(any("has no 'models' object" in error for error in errors))
            non_object_entry = dict(
                nested,
                results={"val_screen": {"models": {"universal150_prod": []}}},
            )
            errors = reporter.validate_report(non_object_entry)
            self.assertTrue(
                any("universal150_prod must be an object" in error for error in errors)
            )
            bad_split = dict(nested, results={"bogus_split": {"models": {}}})
            errors = reporter.validate_report(bad_split)
            self.assertTrue(any("unknown split" in error for error in errors))
            wrong_type = dict(nested, splits="val_screen", models="universal150_prod")
            errors = reporter.validate_report(wrong_type)
            self.assertTrue(any("'splits' has the wrong type" in error for error in errors))
            self.assertTrue(any("'models' has the wrong type" in error for error in errors))
        finally:
            shutil.rmtree(temp, ignore_errors=True)


class AccuracyGuardTests(unittest.TestCase):
    def test_audited_baseline_is_pinned_and_tampering_is_detected(self):
        baseline = {
            "asset_equals_universal150": True,
            "results": {
                "universal150_prod": {
                    board: dict(values, board_exact=False)
                    for board, values in accuracy_guard.EXPECTED.items()
                }
            },
        }
        self.assertEqual(accuracy_guard.check_report(baseline), [])
        self.assertEqual(accuracy_guard.parse_fraction("19/32"), (19, 32))
        self.assertIsNone(accuracy_guard.parse_fraction("19"))
        self.assertIsNone(accuracy_guard.parse_fraction("a/32"))
        self.assertIsNone(accuracy_guard.parse_fraction("-1/32"))
        self.assertIsNone(accuracy_guard.parse_fraction("1/ 32"))
        self.assertIsNone(accuracy_guard.parse_fraction(None))
        self.assertEqual(accuracy_guard.parse_fraction("00/01"), (0, 1))
        impossible_fraction = json.loads(json.dumps(baseline))
        impossible_fraction["results"]["universal150_prod"]["brown_start_device"]["colour"] = "32/10"
        self.assertTrue(
            any("numerator > denominator" in failure
                for failure in accuracy_guard.check_report(impossible_fraction))
        )
        bad_recall = json.loads(json.dumps(baseline))
        bad_recall["results"]["universal150_prod"]["brown_start_device"]["per_class_recall"] = {
            "white_king": "2/1",
            "black_queen": "oops",
        }
        recall_failures = accuracy_guard.check_report(bad_recall)
        self.assertTrue(any("white_king" in failure for failure in recall_failures))
        self.assertTrue(any("black_queen" in failure for failure in recall_failures))
        tampered = json.loads(json.dumps(baseline))
        tampered["results"]["universal150_prod"]["green_start_device"]["uncertain"] = 0
        self.assertTrue(any("uncertain changed" in failure for failure in accuracy_guard.check_report(tampered)))
        tampered = json.loads(json.dumps(baseline))
        tampered["asset_equals_universal150"] = False
        self.assertTrue(any("asset_equals" in failure for failure in accuracy_guard.check_report(tampered)))

        shadowed = json.loads(json.dumps(baseline))
        shadowed["results"]["candidate"] = {"brown_start_device": {"per_square_exact_n": 52}}
        self.assertTrue(
            any("beats production" in failure for failure in accuracy_guard.check_report(shadowed))
        )
        impossible = json.loads(json.dumps(baseline))
        impossible["results"]["universal150_prod"]["brown_start_device"]["board_exact"] = True
        self.assertTrue(
            any("fully exact board" in failure for failure in accuracy_guard.check_report(impossible))
        )
        bad_rate = json.loads(json.dumps(baseline))
        bad_rate["results"]["universal150_prod"]["brown_start_device"]["occupancy_rate"] = 1.5
        self.assertTrue(
            any("outside [0,1]" in failure for failure in accuracy_guard.check_report(bad_rate))
        )
        text_rate = json.loads(json.dumps(baseline))
        text_rate["results"]["universal150_prod"]["brown_start_device"]["occupancy_rate"] = "high"
        self.assertTrue(
            any("is not numeric" in failure for failure in accuracy_guard.check_report(text_rate))
        )
        candidate_missing_board = json.loads(json.dumps(baseline))
        candidate_missing_board["results"]["candidate"] = {
            "brown_start_device": {"per_square_exact_n": 30}
        }
        self.assertEqual(
            accuracy_guard.check_report(candidate_missing_board), [],
        )
        candidate_exact = json.loads(json.dumps(baseline))
        candidate_exact["results"]["candidate"] = {
            "brown_start_device": {"per_square_exact_n": 30, "board_exact": True}
        }
        self.assertTrue(
            any("candidate candidate brown_start_device unexpectedly" in failure
                for failure in accuracy_guard.check_report(candidate_exact))
        )
        self.assertEqual(
            accuracy_guard.check_report({"results": []}),
            ["'results' must be an object"],
        )
        self.assertEqual(
            accuracy_guard.check_report({}),
            [f"missing results for {accuracy_guard.MODEL}"],
        )
        self.assertEqual(
            accuracy_guard.check_report({"results": {"universal150_prod": []}}),
            [f"missing results for {accuracy_guard.MODEL}"],
        )
        missing_board = json.loads(json.dumps(baseline))
        del missing_board["results"]["universal150_prod"]["green_e4e5_device"]
        self.assertTrue(
            any("missing green_e4e5_device" in failure
                for failure in accuracy_guard.check_report(missing_board))
        )
        out_of_range = json.loads(json.dumps(baseline))
        out_of_range["results"]["candidate"] = {
            "brown_start_device": {"per_square_exact_n": 99}
        }
        self.assertTrue(
            any("out of range" in failure for failure in accuracy_guard.check_report(out_of_range))
        )

    def test_accuracy_guard_fails_cleanly_on_malformed_json(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_accuracy_cli_"))
        try:
            broken = temp / "benchmark.json"
            broken.write_text("{not json", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/check_screen_accuracy_regression.py"),
                 "--json", str(broken)],
                capture_output=True,
                timeout=60,
                check=False,
            )
            output = (result.stdout + result.stderr).decode("utf-8", "replace")
            self.assertEqual(result.returncode, 2, output)
            self.assertIn("not valid JSON", output)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_accuracy_guard_require_flag_controls_missing_json(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_accuracy_require_"))
        try:
            missing = temp / "absent.json"
            script = str(ROOT / "scripts/check_screen_accuracy_regression.py")
            skipped = subprocess.run(
                [sys.executable, script, "--json", str(missing)],
                capture_output=True, timeout=60, check=False,
            )
            self.assertEqual(skipped.returncode, 0)
            self.assertIn(b"SKIP", skipped.stdout)
            required = subprocess.run(
                [sys.executable, script, "--json", str(missing), "--require"],
                capture_output=True, timeout=60, check=False,
            )
            self.assertEqual(required.returncode, 1)
            self.assertIn(b"required but not present", required.stdout)
        finally:
            shutil.rmtree(temp, ignore_errors=True)


class ToolSelfTestCliTests(unittest.TestCase):
    def test_all_screen_tools_expose_passing_selftest(self):
        tools = (
            "build_screen_capture_manifest.py",
            "evaluate_screen_capture_benchmark.py",
            "preflight_vivo_capture.py",
            "report_screen_benchmark_i5.py",
            "check_screen_accuracy_regression.py",
        )
        for name in tools:
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / name), "--selftest"],
                capture_output=True, timeout=180, check=False,
            )
            output = (result.stdout + result.stderr).decode("utf-8", "replace")
            self.assertEqual(result.returncode, 0, f"{name}: {output}")
            self.assertIn("SELFTEST OK", output)


class ContractTests(unittest.TestCase):
    def test_contract_detects_tampered_evaluator_threshold(self):
        temp = Path(tempfile.mkdtemp(prefix="i5tool_contract_"))
        original = contract.EVALUATOR
        try:
            tampered = temp / "evaluate_screen_capture_benchmark.py"
            text = original.read_text(encoding="utf-8").replace("UNCERT_CONF = 0.55", "UNCERT_CONF = 0.99")
            tampered.write_text(text, encoding="utf-8")
            contract.EVALUATOR = tampered
            contract.failures.clear()
            contract.passes.clear()
            contract.check_tooling_contract()
            self.assertTrue(
                any("uncertainty confidence" in failure for failure in contract.failures),
                contract.failures,
            )
        finally:
            contract.EVALUATOR = original
            contract.failures.clear()
            contract.passes.clear()
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
