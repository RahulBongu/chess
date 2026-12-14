# Research and benchmark scripts

Offline Python tooling for capture, benchmarking, evaluation, and training.
On Windows use the `py` launcher (`py -3 ...`); CI uses `python`. These
scripts never change production code or labels: evaluation and reporting
tools only read evidence and print or write reports.

## Screen benchmark pipeline (Milestone 5.4I.5)

The fixed laptop-screen benchmark and the vivo capture-corpus workflow.
See `docs/VIVO_SCREEN_CAPTURE_PROTOCOL_54I5.md` for the protocol.

- `benchmark_screen_i5.py` — fixed screen benchmark replicating the
  device sampling path (orange-contour corners, Canny square quad, manual
  fallback).
- `render_screen_board.py` — renders digital boards used as benchmark input.
- `preflight_vivo_capture.py` — device/APK/model/capture-root preflight
  before a capture session (serial via `--serial` or `ANDROID_SERIAL`).
- `build_screen_capture_manifest.py` — builds and validates the
  session-split capture manifest.
- `evaluate_screen_capture_benchmark.py` — evaluates a capture corpus:
  calibration, burst gate, and the frozen one-shot holdout.
- `report_screen_benchmark_i5.py` — accuracy report and machine-readable
  promotion verdict from an evaluator JSON.
- `check_screen_accuracy_regression.py` — regression guard pinning the
  audited laptop-screen baseline.
- `verify_screen_benchmark_contract.py` — contract/self-test guard for the
  benchmark and the production ONNX asset.

## Benchmarks and evaluation

- `benchmark_screen_chessboards.py` — laptop-screen chessboard benchmark.
- `benchmark_board_geometry.py` — real-image board geometry benchmark.
- `benchmark_detector_bounds.py` — bounds-clamped detector benchmark.
- `benchmark_detector_clamp_tolerance.py` — clamp-with-tolerance detector
  benchmark.
- `evaluate_real_benchmark.py` — offline real-world piece-recognition
  benchmark.
- `evaluate_classifier_families.py` — classifier-family evaluation with
  performance gates.
- `evaluate_milestone_54h_comparison.py` — baseline-vs-candidate RGB model
  comparison across domains.
- `evaluate_production_adoption.py` — Python reproduction of the
  TypeScript recognition/adoption path.
- `reconcile_benchmark_metrics.py` — reconciles adoption metrics from the
  milestone evaluations.
- `audit_evaluation_metrics.py` — audits reported evaluation metrics.
- `analyze_confusion_matrix.py` — confusion-matrix analysis for classifier
  errors.
- `diagnose_preprocessing.py` — controlled preprocessing-effect diagnosis.
- `verify_preprocessing_parity.py` — TypeScript/Python preprocessing parity
  verification.
- `test_temporal_averaging_effects.py` — effect of temporal frame averaging
  on recognition.

## Datasets and capture

- `external_benchmark_adapter.py` — adapts external public full-board
  datasets to the benchmark format.
- `audit_external_annotations.py` — FENiT annotation quality audit.
- `audit_orientation_metrics.py` — orientation-metric reconciliation.
- `explore_fenit_annotations.py` — explores FENiT annotation structure.
- `extract_square_crops.py` — offline crop extraction for capture
  categories.
- `validate_capture_manifest.py` — validates physical-capture manifest
  JSONL files.
- `generate_digital_crops.py` — generates clean-room digital training crops.

## Training

- `train_rgb_square_model.py` — trains the clean-room 13-class RGB square
  classifier.
- `train_cnn_candidate.py` — lightweight CNN feasibility candidate.
- `train_piece_classifier.py` — HOG piece-classifier training/evaluation
  harness.
- `train_real_candidate.py` — real-world piece-classifier adaptation.

## Standalone verification scripts

- `test_starting_position_verification.py` — strict standard-start
  verification mirroring the TypeScript verifier.

The automated test suites live in `tests/` (`pnpm test`, `pnpm
test:python`) and are the quality gate; scripts here are research tooling.
