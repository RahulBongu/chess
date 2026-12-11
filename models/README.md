# Square-classifier model registry

All models in this directory are 13-class RGB square classifiers. The shared
runtime contract is:

- Input: 64 squares × 3 channels × 64 × 64, NCHW
- Pixel normalization: `(x / 127.5) − 1`
- Sampling: bilinear, central 64/72 window (`SQUARE_INSET = (1 − 64/72) / 2`)
- Output order: `empty`, six white piece types, six black piece types

Only `universal150` is bundled into the Android app, as
`modules/live-camera/android/src/main/assets/rgb_square_classifier_v1.onnx`.
The other files are offline candidates and legacy artifacts.

| Benchmark name | File | Bytes | SHA-256 | Status |
|---|---|---:|---|---|
| `universal150_prod` | `rgb_square_classifier_v1_balanced_strong_universal150.onnx` | 235,025 | `4a78b7ad6145f2849f6d7ef18be6c1c4b124f909f984131f860820f90ddfffab` | **Production** |
| `balanced150fix` | `rgb_square_classifier_v1_balanced_strong_balanced150fix.onnx` | 235,025 | `2c9a251cdb3a3e56c37dcd029b6b586939f89f2390513c3ee473cd01c60d311e` | Candidate |
| `zenodo_long` | `rgb_square_classifier_v1_zenodo_strong_long.onnx` | 115,398 | `ace54511b8c4f735071358dced84a0a13ff0b7bbf5667ced1ae9c4b9228bdff5` | Candidate |
| `wide150` | `rgb_square_classifier_v1_zenodo_strong_wide150.onnx` | 235,025 | `8db96e23993e92ad2aff6bce985921885a8bb411db5e39609fdfa9dff35f35b3` | Candidate |
| — | `rgb_square_classifier_v1_zenodo_strong.onnx` | 115,398 | `60cf34d36255a24351578dc9c61c557e215b95bbdc9979f7c5e2d4eb7bf2d08f` | Legacy candidate |
| — | `rgb_square_classifier_v1_zenodo_strong_smoke2.onnx` | 115,398 | `da594bb925bab5c5728e30754aac63a94b1ba1bca82b6f4ba712e10122acb223` | Smoke-test artifact |

## Promotion rule

A candidate may replace `universal150` only if, on the frozen one-shot
`holdout_screen` corpus, it beats production on **all three** of:

1. Per-square exact rate
2. Occupied-exact rate
3. Colour rate

…without producing more wrong-colour home squares. A tie keeps production.
Digital-crop accuracy is not promotion evidence: `universal150` is the only
candidate trained with the 2,600 digital crops, so its digital score is
training leakage.

## Verification

```powershell
py -3 scripts/evaluate_screen_capture_benchmark.py --list-models
py -3 scripts/check_screen_accuracy_regression.py --require
py -3 scripts/verify_screen_benchmark_contract.py
```

See `docs/MILESTONE_54I5_ACCURACY_SNAPSHOT.md` for the audited laptop-screen
baseline and `docs/VIVO_SCREEN_CAPTURE_PROTOCOL_54I5.md` for the held-out
promotion protocol.
