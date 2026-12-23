# Milestone 5.4I.5 — accuracy snapshot (2026-11-29)

Status: **HOLD**. These are screen-camera measurements on three laptop frames,
not physical 3D-board results and not a vivo corpus. No model has been swapped.

## Production model

| Field | Value |
|---|---|
| Model | `universal150` (`universal150_prod` in the benchmark) |
| Asset SHA-256 | `4a78b7ad6145f2849f6d7ef18be6c1c4b124f909f984131f860820f90ddfffab` |
| Classes | `empty` + 6 white + 6 black piece types (13) |
| Input | 64×64 RGB square crops, `(x/127.5−1)` NCHW, 72→centre-64 inset |

## Audited laptop-screen baseline (device sampling path)

| Board | per-square exact | board exact | occupancy | occupied-exact | colour | uncertain |
|---|---:|---:|---:|---:|---:|---:|
| brown_start | 51/64 | no | 64/64 | 19/32 | 32/32 | 16 |
| green_start | 23/64 | no | — | — | — | 43 |
| green_e4e5 | 31/64 | no | — | — | — | 39 |

Start-gate replica on `green_start`: 31 uncertain, 10 centre occupied,
12/16 white home, 12/16 black home, 4 wrong-colour home squares — the gate
fails. On `brown_start`: 1 uncertain, 0 centre occupied, 16/16 both colours,
0 wrong-colour — the gate passes.

These numbers are pinned by `scripts/check_screen_accuracy_regression.py`;
the script exits non-zero if the audit values change or if a candidate starts
beating production on the brown board.

## Candidate comparison (same three laptop frames)

| Model | brown per-square | start gate |
|---|---:|---|
| `universal150` (production) | 51/64 | passes brown |
| `balanced150fix` | 41/64 | fails |
| `zenodo_long` | 40/64 | fails; inverts white home pieces |
| `wide150` | 41/64 | fails brown |

The digital-crop top-1 of 1.000 is training-set leakage (only universal150 was
trained on those 2,600 crops) and is not screen accuracy.

## Device acceptance (5.4I.4)

| Gate | Result |
|---|---|
| Automatic start | FAIL (29–31 uncertain squares) |
| Manual one-ply `e2–e4` | FAIL (0 moves detected) |
| Epoch resets | 0 / 1107 s |

The app is stable but not accurate enough on the vivo for the first move.
No vivo screen corpus has been captured; the phone was not connected during
this audit window.

## Gates added to prevent a misleading pass

- `scripts/build_screen_capture_manifest.py` — session-split manifest validation.
- `scripts/evaluate_screen_capture_benchmark.py` — identical crops, source guard,
  calibration, burst-averaged gate, frozen one-shot holdout.
- `scripts/report_screen_benchmark_i5.py` — per-split accuracy report and
  machine-readable promotion verdict.
- `scripts/preflight_vivo_capture.py` — supplied device serial, APK hash, model hash,
  capture root and dump-target checks.
- `scripts/verify_screen_benchmark_contract.py` — pins thresholds and runs
  every tool's self-test.

Promotion rule remains: a candidate may replace `universal150` only if it wins
on `holdout_screen` on per-square exact **and** occupied-exact **and** colour,
without more wrong-colour home squares. A tie keeps production. Uncertainty
thresholds were not widened.

## Useful offline commands

```powershell
py -3 scripts/evaluate_screen_capture_benchmark.py --list-models
py -3 scripts/check_screen_accuracy_regression.py --require
py -3 scripts/report_screen_benchmark_i5.py --json <result.json> --decision-json <decision.json>
py -3 scripts/verify_screen_benchmark_contract.py
```

`--require` makes the accuracy guard fail when the benchmark JSON is absent
(useful in CI). The report validates its input and writes a machine-readable
promotion verdict. The contract checker pins all thresholds and runs every
tool's self-test.

## Ready-to-send Dec 17 status check

Title (max 80 chars): `Missing contributions on 2026-12-17 — rebuild request for RahulBongu`

Subject/body details for the ticket:

- Profile: `github.com/RahulBongu`
- Repository: `RahulBongu/chess` (public, standalone — not a fork)
- Default branch: `main`
- Affected date: `2026-12-17` (UTC)
- Commits: `ae8ded7`, `1706073`, `0322c60`, `d68963f`, `37dacfa`, `2f858bd`, `bb2ad2f`, `1d85c55`, `d984333`, `a381b70`
- Author email used on the commits: `rahulbongu30@gmail.com`
- Confirmation: commits are on the default branch and the repository is not a fork
- The `.patch` `From:` line matches the email connected to the account, and more than 24 hours have passed

## Validation inventory (2026-12-23 additions)

- accessibility contract: every Pressable labelled, every Image labelled or
  hidden, title-styled text carries a header role, decorative glyphs hidden,
  every TextInput declares a placeholder, dynamic status uses polite live
  regions;
- app configuration: display name/slug/scheme stable, iOS bundle id mirrors
  the Android package, web language/theme/background/display pinned, splash
  (light and dark) assets exist, EAS profiles present;
- theme tokens: spacing scale strictly increasing, shared chrome colors are
  valid hex, utility screens do not re-declare chrome hexes or bare spacing
  literals, shared button chrome defined once;
- Python tooling: every script/test Python file compiles (syntax gate), and
  the model registry matches recorded sizes and SHA-256 hashes.

Offline guards now cover the full claims chain:

- label integrity: 6-field FEN, both kings, no back-rank pawns, legal castling
  rights, en-passant side consistency, ISO-8601 capture timestamps, ordered
  convex corner quads, duplicate-frame hashes;
- corpus integrity: session-level splits, exactly one source per comparison,
  balanced condition coverage, 10-frame burst target (under and over), no
  mixed/unknown sources;
- gate integrity: at most 3 prior-resolved uncertain squares, confident
  contradictions at `p >= 0.8, margin >= 0.4`, wrong-colour home detection,
  centre-occupancy detection, negative uncertainty allowance refused;
- result integrity: audited screen metrics pinned per board, no candidate
  falsely beating production on the brown baseline, no false board-exact
  claims, promotion tied to holdout wins on all three metrics without more
  wrong-colour home squares;
- device readiness: supplied device serial, installed APK hash, APK/asset model hash,
  dump target writability, all three splits declared.

None of these guards substitutes for the on-device automatic-start and first-ply
acceptance, which still require the vivo to be connected.

## Input-hardening notes (2026-12-01)

- A manifest line that is valid JSON but not an object is rejected; the
  evaluator no longer crashes on a hand-edited JSONL record.
- A split with no frames leaves the model entry `null` in the evaluator JSON;
  the report renders it as `n/a` instead of failing, and the validator treats
  it as "no data", not as a malformed result.
- The accuracy guard reports a clear error for a non-object `results` field or
  missing production model instead of raising an attribute error.
- Preflight converts mid-run adb failures into warning/block checks without
  aborting the remaining checks; a failed `pm path` or hash still blocks. It
  does not read or record the phone model.
- FEN labels with an en-passant target inconsistent with the side to move are
  rejected, as are castling rights without the matching king and rook.

These are reporting/validation fixes only. They change no threshold, no model,
and no accuracy number.

## Safety invariants added 2026-12-01

- The holdout freeze manifest must contain at least one pinned model; an empty
  freeze cannot unlock the one-shot holdout.
- A candidate with better holdout metrics but no wrong-colour diagnostics does
  not trigger a promotion — absence of the safety number is not evidence of
  safety.
- Capture timestamps must move forward within a session; a backwards jump is
  reported as a warning so a mixed-up burst cannot be silently averaged.
- Candidate per-square counts are range-checked (0..64). An impossible count
  blocks the report rather than inflating a comparison.
- Calibration bins report only non-empty buckets, so a bin count cannot be
  mistaken for a confidence distribution.

None of these invariants changes the audited numbers in this document.

## Additional invariants (2026-12-02)

- The one-shot holdout freeze manifest must carry an ISO-8601 `frozen_at`
  timestamp; a file of hashes alone cannot unlock holdout.
- The machine-readable promotion verdict carries both the one-shot holdout flag
  and the pinned thresholds, so a quoted decision can be checked without
  re-reading the evaluator JSON.
- Board themes outside `green`/`brown` are flagged: a condition value the
  audited boards never had cannot be compared with their metrics.
- The host capture root must be writable before a session starts; preflight
  blocks otherwise instead of failing after the phone is set up.
- Audited rate fields are checked to be in `[0, 1]` and candidate per-square
  counts in `[0, 64]`; an impossible number blocks the report.

The audited numbers and the production model are unchanged by these guards.

## Final guard additions (2026-12-02)

- A candidate claiming `board_exact: true` on any audited screen board is
  rejected; only production metrics are pinned, but no candidate may silently
  claim a perfect board either.
- Report top-level `splits` and `models` fields are type-checked, so a string
  cannot masquerade as a split list.
- The manifest source-warning path normalizes missing sources to strings
  instead of throwing a `TypeError`; a missing `source` is reported as unknown.
- Installed APK hashes from `sha256sum` are lower-cased before comparison,
  tolerating uppercase tool output without weakening the pin.
- Split-APK installs fall back to the first `package:` path when no `base.apk`
  is present, recorded in preflight diagnostics rather than failing silently.

These are validation fixes. No accuracy figure, model, or threshold changed.

## Validation expansion (2026-12-03)

Offline checks now also cover the benchmark helper layer itself: ordered
corner normalization, softmax normalization, the pinned 64/72 crop ratio and
0.55/0.08 uncertainty thresholds. Corpus checks cover concave/tiny corner
quads, black-bottom truth rotation, per-class recall accounting, and
wrong-colour home counting. Preflight covers a missing `adb` binary, uppercase
`sha256sum` output, and the `exec-out cat` hash fallback.

`sessions.json` values outside train/val/holdout are rejected before any model
is loaded, so a typo cannot silently drop a session from comparison. None of
these changes alters the audited numbers or promotes a candidate.

## Data integrity (2026-12-04)

- Manifest records carry the validated PNG `frame_size`; the evaluator
  re-checks it against the PNG header before inference, catching a manifest
  that was edited after capture.
- Report validation rejects unknown split keys and requires split/model
  collections to have the right shape.
- Strict coverage no longer raises `KeyError` on a record without a split; it
  reports the missing value instead.
- Preflight blocks when session directories declared in `sessions.json` do not
  exist, and initializes without overwriting an existing session log or split
  map.

The audited metrics and production model are unchanged.

## Promotion safety (2026-12-05)

A holdout result without the evaluator's one-shot use-log marker no longer
promotes a candidate. Even a clean sweep on holdout metrics stays with
`universal150` if the freeze-and-lock evidence is missing, so a hand-edited
JSON cannot bypass the protocol. Requested splits are deduplicated before
evaluation, preventing the same session from being counted twice.

No accuracy number or production model changed.

## Corpus and metric hardening (2026-12-06)

- Sidecars with an unknown camera `orientation` are rejected instead of
  silently defaulting, and `position_id` must be a plain token (no path
  separators or padding) because it becomes a manifest key.
- The evaluator refuses a manifest that lists the same frame twice; a duplicate
  line would otherwise double that frame's weight in every rate.
- `--chunk-size` below 1 is an error rather than being silently clamped.
- Preflight blocks on malformed `--expect-*-sha256` values (not 64 hex), so a
  truncated hash cannot look like a model mismatch.
- The accuracy guard parses `numerator/denominator` strings and rejects a
  numerator larger than its denominator.

The audited numbers and the production model are unchanged by these guards.

## Label and argument guards (2026-12-07)

- `device` must be a non-empty string and `frame` a bare file name, so a
  manifest cannot smuggle a path into the frame list.
- One board labelled with two `position_id` values in the same session is
  warned about; both would be evaluated as if they were different positions.
- The evaluator rejects unknown `orientation` values and non-integer
  `frame_size` before inference instead of failing deep inside sampling.
- The accuracy guard validates per-class recall fractions as well as the
  summary counts.
- Preflight rejects an empty or whitespace-containing serial/package, and a
  package without a dot, before running adb.
- Decision JSON carries the coverage warnings next to the verdict.
- Markdown metric rows escape `|` so a model name cannot break the table.

No accuracy figure, model or threshold changed.

## Identity and input guards (2026-12-08)

- Session ids must be plain tokens in both the capture manifest and preflight;
  they become directory names.
- Capture timestamps without a timezone are reported but not compared; mixing
  naive and aware times would otherwise raise during burst ordering.
- The evaluator rejects duplicate frame bytes even when the file names differ,
  and requires non-empty session/position/device ids, a valid source, and a
  64-hex APK hash on every record.
- Reports validate the burst metrics object as well as frame/cell weighted.
- The accuracy guard rejects non-numeric rates, not just out-of-range ones.

The audited numbers and production model are unchanged.

## Condition validation (2026-12-09)

Brightness, camera angle, distance and theme are now validated by shared
helpers in the manifest builder and re-checked by the evaluator before any
model is loaded. A sidecar with a malformed condition cannot silently join a
burst: such a frame would pollute per-condition accuracy and coverage.
The contract checker pins both layers.

No accuracy figure, model or threshold changed.
