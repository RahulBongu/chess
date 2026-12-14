#!/usr/bin/env python3
"""Integrity tests for the square-classifier model registry.

Verifies that every ONNX file listed in models/README.md exists with the
recorded byte size and SHA-256, and that the asset bundled into the Android
app is byte-identical to the registered production model. These are
file-integrity checks only; they make no accuracy claims.
"""

import hashlib
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "models" / "README.md"
PRODUCTION_ASSET = (
    ROOT
    / "modules"
    / "live-camera"
    / "android"
    / "src"
    / "main"
    / "assets"
    / "rgb_square_classifier_v1.onnx"
)
ROW_PATTERN = re.compile(
    r"\|\s*`?(?P<name>[^|`]+?)`?\s*\|\s*`(?P<file>[^`]+?\.onnx)`\s*\|"
    r"\s*(?P<bytes>[\d,]+)\s*\|\s*`(?P<sha256>[0-9a-f]{64})`\s*\|"
    r"\s*(?P<status>[^|]+?)\s*\|"
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def registry_rows():
    text = REGISTRY.read_text(encoding="utf-8")
    return [
        {
            "name": match.group("name").strip(),
            "file": match.group("file").strip(),
            "bytes": int(match.group("bytes").replace(",", "")),
            "sha256": match.group("sha256"),
            "status": match.group("status").strip(),
        }
        for match in ROW_PATTERN.finditer(text)
    ]


class ModelRegistryTests(unittest.TestCase):
    def test_registry_lists_models(self):
        self.assertGreaterEqual(
            len(registry_rows()), 5, "models/README.md must register its ONNX files"
        )

    def test_registered_files_match_size_and_hash(self):
        for row in registry_rows():
            with self.subTest(file=row["file"]):
                path = ROOT / "models" / row["file"]
                self.assertTrue(path.exists(), f"registered model missing: {row['file']}")
                self.assertEqual(path.stat().st_size, row["bytes"])
                self.assertEqual(sha256_of(path), row["sha256"])

    def test_bundled_asset_is_the_production_model(self):
        production = [row for row in registry_rows() if "Production" in row["status"]]
        self.assertEqual(len(production), 1, "exactly one model must be marked Production")
        self.assertTrue(PRODUCTION_ASSET.exists(), "bundled production asset is missing")
        self.assertEqual(sha256_of(PRODUCTION_ASSET), production[0]["sha256"])


if __name__ == "__main__":
    unittest.main()
