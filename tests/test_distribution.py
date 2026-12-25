"""Portable checkout checks. No API credentials, downloads or experiment outputs."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import project
import setup_data


class DistributionTests(unittest.TestCase):
    def test_vendor_matches_manifest(self):
        project.verify_source()
        from flexamem.bench.locomo import data
        self.assertTrue(Path(data.__file__).resolve().is_relative_to(ROOT / "src/flexamem"))

    def test_detect_source_changes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "third_party/flexamem/SHA256SUMS"
            manifest.parent.mkdir(parents=True)
            code = root / "src/flexamem/module.py"
            code.parent.mkdir(parents=True)
            manifest.write_text("0" * 64 + "  src/flexamem/module.py\n")
            for content in (None, "changed"):
                if content:
                    code.write_text(content)
                with self.assertRaisesRegex(RuntimeError, "module.py"):
                    project.verify_source(root)

    def test_dataset_override(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(project.locomo_path(), ROOT / "data/locomo10.json")
            os.environ["LOCOMO_DATA"] = "other.json"
            self.assertEqual(project.locomo_path(), Path("other.json").resolve())

    def test_corrupt_input_preserves_existing_dataset(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "locomo10.json"
            target.write_bytes(b"existing")
            source = Path(tmp) / "other.json"
            source.write_bytes(b"bad data")
            with self.assertRaisesRegex(ValueError, "checksum"):
                setup_data.prepare_data(target, source)
            self.assertEqual(target.read_bytes(), b"existing")
