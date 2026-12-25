"""Paths and provenance checks shared by the experiment entry points."""
from hashlib import sha256
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = "37ba0ce2b4d14f6746e819b6a2d728ad74c364f2"


def locomo_path():
    return Path(os.getenv("LOCOMO_DATA", ROOT / "data/locomo10.json")).expanduser().resolve()


def verify_source(root=ROOT):
    manifest = root / "third_party/flexamem/SHA256SUMS"
    expected = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    actual = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
              for p in (root / "src/flexamem").rglob("*.py")}
    changes = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    if not expected or changes:
        raise RuntimeError(f"FlexA-Mem {REV} source mismatch: {changes}")
