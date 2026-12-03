"""S2 bundle: the deployed open-set scorer, calibrator, conformal sets, tier thresholds and
drift references, saved **beside** (not inside) the classifier version.

Layout: ``models/s2_bundles/<bundle_version>/``
  bundle.json   - base model version + base manifest SHA-256, component parameters, thresholds
  arrays.npz    - numeric arrays (no pickle)
  scorer.joblib - only for an Isolation Forest scorer (pickle; hash-checked before loading)
  manifest.json - SHA-256 of every file above

The bundle refuses to load against a classifier whose manifest differs from the one it was
built for. Nothing here touches ``models/active.json``.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.artifacts import MANIFEST, sha256_file

BUNDLES_SUBDIR = "s2_bundles"
BUNDLE_FORMAT = 1
_NAME = re.compile(r"^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")


class BundleIntegrityError(RuntimeError):
    pass


def save_bundle(out_dir: Path, *, bundle_version: str, base_model_dir: Path, config: dict,
                arrays: dict[str, np.ndarray], scorer_object=None) -> Path:
    if not _NAME.match(bundle_version):
        raise ValueError(f"Invalid bundle version {bundle_version!r}")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; bundles are immutable")
    base_manifest = Path(base_model_dir) / MANIFEST
    meta = {"bundle_format": BUNDLE_FORMAT, "bundle_version": bundle_version,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "base_model_version": json.loads(base_manifest.read_text(encoding="utf-8"))["model_version"],
            "base_model_manifest_sha256": sha256_file(base_manifest), **config}
    out_dir.mkdir(parents=True)
    (out_dir / "bundle.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.savez(out_dir / "arrays.npz", **arrays)
    files = ["bundle.json", "arrays.npz"]
    if scorer_object is not None:
        import joblib
        joblib.dump(scorer_object, out_dir / "scorer.joblib", compress=3)
        files.append("scorer.joblib")
    (out_dir / MANIFEST).write_text(json.dumps(
        {"bundle_version": bundle_version, "files": {f: {"sha256": sha256_file(out_dir / f)} for f in files}},
        indent=2), encoding="utf-8")
    return out_dir


def load_bundle(bundle_dir: Path, base_model_dir: Path) -> tuple[dict, dict, object | None]:
    """Verify hashes and the base-model binding; return (config, arrays, scorer_object)."""
    bundle_dir = Path(bundle_dir)
    man_path = bundle_dir / MANIFEST
    if not man_path.is_file():
        raise BundleIntegrityError(f"No {MANIFEST} in {bundle_dir}")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    for name, info in man["files"].items():
        p = bundle_dir / name
        if not p.is_file() or sha256_file(p) != info["sha256"]:
            raise BundleIntegrityError(f"Bundle file {name} missing or modified; refusing to load")
    cfg = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    if sha256_file(Path(base_model_dir) / MANIFEST) != cfg["base_model_manifest_sha256"]:
        raise BundleIntegrityError("Bundle was built for a different classifier version")
    with np.load(bundle_dir / "arrays.npz", allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}
    scorer = None
    if "scorer.joblib" in man["files"]:
        import joblib
        scorer = joblib.load(bundle_dir / "scorer.joblib")
    return cfg, arrays, scorer
