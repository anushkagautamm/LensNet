"""Versioned model-artefact layout, shared by training (writer) and inference (reader).

Layout of one model version::

    models/<model_version>/
        manifest.json          <- file list + SHA-256 of every artefact, selected model
        model.joblib           <- trained scikit-learn estimator (pickle-based!)
        preprocessor.json      <- fitted FeaturePreprocessor (feature order, medians, ...)
        label_mapping.json     <- class order and raw-label -> class mapping
        model_config.json      <- estimator type and hyper-parameters
        metrics.json           <- validation + test metrics for all candidates
        training_metadata.json <- dataset version/provenance, library versions, timings
        <extra>.json           <- optional extra JSON files (e.g. S1 selection_log.json),
                                  listed and hashed in the manifest like the others
    models/active.json         <- {"model_version": "..."} : which version inference loads by default

Security: ``model.joblib`` is a pickle, and loading a pickle can execute
code. Inference therefore (1) only loads from a trusted directory and
(2) verifies the SHA-256 recorded in ``manifest.json`` before loading.
The hash check provides *integrity* (detects corrupted or partially
replaced files), not *authenticity*: whoever can write to ``models/`` can
also rewrite the manifest. Protection against a malicious writer comes from
file-system permissions on ``models/``. Everything else is plain JSON.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

MANIFEST = "manifest.json"
MODEL_FILE = "model.joblib"
PREPROCESSOR_FILE = "preprocessor.json"
LABEL_MAPPING_FILE = "label_mapping.json"
MODEL_CONFIG_FILE = "model_config.json"
METRICS_FILE = "metrics.json"
TRAINING_METADATA_FILE = "training_metadata.json"
ACTIVE_POINTER = "active.json"
ARTIFACT_FORMAT_VERSION = 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while data := fh.read(1 << 20):
            h.update(data)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def save_model_artifacts(
    out_dir: Path,
    *,
    model_version: str,
    model: Any,
    preprocessor,
    label_mapping: dict,
    model_config: dict,
    metrics: dict,
    training_metadata: dict,
    extra_files: dict[str, Any] | None = None,
) -> Path:
    """Write a complete, versioned artefact directory. Refuses to overwrite.

    ``extra_files`` maps a file name (``*.json``, no path) to a JSON-serialisable
    object; each is written and covered by the manifest hashes.
    """
    extra_files = dict(extra_files or {})
    core = {MANIFEST, MODEL_FILE, PREPROCESSOR_FILE, LABEL_MAPPING_FILE, MODEL_CONFIG_FILE,
            METRICS_FILE, TRAINING_METADATA_FILE}
    for name in extra_files:
        if (name in core or not name.endswith(".json") or Path(name).name != name
                or name.startswith(".")):
            raise ValueError(f"Invalid extra artefact file name {name!r}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} already exists; model versions are immutable")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / MODEL_FILE, compress=3)
    preprocessor.save(out_dir / PREPROCESSOR_FILE)
    _write_json(out_dir / LABEL_MAPPING_FILE, label_mapping)
    _write_json(out_dir / MODEL_CONFIG_FILE, model_config)
    _write_json(out_dir / METRICS_FILE, metrics)
    _write_json(out_dir / TRAINING_METADATA_FILE, training_metadata)
    for name, obj in extra_files.items():
        _write_json(out_dir / name, obj)
    files = [MODEL_FILE, PREPROCESSOR_FILE, LABEL_MAPPING_FILE, MODEL_CONFIG_FILE,
             METRICS_FILE, TRAINING_METADATA_FILE, *extra_files]
    _write_json(out_dir / MANIFEST, {
        "artifact_format_version": ARTIFACT_FORMAT_VERSION,
        "model_version": model_version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {f: {"sha256": sha256_file(out_dir / f), "bytes": (out_dir / f).stat().st_size} for f in files},
    })
    return out_dir


def set_active_version(models_dir: Path, model_version: str) -> None:
    _write_json(models_dir / ACTIVE_POINTER, {"model_version": model_version})
