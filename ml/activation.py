"""Switch the active model version safely, and roll back the same way.

``activate_version`` changes **only** ``models/active.json``. No model directory is
created, modified or deleted. Steps:

1. the target version name is checked and the target loads through the hash-checked
   ``LensNetPredictor`` (so a corrupt or tampered version is never activated);
2. the current ``active.json`` is copied to ``active.json.bak-<UTC stamp>`` next to it
   (never overwriting an existing backup);
3. the pointer is rewritten and re-loaded through ``load_active_predictor``; if that
   does not yield the target version, the backup is restored and an error raised;
4. the change is appended to ``data/metadata/model_activation_log.jsonl``.

Rollback is the same call with the previous version name.

CLI::

    python -m ml.activation <model_version> --reason "why"
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ml.artifacts import ACTIVE_POINTER, set_active_version, sha256_file
from ml.config import METADATA_DIR, MODELS_DIR
from ml.inference.predictor import _VERSION_PATTERN, ArtifactIntegrityError, LensNetPredictor, load_active_predictor

ACTIVATION_LOG = METADATA_DIR / "model_activation_log.jsonl"


def current_active_version(models_dir: Path = MODELS_DIR) -> str | None:
    p = Path(models_dir) / ACTIVE_POINTER
    return json.loads(p.read_text(encoding="utf-8")).get("model_version") if p.is_file() else None


def activate_version(version: str, reason: str, *, models_dir: Path = MODELS_DIR,
                     log_path: Path = ACTIVATION_LOG) -> dict:
    """Make ``version`` the active model. Returns the log entry that was written."""
    models_dir = Path(models_dir)
    if not reason or not reason.strip():
        raise ValueError("A reason is required for every activation")
    if not _VERSION_PATTERN.match(version or ""):
        raise ArtifactIntegrityError(f"Invalid model version {version!r}")
    target = LensNetPredictor(models_dir / version, trusted_root=models_dir)  # full hash check first

    pointer = models_dir / ACTIVE_POINTER
    previous = current_active_version(models_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = None
    if pointer.is_file():
        backup = models_dir / f"{ACTIVE_POINTER}.bak-{stamp}"
        if backup.exists():
            raise FileExistsError(f"{backup} already exists")
        shutil.copy2(pointer, backup)

    set_active_version(models_dir, version)
    try:
        loaded = load_active_predictor(models_dir)
        if loaded.model_version != version or loaded.model_version != target.model_version:
            raise ArtifactIntegrityError(f"Active model loads as {loaded.model_version!r}, expected {version!r}")
    except Exception:
        if backup is not None:
            shutil.copy2(backup, pointer)
        else:
            pointer.unlink(missing_ok=True)
        raise

    entry = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "previous_version": previous,
        "new_version": version,
        "reason": reason.strip(),
        "backup_file": backup.name if backup else None,
        "backup_sha256": sha256_file(backup) if backup else None,
        "active_json_sha256": sha256_file(pointer),
    }
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("version")
    ap.add_argument("--reason", required=True)
    a = ap.parse_args()
    print(json.dumps(activate_version(a.version, a.reason), indent=2))


if __name__ == "__main__":
    main()
