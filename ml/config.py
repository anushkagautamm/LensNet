"""Central configuration for the LensNet ML pipeline.

Everything that affects reproducibility (paths, random seed, label mapping,
split fractions) lives here so that it is defined exactly once and can be
recorded in artefact metadata.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the project root, resolved from this file's location
# so scripts work regardless of the current working directory).
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MODELS_DIR = PROJECT_ROOT / "models"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
RANDOM_SEED = 42

# Number of CSV rows read at a time. Keeps peak memory bounded: the raw files
# are never loaded into memory all at once.
CHUNK_SIZE = 200_000

# --------------------------------------------------------------------------
# Expected raw dataset (CICIDS2017 MachineLearningCSV)
# --------------------------------------------------------------------------
EXPECTED_RAW_FILES = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)
EXPECTED_COLUMN_COUNT = 79
LABEL_COLUMN = "Label"

# --------------------------------------------------------------------------
# Label strategy
#
# RAW_TO_CLASS maps every *normalised* raw label (see
# ml.preprocessing.labels.normalize_raw_label) to a model class.
# A value of None means "known label, deliberately excluded from the 7-class
# model". Exclusions are counted and reported, never silently dropped.
# Any label NOT listed here causes the pipeline to stop with an error.
# --------------------------------------------------------------------------
RAW_TO_CLASS: dict[str, str | None] = {
    "BENIGN": "Benign",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Bot": "Bot",
    # Too few samples to train or evaluate meaningfully (36 and 11 rows).
    # Excluded from the 7-class model pending owner decision; see
    # DECISIONS_LOG.md.
    "Infiltration": None,
    "Heartbleed": None,
}

# Fixed class order used for model outputs, reports and confusion matrices.
CLASS_ORDER = (
    "Benign",
    "DoS",
    "DDoS",
    "PortScan",
    "BruteForce",
    "WebAttack",
    "Bot",
)
BENIGN_CLASS = "Benign"
