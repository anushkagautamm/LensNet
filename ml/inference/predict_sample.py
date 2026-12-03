"""Demonstrate single-flow inference with the active model.

Takes one flow from the processed *validation* partition (or a JSON file of
``{feature_name: value}``), runs it through the inference module and prints
the result next to the true label.

    python -m ml.inference.predict_sample            # first validation flow of each class
    python -m ml.inference.predict_sample --json flow.json
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from ml.config import CLASS_ORDER, PROCESSED_DIR
from ml.inference.predictor import load_active_predictor

DATASET_VERSION = "cicids2017_v1"


def main() -> None:
    # Harmless joblib notice on this machine (cannot count physical cores).
    warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, help="JSON file with {feature_name: value}")
    args = parser.parse_args()

    predictor = load_active_predictor()
    print(f"Loaded model {predictor.model_version} ({predictor.model_config['estimator']})")

    if args.json:
        flow = json.loads(args.json.read_text(encoding="utf-8"))
        print(json.dumps(predictor.predict(flow), indent=2))
        return

    # Validation flows are used for the demo so that the test set stays locked.
    with np.load(PROCESSED_DIR / DATASET_VERSION / "val.npz", allow_pickle=False) as d:
        X, y = d["X"], d["y"]
    for cls_idx, cls in enumerate(CLASS_ORDER):
        row = int(np.flatnonzero(y == cls_idx)[0])
        flow = dict(zip(predictor.feature_names, X[row].tolist()))
        result = predictor.predict(flow)
        top = sorted(result["scores"].items(), key=lambda kv: -kv[1])[:2]
        print(f"true={cls:<11} predicted={result['predicted_class']:<11} top scores={top}")
    print("\nFull result for the last flow:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
