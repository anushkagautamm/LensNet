"""Inference: load saved LensNet artefacts and classify flow feature vectors.

This package never imports ``ml.training`` and never trains anything.
"""

from ml.inference.predictor import LensNetPredictor, load_active_predictor

__all__ = ["LensNetPredictor", "load_active_predictor"]
