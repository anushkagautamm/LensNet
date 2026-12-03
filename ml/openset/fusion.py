"""S2-F fused confidence-and-distance open-set scoring (docs/S2F_FUSION_PROTOCOL.md §3).

Higher score = more unfamiliar. A high score is **not** evidence of an attack.

Every p-value here is a non-randomised, conservative split-conformal p-value (protocol §3.5):

    p(s) = (1 + #{reference scores >= s}) / (n + 1)

Reference scores equal to ``s`` count as ">=", and the "+1" is in both numerator and denominator.
Callers are responsible for passing a reference that holds known flows only and never contains
the scored flow itself (§3.5 points 2-3); the experiment script builds those index sets.
"""

from __future__ import annotations

import numpy as np

from ml.openset.scorers import conformal_pvalue_score, msp_score


def marginal_pvalue(scores: np.ndarray, ref_scores: np.ndarray) -> np.ndarray:
    """Marginal conformal p-value of each score against ``ref_scores`` (higher score = more unusual)."""
    return MarginalPValue(ref_scores).pvalue(scores)


class MarginalPValue:
    """Precomputed form of :func:`marginal_pvalue` (the reference is sorted once)."""

    def __init__(self, ref_scores: np.ndarray):
        ref = np.sort(np.asarray(ref_scores, dtype=np.float64).ravel())
        if len(ref) == 0:
            raise ValueError("empty calibration reference")
        if not np.all(np.isfinite(ref)):
            raise ValueError("non-finite calibration score")
        self.ref = ref

    def pvalue(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        n = len(self.ref)
        n_ge = n - np.searchsorted(self.ref, s, side="left")  # ties count as ">=" (conservative)
        return (1.0 + n_ge) / (n + 1.0)

    @property
    def nbytes(self) -> int:
        return int(self.ref.nbytes)


def merge_min(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """FUSE-MIN (Bonferroni): min(1, 2 * min(p1, p2)). Valid under any dependence."""
    return np.minimum(1.0, 2.0 * np.minimum(np.asarray(p1, float), np.asarray(p2, float)))


def merge_avg(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Ablation A1 FUSE-AVG: min(1, 2 * mean(p1, p2)). Valid under any dependence."""
    return np.minimum(1.0, np.asarray(p1, float) + np.asarray(p2, float))


def cp_pvalue(proba: np.ndarray, ref_proba: np.ndarray) -> np.ndarray:
    """The S2 CP comparator as a p-value (class-conditional by predicted class)."""
    return 1.0 - conformal_pvalue_score(proba, ref_proba)


def score_from_pvalue(p: np.ndarray) -> np.ndarray:
    """Open-set score = 1 - p (higher = more unfamiliar)."""
    return 1.0 - np.asarray(p, dtype=np.float64)


class FusedOpenSetScorer:
    """Deployment form of FUSE-MIN: MSP p-value and KNN10 distance p-value, merged by 2 * min.

    ``feature_space`` and ``knn`` are the fitted S2 objects (``FeatureSpace``, ``KNNScorer(10)``)
    built from the ``train`` neighbour reference. ``conf_ref`` / ``dist_ref`` are the raw MSP and
    KNN10 scores of the known calibration flows.
    """

    def __init__(self, feature_space, knn, conf_ref: np.ndarray, dist_ref: np.ndarray):
        self.feature_space = feature_space
        self.knn = knn
        self.p_conf = MarginalPValue(conf_ref)
        self.p_dist = MarginalPValue(dist_ref)

    def components(self, X_model: np.ndarray, proba: np.ndarray) -> dict[str, np.ndarray]:
        d = self.knn.score(self.feature_space.transform(X_model))
        pc, pd = self.p_conf.pvalue(msp_score(proba)), self.p_dist.pvalue(d)
        return {"distance": d, "p_conf": pc, "p_dist": pd, "p_fuse": merge_min(pc, pd)}

    def score(self, X_model: np.ndarray, proba: np.ndarray) -> np.ndarray:
        return score_from_pvalue(self.components(X_model, proba)["p_fuse"])

    @property
    def nbytes(self) -> int:
        """Memory added to S69: kNN reference (+ its squared norms) and the two calibration arrays."""
        ref = getattr(self.knn, "ref", None)
        sq = getattr(self.knn, "_ref_sq", None)
        fs = self.feature_space
        return int((ref.nbytes if ref is not None else 0) + (sq.nbytes if sq is not None else 0)
                   + self.p_conf.nbytes + self.p_dist.nbytes + fs.mean.nbytes + fs.sd.nbytes)
