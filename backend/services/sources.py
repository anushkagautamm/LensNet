"""Replay sources for the demo.

1. **Recorded flow replay** (reliable): real CICIDS2017 flow records, already in CICFlowMeter's
   77-feature format, replayed in capture order. Only rows that are *not* in the locked test
   partition are used:
   - the validation partition (``val``; never used to train S69);
   - real rows set aside before the split: quarantined physically-impossible rows (these are the
     genuine ``invalid`` cases) and the out-of-scope Infiltration/Heartbleed rows.
   Set-aside rows are included only when they fall inside the validation time window of the same
   capture file, so the replay stays a faithful slice of that day.
2. **PCAP replay**: a saved ``.pcap``/``.pcapng`` file in ``data/pcap/`` -> flows -> features
   (``pcap_flows``). Nothing is captured live.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from ml.config import CLASS_ORDER, PROCESSED_DIR, PROJECT_ROOT
from ml.data_access import DEFAULT_DATASET, load_partition, load_partition_rows

PCAP_DIR = PROJECT_ROOT / "data" / "pcap"


@dataclass
class Batch:
    X: np.ndarray            # (n, 77) raw feature vectors, model input order
    meta: list[dict]         # per-flow metadata (provenance, lab label, 5-tuple for PCAP)


class RecordedFlows:
    """All replayable recorded rows, grouped by capture file, in capture order."""

    def __init__(self, dataset: str = DEFAULT_DATASET):
        X, y = load_partition("val")
        rows = load_partition_rows("val", columns=["source_file", "source_row", "raw_label"])
        parts = [pd.DataFrame({"source_file": rows["source_file"], "source_row": rows["source_row"],
                               "raw_label": rows["raw_label"], "lab_class": [CLASS_ORDER[int(k)] for k in y],
                               "origin": "validation", "i": np.arange(len(y))})]
        mats = [np.asarray(X, dtype=np.float64)]
        d = PROCESSED_DIR / dataset
        window = parts[0].groupby("source_file")["source_row"].agg(["min", "max"])
        offset = len(y)
        for npz, csv, origin in (("quarantine_invalid_values.npz", "quarantine_invalid_values.csv", "set-aside: invalid values"),
                                 ("excluded_labels.npz", "excluded_labels.csv", "set-aside: out-of-scope class")):
            with np.load(d / npz, allow_pickle=False) as z:
                Xs = np.asarray(z["X"], dtype=np.float64)
            r = pd.read_csv(d / csv, usecols=["source_file", "source_row", "raw_label", "class"])
            lo = r["source_file"].map(window["min"])
            hi = r["source_file"].map(window["max"])
            keep = ((r["source_row"] >= lo) & (r["source_row"] <= hi)).to_numpy()
            r = r[keep].reset_index(drop=True)
            lab = r["class"].where(r["class"] != "EXCLUDED", "Out of scope (" + r["raw_label"] + ")")
            parts.append(pd.DataFrame({"source_file": r["source_file"], "source_row": r["source_row"],
                                       "raw_label": r["raw_label"], "lab_class": lab, "origin": origin,
                                       "i": offset + np.arange(len(r))}))
            mats.append(Xs[keep])
            offset += len(r)
        self.rows = pd.concat(parts, ignore_index=True).sort_values(["source_file", "source_row"], kind="mergesort")
        self.X = np.vstack(mats)
        self.files = sorted(self.rows["source_file"].unique())

    def catalogue(self) -> list[dict]:
        out = []
        for f, g in self.rows.groupby("source_file"):
            vc = g["lab_class"].value_counts()
            firsts = g[g["lab_class"] != "Benign"].groupby("lab_class")["source_row"].min()
            out.append({"id": f"recorded:{f}", "kind": "recorded", "name": f.replace(".pcap_ISCX.csv", ""),
                        "flows": int(len(g)), "lab_classes": {str(k): int(v) for k, v in vc.items()},
                        "invalid_rows": int((g["origin"] == "set-aside: invalid values").sum()),
                        "first_row": int(g["source_row"].min()),
                        "jump_points": {str(k): int(v) for k, v in firsts.sort_values().items()}})
        return out

    def batches(self, source_file: str, batch_size: int, start_row: int = 0) -> Iterator[Batch]:
        g = self.rows[self.rows["source_file"] == source_file]
        if start_row:
            g = g[g["source_row"] >= start_row]
        idx = g["i"].to_numpy()
        recs = g[["source_file", "source_row", "raw_label", "lab_class", "origin"]].to_dict("records")
        for s in range(0, len(idx), batch_size):
            X = self.X[idx[s:s + batch_size]]
            yield Batch(X, [
                {"provenance": "recorded", "source_file": r["source_file"], "source_row": int(r["source_row"]),
                 "dport": int(x[0]), "lab_label": r["raw_label"], "lab_class": r["lab_class"], "origin": r["origin"]}
                for r, x in zip(recs[s:s + batch_size], X)])

    def count(self, source_file: str, start_row: int = 0) -> int:
        m = self.rows["source_file"] == source_file
        if start_row:
            m &= self.rows["source_row"] >= start_row
        return int(m.sum())


def pcap_catalogue(pcap_dir: Path = PCAP_DIR) -> list[dict]:
    if not pcap_dir.exists():
        return []
    files = sorted(p for p in pcap_dir.iterdir() if p.suffix.lower() in (".pcap", ".pcapng", ".cap"))
    return [{"id": f"pcap:{p.name}", "kind": "pcap", "name": p.name, "bytes": p.stat().st_size} for p in files]


def pcap_batches(path: Path, feature_order: list[str], batch_size: int, progress: dict) -> Iterator[Batch]:
    from backend.services.pcap_flows import flow_vector, iter_flows
    rows, meta = [], []
    for fl in iter_flows(path, progress):
        rows.append(flow_vector(fl, feature_order))
        meta.append({"provenance": "pcap", "source_file": path.name, **fl.meta(),
                     "lab_label": None, "lab_class": None, "origin": "pcap (features approximate CICFlowMeter)"})
        if len(rows) >= batch_size:
            yield Batch(np.asarray(rows, dtype=np.float64), meta)
            rows, meta = [], []
    if rows:
        yield Batch(np.asarray(rows, dtype=np.float64), meta)
