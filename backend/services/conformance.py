"""CICFlowMeter-V3 conformance checks for 77-feature flow vectors.

Each check is an identity or domain rule that holds on the CICIDS2017 rows S69 was trained on. The same
checks are run on (a) a sample of the training partition, to show the rule is real, and (b) flows from
LensNet's extractor (live or PCAP), to show the extractor reproduces it. A rule that holds on training
data but fails on extractor output marks a compatibility defect.

    .venv\\Scripts\\python.exe -m backend.services.conformance --train-sample 200000
    .venv\\Scripts\\python.exe -m backend.services.conformance --pcap data\\pcap\\capture.pcap

Only the train/validation partitions are ever read; the locked test partition is not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _close(a, b, rtol=1e-3):
    return np.isclose(a, b, rtol=rtol, atol=1e-6)


def checks(X: np.ndarray, names: list[str]) -> dict[str, dict]:
    """Return {rule: {"applicable": n, "passed": k, "rate": k/n}} for a (rows, 77) matrix."""
    X = np.asarray(X, dtype=np.float64)
    F = {n: X[:, i] for i, n in enumerate(names)}
    nf, nb = F["Total Fwd Packets"], F["Total Backward Packets"]
    n = nf + nb
    bf, bb = F["Total Length of Fwd Packets"], F["Total Length of Bwd Packets"]
    tot, dur = bf + bb, F["Flow Duration"]
    x0 = F["Packet Length Mean"] * (n + 1) - tot
    allr = np.ones(len(X), bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        rules = {
            "at least 2 packets per flow": (allr, n >= 2),
            "Fwd Packet Length Mean x Total Fwd Packets == Total Length of Fwd Packets": (nf > 0, _close(F["Fwd Packet Length Mean"] * nf, bf)),
            "first packet counted twice: Mean*(n+1)-total == AvgSize*n-total": (n > 0, np.abs(x0 - (F["Average Packet Size"] * n - tot)) <= np.maximum(0.01, 1e-3 * tot)),
            "duplicated first-packet length lies within [Fwd min, Fwd max]": (nf > 0, (x0 >= F["Fwd Packet Length Min"] - 0.5) & (x0 <= F["Fwd Packet Length Max"] + 0.5)),
            "Min Packet Length == min(Fwd min, Bwd min)": (nb > 0, _close(F["Min Packet Length"], np.minimum(F["Fwd Packet Length Min"], F["Bwd Packet Length Min"]))),
            "Max Packet Length == max(Fwd max, Bwd max)": (allr, _close(F["Max Packet Length"], np.maximum(F["Fwd Packet Length Max"], F["Bwd Packet Length Max"]))),
            "Packet Length Variance == Std^2": (allr, _close(F["Packet Length Variance"], F["Packet Length Std"] ** 2, 1e-2)),
            "Avg Fwd/Bwd Segment Size == Fwd/Bwd Packet Length Mean": (allr, _close(F["Avg Fwd Segment Size"], F["Fwd Packet Length Mean"]) & _close(F["Avg Bwd Segment Size"], F["Bwd Packet Length Mean"])),
            "Down/Up Ratio == floor(bwd/fwd)": (nf > 0, F["Down/Up Ratio"] == np.floor(nb / np.maximum(nf, 1))),
            "Subflow features == flow totals": (allr, (F["Subflow Fwd Packets"] == nf) & (F["Subflow Bwd Packets"] == nb) & (F["Subflow Fwd Bytes"] == bf) & (F["Subflow Bwd Bytes"] == bb)),
            "Flow Packets/s == packets / duration": (dur > 0, _close(F["Flow Packets/s"], n / dur * 1e6)),
            "Fwd Packets/s == fwd packets / duration": (dur > 0, _close(F["Fwd Packets/s"], nf / dur * 1e6)),
            "Flow duration <= 120 s": (allr, dur <= 120e6),
            "Init_Win_bytes_backward == -1 without backward packets": (nb == 0, F["Init_Win_bytes_backward"] == -1),
            "Backward length stats are 0 without backward packets": (nb == 0, (F["Bwd Packet Length Max"] == 0) & (F["Bwd Packet Length Mean"] == 0)),
            "TCP-flag features are 0/1": (allr, np.all(np.isin(np.stack([F[f] for f in (
                "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
                "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Fwd PSH Flags", "Fwd URG Flags")]), (0, 1)), axis=0)),
            "Flag duplicates: Fwd PSH==SYN, Fwd URG==CWE, RST==ECE": (allr, (F["Fwd PSH Flags"] == F["SYN Flag Count"]) & (F["Fwd URG Flags"] == F["CWE Flag Count"]) & (F["RST Flag Count"] == F["ECE Flag Count"])),
            "Bwd PSH/URG Flags are 0": (allr, (F["Bwd PSH Flags"] == 0) & (F["Bwd URG Flags"] == 0)),
            "Active and Idle are 0 for flows shorter than 5 s": (dur < 5e6, (F["Active Mean"] == 0) & (F["Idle Mean"] == 0)),
            "Idle periods are >= 5 s": (F["Idle Min"] > 0, F["Idle Min"] >= 5e6),
            "Fwd Header Length >= Total Fwd Packets x min_seg_size_forward": (nf > 0, F["Fwd Header Length"] >= nf * F["min_seg_size_forward"]),
            "Header bytes per packet are a multiple of 4 (never UDP's 8-byte header only)": (nf > 0, (F["min_seg_size_forward"] % 4 == 0) & (F["min_seg_size_forward"] != 8)),
        }
    out = {}
    for name, (app, ok) in rules.items():
        a = int(app.sum())
        p = int((ok & app).sum())
        out[name] = {"applicable": a, "passed": p, "rate": (p / a) if a else None}
    return out


def _print(title: str, res: dict) -> None:
    print(f"\n{title}")
    for k, v in res.items():
        r = "n/a" if v["rate"] is None else f"{v['rate']:.4f}"
        print(f"  {r:>7}  ({v['passed']}/{v['applicable']})  {k}")


def main() -> None:
    from ml.inference.predictor import load_active_predictor
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sample", type=int, default=0)
    ap.add_argument("--pcap", type=Path)
    ap.add_argument("--json", type=Path, help="write results to this file")
    a = ap.parse_args()
    names = list(load_active_predictor().preprocessor.input_features)
    report = {}
    if a.train_sample:
        from ml.data_access import load_partition
        X, _ = load_partition("train")
        idx = np.random.default_rng(0).choice(len(X), min(a.train_sample, len(X)), replace=False)
        report["train_sample"] = checks(np.asarray(X[idx]), names)
        _print(f"CICIDS2017 train partition sample ({len(idx)} rows)", report["train_sample"])
    if a.pcap:
        from backend.services.pcap_flows import flow_vector, iter_flows
        flows = [f for f in iter_flows(a.pcap) if f.complete]
        X = np.array([flow_vector(f, names) for f in flows]) if flows else np.zeros((0, len(names)))
        report["pcap"] = {"file": a.pcap.name, "complete_flows": len(flows), "checks": checks(X, names)}
        _print(f"LensNet extractor on {a.pcap.name} ({len(flows)} flows with >= 2 packets)", report["pcap"]["checks"])
    if a.json:
        a.json.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
