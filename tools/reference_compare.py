"""Compare LensNet's extractor with the Python ``cicflowmeter`` package on the identical PCAP file.

    .venv\\Scripts\\python.exe -m tools.reference_compare data\\pcap\\some.pcap [--json out.json]

The reference runs in its own environment (``.venv-ref``, ``pip install cicflowmeter==0.5.0``) so the
project environment is untouched. Its definitions are *not* those of the CICFlowMeter-V3 output in
CICIDS2017 for several features (it uses whole-frame packet lengths and IP-header bytes, counts flags,
keeps the first window). The comparison therefore reports two groups:

* shared definitions (counts, durations, inter-arrival times, rates): both tools should agree exactly;
* known definitional differences: reported, and both tools are additionally checked against the
  CICIDS2017 conformance rules (``backend.services.conformance``) to show which one matches S69's
  training data.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF_PY = ROOT / ".venv-ref" / "Scripts" / "python.exe"

MAP = {  # S69 input feature -> reference column
    "Destination Port": "dst_port", "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts", "Total Backward Packets": "tot_bwd_pkts",
    "Total Length of Fwd Packets": "totlen_fwd_pkts", "Total Length of Bwd Packets": "totlen_bwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max", "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean", "Fwd Packet Length Std": "fwd_pkt_len_std",
    "Bwd Packet Length Max": "bwd_pkt_len_max", "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Bwd Packet Length Mean": "bwd_pkt_len_mean", "Bwd Packet Length Std": "bwd_pkt_len_std",
    "Flow Bytes/s": "flow_byts_s", "Flow Packets/s": "flow_pkts_s",
    "Flow IAT Mean": "flow_iat_mean", "Flow IAT Std": "flow_iat_std", "Flow IAT Max": "flow_iat_max",
    "Flow IAT Min": "flow_iat_min", "Fwd IAT Total": "fwd_iat_tot", "Fwd IAT Mean": "fwd_iat_mean",
    "Fwd IAT Std": "fwd_iat_std", "Fwd IAT Max": "fwd_iat_max", "Fwd IAT Min": "fwd_iat_min",
    "Bwd IAT Total": "bwd_iat_tot", "Bwd IAT Mean": "bwd_iat_mean", "Bwd IAT Std": "bwd_iat_std",
    "Bwd IAT Max": "bwd_iat_max", "Bwd IAT Min": "bwd_iat_min",
    "Fwd PSH Flags": "fwd_psh_flags", "Bwd PSH Flags": "bwd_psh_flags", "Fwd URG Flags": "fwd_urg_flags",
    "Bwd URG Flags": "bwd_urg_flags", "Fwd Header Length": "fwd_header_len", "Bwd Header Length": "bwd_header_len",
    "Fwd Packets/s": "fwd_pkts_s", "Bwd Packets/s": "bwd_pkts_s", "Min Packet Length": "pkt_len_min",
    "Max Packet Length": "pkt_len_max", "Packet Length Mean": "pkt_len_mean", "Packet Length Std": "pkt_len_std",
    "Packet Length Variance": "pkt_len_var", "FIN Flag Count": "fin_flag_cnt", "SYN Flag Count": "syn_flag_cnt",
    "RST Flag Count": "rst_flag_cnt", "PSH Flag Count": "psh_flag_cnt", "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt", "CWE Flag Count": "cwr_flag_count", "ECE Flag Count": "ece_flag_cnt",
    "Down/Up Ratio": "down_up_ratio", "Average Packet Size": "pkt_size_avg",
    "Avg Fwd Segment Size": "fwd_seg_size_avg", "Avg Bwd Segment Size": "bwd_seg_size_avg",
    "Fwd Avg Bytes/Bulk": "fwd_byts_b_avg", "Fwd Avg Packets/Bulk": "fwd_pkts_b_avg",
    "Fwd Avg Bulk Rate": "fwd_blk_rate_avg", "Bwd Avg Bytes/Bulk": "bwd_byts_b_avg",
    "Bwd Avg Packets/Bulk": "bwd_pkts_b_avg", "Bwd Avg Bulk Rate": "bwd_blk_rate_avg",
    "Subflow Fwd Packets": "subflow_fwd_pkts", "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Subflow Bwd Packets": "subflow_bwd_pkts", "Subflow Bwd Bytes": "subflow_bwd_byts",
    "Init_Win_bytes_forward": "init_fwd_win_byts", "Init_Win_bytes_backward": "init_bwd_win_byts",
    "act_data_pkt_fwd": "fwd_act_data_pkts", "min_seg_size_forward": "fwd_seg_size_min",
    "Active Mean": "active_mean", "Active Std": "active_std", "Active Max": "active_max", "Active Min": "active_min",
    "Idle Mean": "idle_mean", "Idle Std": "idle_std", "Idle Max": "idle_max", "Idle Min": "idle_min",
}
# Features whose definition is the same in both tools once the reference's time unit (seconds) is
# converted to CICFlowMeter's microseconds, and which the reference's duplicated first packet cannot change.
SHARED = ["Destination Port", "Flow Duration", "Total Backward Packets", "Flow IAT Max",
          "Fwd IAT Total", "Fwd IAT Max", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max",
          "Bwd IAT Min", "Bwd Packets/s", "Idle Mean", "Idle Std", "Idle Max", "Idle Min"]
TIME_US = {"Flow Duration", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total",
           "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
           "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Active Mean", "Active Std", "Active Max", "Active Min",
           "Idle Mean", "Idle Std", "Idle Max", "Idle Min"}
REFERENCE_DEFECTS = [
    "times in seconds (CICIDS2017: microseconds; training Flow Duration reaches 119,999,928)",
    "first packet added twice to every statistic incl. packet counts (CICIDS2017: only to flow-level length stats)",
    "packet length = whole frame incl. headers (CICIDS2017: payload; Fwd Packet Length Min is 0 in 52% of rows)",
    "header length = IP header (CICIDS2017: TCP header, 20/32 bytes)",
    "flags counted per packet; first non-zero window kept; no FIN flow split; 240 s idle expiry",
    "population standard deviation (CICIDS2017: sample std, 100% of 2-packet flows)",
    "activity clock starts at time 0, adding a spurious idle period at the start of a flow",
]


def run_reference(pcap: Path) -> pd.DataFrame:
    if not REF_PY.exists():
        raise SystemExit("reference environment missing: create .venv-ref and pip install cicflowmeter==0.5.0")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "ref.csv"
        # The package's CLI (0.5.0) passes its arguments to create_sniffer in the wrong positions and its
        # offline sniffer needs a libpcap provider for its BPF filter; feed its FlowSession directly instead.
        code = ("from scapy.utils import PcapReader\n"
                "from cicflowmeter.flow_session import FlowSession\n"
                f"s = FlowSession(output_mode='csv', output={str(out)!r})\n"
                f"for pkt in PcapReader({str(pcap)!r}):\n"
                "    s.process(pkt)\n"
                "s.flush_flows()\n")
        subprocess.run([str(REF_PY), "-I", "-c", code], check=True, capture_output=True, timeout=600)
        return pd.read_csv(out) if out.exists() and out.stat().st_size else pd.DataFrame()


def compare(pcap: Path, names: list[str]) -> dict:
    from backend.services.conformance import checks
    from backend.services.pcap_flows import flow_vector, iter_flows

    ours = [f for f in iter_flows(pcap) if f.complete]
    ref = run_reference(pcap)
    ref = ref[(ref["tot_fwd_pkts"] + ref["tot_bwd_pkts"]) >= 2].reset_index(drop=True) if len(ref) else ref
    # match flows by (5-tuple as first seen, order of start)
    bucket = defaultdict(list)
    for i, r in ref.iterrows():
        bucket[(str(r["src_ip"]), int(r["src_port"]), str(r["dst_ip"]), int(r["dst_port"]), int(r["protocol"]))].append(i)
    pairs = []
    for f in ours:
        key = (f.src, f.sport, f.dst, f.dport, f.proto)
        if bucket.get(key):
            pairs.append((f, bucket[key].pop(0)))
    res = {"pcap": pcap.name, "lensnet_flows": len(ours), "reference_flows": int(len(ref)), "matched": len(pairs),
           "reference_defects_vs_cicids2017": REFERENCE_DEFECTS, "per_feature": {}}
    if pairs:
        A = np.array([flow_vector(f, names) for f, _ in pairs], dtype=float)
        B = np.array([[float(ref.loc[i, MAP[n]]) * (1e6 if n in TIME_US else 1) if MAP[n] in ref.columns else np.nan
                       for n in names] for _, i in pairs])
        for j, n in enumerate(names):
            a, b = A[:, j], B[:, j]
            eq = np.isclose(a, b, rtol=1e-6, atol=1.0 if n in TIME_US else 1e-6) | (np.isinf(a) & np.isinf(b))
            res["per_feature"][n] = {"group": "shared definition" if n in SHARED else "definition differs",
                                     "agreement": float(eq.mean())}
        res["conformance_lensnet"] = checks(A, names)
        Bc = np.nan_to_num(B, nan=0.0)
        res["conformance_reference"] = checks(Bc, names)
    return res


def main() -> None:
    from ml.inference.predictor import load_active_predictor
    ap = argparse.ArgumentParser()
    ap.add_argument("pcap", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    names = list(load_active_predictor().preprocessor.input_features)
    r = compare(a.pcap, names)
    print(f"{r['pcap']}: LensNet {r['lensnet_flows']} flows (>=2 packets), reference {r['reference_flows']}, matched {r['matched']}")
    if r["per_feature"]:
        sh = [v["agreement"] for v in r["per_feature"].values() if v["group"] == "shared definition"]
        print(f"shared-definition features: mean agreement {np.mean(sh):.4f}, minimum {np.min(sh):.4f}")
        for n, v in r["per_feature"].items():
            if v["group"] == "shared definition" and v["agreement"] < 1:
                print(f"   shared but differs: {n} {v['agreement']:.3f}")
        lr, rr = r["conformance_lensnet"], r["conformance_reference"]
        okl = sum(1 for v in lr.values() if v["rate"] in (None, 1.0))
        okr = sum(1 for v in rr.values() if v["rate"] in (None, 1.0))
        print(f"CICIDS2017 conformance rules fully satisfied: LensNet {okl}/{len(lr)}, reference {okr}/{len(rr)}")
        for k in rr:
            if rr[k]["rate"] not in (None, 1.0):
                print(f"   reference violates: {k} ({rr[k]['rate']:.3f})")
            if lr[k]["rate"] not in (None, 1.0):
                print(f"   LensNet violates:   {k} ({lr[k]['rate']:.3f})")
    if a.json:
        a.json.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
