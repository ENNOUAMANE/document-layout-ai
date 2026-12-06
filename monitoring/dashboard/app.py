import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = Path(os.getenv("LOG_DIR", ROOT / "logs" / "predictions"))


@st.cache_data(ttl=30)
def load_requests(log_dir: str) -> pd.DataFrame:
    rows = []
    for file in sorted(Path(log_dir).glob("*.jsonl")):
        with open(file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if not rows:
        return pd.DataFrame()
    df = pd.json_normalize(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["has_table"] = df["detections"].apply(
        lambda ds: any(d["cls"] == "Table" for d in ds)
    )
    return df.sort_values("timestamp")


st.set_page_config(page_title="Monitoring", layout="wide")
st.title("Document Layout AI: monitoring")

if st.sidebar.button("Refresh data"):
    st.cache_data.clear()

df = load_requests(str(LOG_DIR))
if df.empty:
    st.info("No logs yet. Send a request to /predict/content first.")
    st.stop()

st.header("Layer 1: Service health")
lat = df["timing_ms.total"].dropna()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Requests", len(df))
c2.metric("Latency p50", f"{lat.quantile(0.50):.0f} ms")
c3.metric("Latency p95", f"{lat.quantile(0.95):.0f} ms")
c4.metric("Latency p99", f"{lat.quantile(0.99):.0f} ms")

st.subheader("Latency over time (ms)")
st.line_chart(df.set_index("timestamp")["timing_ms.total"])

st.subheader("Latency by page type (ms)")
by_type = df.groupby("has_table")["timing_ms.total"].quantile([0.5, 0.95]).unstack()
by_type.columns = ["p50", "p95"]
by_type.index = by_type.index.map({True: "with table", False: "no table"})
st.dataframe(by_type.round(0))


# Layer 2 (pipeline performance)

st.header("Layer 2: Pipeline performance")

names = {
    "timing_ms.detection": "detection",
    "timing_ms.ocr": "ocr",
    "timing_ms.total": "total",
}

summary = df[list(names)].quantile([0.5, 0.95, 0.99]).T
summary.columns = ["p50", "p95", "p99"]
summary.index = [names[i] for i in summary.index]
st.subheader("Stage latency (ms)")
st.dataframe(summary.round(0))

st.subheader("Time per stage over time (ms)")
st.line_chart(
    df.set_index("timestamp")[["timing_ms.detection", "timing_ms.ocr"]].rename(columns=names)
)

df["ocr_share"] = df["timing_ms.ocr"] / df["timing_ms.total"]
st.subheader("OCR share of total time")
a, b = st.columns(2)
a.metric("All requests (median)", f"{df['ocr_share'].median():.0%}")
b.metric("Pages with tables (median)", f"{df.loc[df['has_table'], 'ocr_share'].median():.0%}")


# Layer 3 (model signals)

st.header("Layer 3: Model signals and data quality")

# one row per detected region
regions = df[["request_id", "timestamp", "detections"]].explode("detections")
regions = regions.dropna(subset=["detections"]).reset_index(drop=True)

st.subheader("Input data")
df["aspect_ratio"] = df["input.width"] / df["input.height"]
inp = df[["input.width", "input.height", "input.file_size_kb", "aspect_ratio"]]
inp.columns = ["width (px)", "height (px)", "file size (KB)", "aspect ratio"]
st.dataframe(inp.describe().loc[["min", "50%", "mean", "max"]].round(2))

st.subheader("Detector output")
a, b = st.columns(2)
a.metric("Detections per page (mean)", f"{df['num_detections'].mean():.1f}")
b.metric("Pages with zero detections", f"{(df['num_detections'] == 0).mean():.0%}")

if regions.empty:
    st.info("No detected regions yet.")
else:
    regions = pd.concat(
        [regions[["request_id", "timestamp"]],
         pd.json_normalize(regions["detections"].tolist())],
        axis=1,
    )

    c, d = st.columns(2)
    c.metric("Mean confidence", f"{regions['confidence'].mean():.2f}")
    d.metric("Detections below 0.5", f"{(regions['confidence'] < 0.5).mean():.0%}")

    st.subheader("Class mix (share of detections)")
    st.bar_chart(regions["cls"].value_counts(normalize=True))

    st.subheader("Confidence distribution")
    bins = pd.cut(regions["confidence"], bins=[i / 10 for i in range(11)], include_lowest=True)
    hist = bins.value_counts().sort_index()
    hist.index = hist.index.astype(str)
    st.bar_chart(hist)


#Layer 4: Measured quality

st.header("Layer 4: Measured quality")

BASELINE = ROOT / "monitoring" / "baseline" / "baseline.json"
if not BASELINE.exists():
    st.info("No baseline yet. Run monitoring/baseline/evaluate_detector.py.")
else:
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    det = base["detector"]
    st.caption(f"Baseline: model {base['model_version']}, {base['split']} split, created {base['created']}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("mAP50", f"{det['map50']:.3f}")
    c2.metric("mAP50-95", f"{det['map50_95']:.3f}")
    c3.metric("Precision", f"{det['precision']:.3f}")
    c4.metric("Recall", f"{det['recall']:.3f}")

    st.subheader("Per class (test set)")
    pc = pd.DataFrame(det["per_class"]).T
    pc.columns = ["precision", "recall", "AP50", "AP50-95"]
    st.dataframe(pc.round(3))
    st.bar_chart(pc["AP50-95"])

    st.info("Live quality from a labeled production sample will appear here once we add it.")