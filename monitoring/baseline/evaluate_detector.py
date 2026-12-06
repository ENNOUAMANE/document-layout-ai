import argparse
import json
from datetime import date
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models" / "model_v_1" / "best.pt"
OUT = Path(__file__).resolve().parent / "baseline.json"
SPLIT = "test"  # the baseline is only ever computed on the test set


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="path to the dataset data.yaml")
    p.add_argument("--weights", default=str(WEIGHTS))
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    cfg = yaml.safe_load(open(a.data, encoding="utf-8"))
    if cfg.get(SPLIT) in (None, cfg.get("train")):
        raise SystemExit("'test' is missing in data.yaml or points to the train folder. Stopping.")

    model = YOLO(a.weights)
    m = model.val(data=a.data, split=SPLIT, imgsz=640, device=a.device, plots=False)

    per_class = {}
    for i, cid in enumerate(m.box.ap_class_index):
        pr, rc, ap50, ap = m.box.class_result(i)
        per_class[m.names[int(cid)]] = {
            "precision": round(float(pr), 4),
            "recall": round(float(rc), 4),
            "ap50": round(float(ap50), 4),
            "ap50_95": round(float(ap), 4),
        }

    baseline = {
        "model_version": Path(a.weights).parent.name,
        "created": date.today().isoformat(),
        "split": SPLIT,
        "data": a.data,
        "detector": {
            "map50": round(float(m.box.map50), 4),
            "map50_95": round(float(m.box.map), 4),
            "precision": round(float(m.box.mp), 4),
            "recall": round(float(m.box.mr), 4),
            "per_class": per_class,
        },
    }

    OUT.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    print(f"Saved baseline to {OUT}")
    print(json.dumps(baseline["detector"], indent=2))


if __name__ == "__main__":
    main()