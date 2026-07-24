import os
import csv
from datetime import datetime 


def log_experiment(run_name: str, model_variant: str, epochs: int, notes: str, metrics, class_names: dict, log_path: str) -> dict:
    """Append one row to experiment_log.csv with this run's config and val metrics.
    Creates the file with a header on first use."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    per_class = {}
    for i, v in enumerate(metrics.box.ap50):
        per_class[f"map50_{class_names[i]}"] = round(float(v), 4)
    for i, v in enumerate(metrics.box.maps):
        per_class[f"map50_95_{class_names[i]}"] = round(float(v), 4)
 
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": run_name,
        "model": model_variant,
        "epochs": epochs,
        "notes": notes,
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "mean_precision": round(float(metrics.box.mp), 4),
        "mean_recall": round(float(metrics.box.mr), 4),
        **per_class,
    }
 
    file_exists = os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
 
    print(f"logged run '{run_name}' -> {log_path}")
    for k, v in row.items():
        print(f"  {k}: {v}")
 
    return row