import os
import csv
from datetime import datetime 


def log_experiment(run_name: str, model_variant: str, epochs: int, notes: str, metrics: list, class_names: dict, log_path: str) -> dict:
    """Append one row to experiment_log.csv with this run's config and val metrics.
    Creates the file with a header on first use."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    if len(metrics) != 2:
        raise ValueError("metrics must contain [train_metrics, val_metrics]")

 
    common = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_name": run_name,
            "model": model_variant,
            "epochs": epochs,
            "notes": notes,
        }
    rows = []

    for split, metric_obj in [("Train", metrics[0]), ("Val", metrics[1])]:

        per_class = {}

        for i, v in enumerate(metric_obj.box.ap50):
            per_class[f"map50_{class_names[i]}"] = round(float(v), 4)

        for i, v in enumerate(metric_obj.box.maps):
            per_class[f"map50_95_{class_names[i]}"] = round(float(v), 4)

        rows.append({
            **common,
            "split": split,
            "map50": round(float(metric_obj.box.map50), 4),
            "map50_95": round(float(metric_obj.box.map), 4),
            "mean_precision": round(float(metric_obj.box.mp), 4),
            "mean_recall": round(float(metric_obj.box.mr), 4),
            **per_class,
        })
 
 
    file_exists = os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if not file_exists:
            writer.writeheader()
        for row in rows:    
            writer.writerow(row)
 
    print(f"logged run '{run_name}' -> {log_path}")
    for row in rows:
        for k, v in row.items():
            print(f"  {k}: {v}")
 
    return rows




def log_experiment(
    run_name: str,
    model_variant: str,
    max_epochs: int,
    final_epoch: int,
    patience: int,
    notes: str,
    metrics: list,
    class_names: dict,
    log_path: str
) -> dict:
    """Append one row per split to experiment_log.csv.

    Stores both the maximum allowed epochs and the actual number
    of epochs completed before early stopping.
    """

    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    if len(metrics) != 2:
        raise ValueError("metrics must contain [train_metrics, val_metrics]")

    common = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": run_name,
        "model": model_variant,
        "max_epochs": max_epochs,
        "final_epoch": final_epoch,
        "patience": patience,
        "notes": notes,
    }

    rows = []

    for split, metric_obj in [
        ("Train", metrics[0]),
        ("Val", metrics[1])
    ]:

        per_class = {}

        for i, v in enumerate(metric_obj.box.ap50):
            per_class[f"map50_{class_names[i]}"] = round(float(v), 4)

        for i, v in enumerate(metric_obj.box.maps):
            per_class[f"map50_95_{class_names[i]}"] = round(float(v), 4)

        rows.append({
            **common,
            "split": split,
            "map50": round(float(metric_obj.box.map50), 4),
            "map50_95": round(float(metric_obj.box.map), 4),
            "mean_precision": round(float(metric_obj.box.mp), 4),
            "mean_recall": round(float(metric_obj.box.mr), 4),
            **per_class,
        })

    file_exists = os.path.exists(log_path)

    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        if not file_exists:
            writer.writeheader()

        for row in rows:
            writer.writerow(row)

    print(f"logged run '{run_name}' -> {log_path}")

    for row in rows:
        for k, v in row.items():
            print(f"  {k}: {v}")

    return rows