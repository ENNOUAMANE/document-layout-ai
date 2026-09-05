#!/usr/bin/env python3
"""
Create Test MLflow Database

Creates a sample MLflow database with experiment data
that mimics your document layout detection experiments.

Run this script, then use:
    python mlflow_ui_launcher.py --db-path ~/mlflow_data/mlflow.db
"""

import mlflow
import os

# ============================================================
# Setup
# ============================================================

db_dir = os.path.expanduser("~/mlflow_data")
os.makedirs(db_dir, exist_ok=True)

DB_PATH = f"{db_dir}/mlflow.db"
EXPERIMENT_NAME = "document-layout-dataset-size"

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")
mlflow.set_experiment(EXPERIMENT_NAME)

print("\n" + "=" * 70)
print("Creating Test MLflow Database")
print("=" * 70)
print(f"Database: {DB_PATH}\n")

# ============================================================
# Create 4 test runs (D1, D2, D3, D4)
# ============================================================

experiments_data = [
    {
        "name": "D1_25pct",
        "fraction": 0.25,
        "images": 749,
        "train_map50": 0.0242,
        "train_map50_95": 0.0078,
        "train_precision": 0.0559,
        "train_recall": 0.1532,
        "val_map50": 0.0317,
        "val_map50_95": 0.0109,
        "val_precision": 0.0798,
        "val_recall": 0.1709,
    },
    {
        "name": "D2_50pct",
        "fraction": 0.50,
        "images": 1499,
        "train_map50": 0.0856,
        "train_map50_95": 0.0391,
        "train_precision": 0.1260,
        "train_recall": 0.3930,
        "val_map50": 0.1363,
        "val_map50_95": 0.0674,
        "val_precision": 0.1650,
        "val_recall": 0.3890,
    },
    {
        "name": "D3_75pct",
        "fraction": 0.75,
        "images": 2249,
        "train_map50": 0.2793,
        "train_map50_95": 0.1459,
        "train_precision": 0.3230,
        "train_recall": 0.3880,
        "val_map50": 0.2438,
        "val_map50_95": 0.1190,
        "val_precision": 0.2810,
        "val_recall": 0.3740,
    },
    {
        "name": "D4_100pct",
        "fraction": 1.0,
        "images": 2999,
        "train_map50": 0.3879,
        "train_map50_95": 0.2231,
        "train_precision": 0.4150,
        "train_recall": 0.4120,
        "val_map50": 0.3683,
        "val_map50_95": 0.2162,
        "val_precision": 0.4310,
        "val_recall": 0.4320,
    },
]

# ============================================================
# Log each run
# ============================================================

for exp in experiments_data:
    
    with mlflow.start_run(run_name=exp["name"]):
        
        # Log parameters
        mlflow.log_params({
            "model_variant": "yolov8n",
            "data_fraction": str(exp["fraction"]),
            "dataset_images": str(exp["images"]),
            "seed": "42",
            "max_epochs": "1",
            "patience": "10",
            "imgsz": "640",
            "batch": "16",
            "freeze": "3",
            "weight_decay": "0.002",
            "mosaic": "0.5",
            "close_mosaic": "5",
            "translate": "0.2",
            "scale": "0.5",
            "fliplr": "0.0",
            "flipud": "0.0",
            "degrees": "0.0",
            "validation_set": "original_validation_set",
            "nested_subset": "True",
        })
        
        # Log metrics
        mlflow.log_metrics({
            "final_epoch": 1,
            "train_map50": exp["train_map50"],
            "train_map50_95": exp["train_map50_95"],
            "train_precision": exp["train_precision"],
            "train_recall": exp["train_recall"],
            "val_map50": exp["val_map50"],
            "val_map50_95": exp["val_map50_95"],
            "val_precision": exp["val_precision"],
            "val_recall": exp["val_recall"],
        })
        
        # Log tags
        mlflow.set_tag("experiment_type", "nested_dataset_size")
        mlflow.set_tag("description", "Dataset-size experiment using nested training subsets with a fixed validation set.")
        mlflow.set_tag("dataset_relationship", "D1 subset of D2 subset of D3 subset of D4")
        
        print(f"✓ Created run: {exp['name']}")
        print(f"  Fraction: {exp['fraction']} ({exp['images']} images)")
        print(f"  Val mAP50: {exp['val_map50']:.4f}")
        print()

# ============================================================
# Summary
# ============================================================

print("=" * 70)
print("✓ Database created successfully!")
print("=" * 70)
print(f"\nDatabase: {DB_PATH}")
print(f"Experiment: {EXPERIMENT_NAME}")
print(f"Runs: 4 (D1_25pct, D2_50pct, D3_75pct, D4_100pct)")
print(f"\nNext: Open MLflow UI with:")
print(f'  python mlflow_ui_launcher.py --db-path "{DB_PATH}"')
print("\n")