#!/usr/bin/env python3
"""
View MLflow Experiment Results

Displays all your experiment runs in a formatted table.

Usage:
    python view_results_fixed.py
    python view_results_fixed.py --db-path C:\content\mlflow.db
"""
import os
import mlflow
import pandas as pd
from mlflow import MlflowClient
import argparse
from pathlib import Path


def view_results(db_path: str):
    """
    Display experiment results in a table.
    
    Args:
        db_path: Path to MLflow database
    """
    
    # Normalize path for MLflow
    db_path = db_path.replace("\\", "/")
    
    # Configure MLflow
    tracking_uri = f"sqlite:///{db_path}"
    mlflow.set_tracking_uri(tracking_uri)
    
    print("\n" + "=" * 120)
    print("MLflow Experiment Results")
    print("=" * 120)
    print(f"✓ Database: {db_path}")
    print(f"✓ Tracking URI: {tracking_uri}")
    
    try:
        client = MlflowClient()
        
        # Get experiment
        experiment = client.get_experiment_by_name("document-layout-dataset-size")
        
        if experiment is None:
            print("\n❌ Experiment 'document-layout-dataset-size' not found")
            print("\nAvailable experiments:")
            for exp in mlflow.search_experiments():
                print(f"  - {exp.name}")
            return
        
        # Get all runs
        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        
        print(f"✓ Experiment: {experiment.name}")
        print(f"✓ Found {len(runs)} runs\n")
        
        if not runs:
            print("No runs found.")
            return
        
        # Extract data
        data = []
        for run in runs:
            row = {
                "Run Name": run.data.tags.get("mlflow.runName", "N/A"),
                "Data Fraction": run.data.params.get("data_fraction", "N/A"),
                "# Images": run.data.params.get("dataset_images", "N/A"),
                "Final Epoch": run.data.metrics.get("final_epoch", "N/A"),
                "Train mAP50": round(run.data.metrics.get("train_map50", 0), 4),
                "Train mAP50-95": round(run.data.metrics.get("train_map50_95", 0), 4),
                "Val mAP50": round(run.data.metrics.get("val_map50", 0), 4),
                "Val mAP50-95": round(run.data.metrics.get("val_map50_95", 0), 4),
                "Val Precision": round(run.data.metrics.get("val_precision", 0), 4),
                "Val Recall": round(run.data.metrics.get("val_recall", 0), 4),
            }
            data.append(row)
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Sort by data fraction
        try:
            df["Data Fraction"] = pd.to_numeric(df["Data Fraction"], errors="coerce")
            df = df.sort_values("Data Fraction", ascending=True)
        except:
            pass
        
        # Display
        print(df.to_string(index=False))
        
        print("\n" + "=" * 120)
        print("ANALYSIS")
        print("=" * 120)
        
        # Best model
        val_map50 = pd.to_numeric(df["Val mAP50"], errors="coerce")
        if val_map50.notna().any():
            best_idx = val_map50.idxmax()
            print(f"\n✓ Best Val mAP50:")
            print(f"  Run: {df.iloc[best_idx]['Run Name']}")
            print(f"  mAP50: {df.iloc[best_idx]['Val mAP50']}")
            print(f"  mAP50-95: {df.iloc[best_idx]['Val mAP50-95']}")
        
        # Overfitting analysis
        print(f"\n✓ Overfitting Analysis (Train mAP50 - Val mAP50):")
        for idx, row in df.iterrows():
            train = pd.to_numeric(row["Train mAP50"], errors="coerce")
            val = pd.to_numeric(row["Val mAP50"], errors="coerce")
            if pd.notna(train) and pd.notna(val):
                gap = train - val
                severity = "🔴 High" if gap > 0.15 else "🟡 Moderate" if gap > 0.05 else "🟢 Low"
                print(f"  {row['Run Name']}: {gap:+.4f} {severity}")
        
        # Performance improvement
        try:
            first_val = pd.to_numeric(df["Val mAP50"], errors="coerce").iloc[0]
            last_val = pd.to_numeric(df["Val mAP50"], errors="coerce").iloc[-1]
            improvement = (last_val - first_val) / first_val * 100
            print(f"\n✓ Performance improvement (D1 → D4): {improvement:+.2f}%")
        except:
            pass
        
        print("\n" + "=" * 120 + "\n")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure:")
        print("  1. MLflow is installed: pip install mlflow")
        print(f"  2. Database path is correct: {db_path}")
        print("  3. Training script has run successfully")


def main():
    """Main entry point."""
    
    parser = argparse.ArgumentParser(
        description="View MLflow experiment results"
    )

    parser.add_argument(
        "--db-path",
        type=str,
        default=os.path.expanduser("~/mlflow_data/mlflow.db"),
        help="Path to MLflow database"
)
    
    args = parser.parse_args()
    
    view_results(args.db_path)


if __name__ == "__main__":
    main()