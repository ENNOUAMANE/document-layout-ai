import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import torch
import ultralytics
import yaml
from ultralytics import YOLO, settings


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    os.environ.get("PROJECT_DIR", Path(__file__).resolve().parents[1])
).resolve()

MODEL_VERSION = "v_1"  # Increment deliberately: v1 -> v2 -> v3
MODEL_ARCHITECTURE = "YOLOv8n"
MODEL_WEIGHTS = "yolov8n.pt"
SEED = 42

DATA_YAML = PROJECT_DIR / "datasets" / "yolo.yaml"
DVC_FILE = PROJECT_DIR / "datasets" / "doclaynet.dvc"
ROOT_REQUIREMENTS = PROJECT_DIR / "requirements.txt"
MLFLOW_DB = PROJECT_DIR / "mlflow_experiments.db"

EXPERIMENT_NAME = "first_model_to_deploy"
RUNS_ROOT = PROJECT_DIR / "runs" / "final_training"

PRETRAINED_DIR = PROJECT_DIR / "models" / "pretrained"
DEPLOY_DIR = PROJECT_DIR / "models" / f"model_{MODEL_VERSION}"

TRAIN_ARGS = {
    "epochs": 30,
    "patience": 10,
    "imgsz": 640,
    "batch": 16,
    "freeze": 3,
    "weight_decay": 0.002,
    "mosaic": 0.5,
    "close_mosaic": 5,
    "translate": 0.2,
    "scale": 0.5,
    "fliplr": 0.0,
    "flipud": 0.0,
    "degrees": 0.0,
    "save": True,
    "plots": True,
    "deterministic": True,
    "verbose": True,
}

# We manage MLflow logging explicitly in this script.
settings.update({"mlflow": False})


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def sha256_file(path: Path) -> str:
    """Return the SHA256 fingerprint of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=4, default=str),
        encoding="utf-8",
    )


def write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False)


def copy_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Required file not found: {source}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def run_git_command(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def get_git_info() -> dict:
    """Capture the repository state at the start of this run."""
    try:
        return {
            "git_commit": run_git_command("rev-parse", "HEAD"),
            "git_branch": run_git_command("branch", "--show-current"),
            "git_dirty": bool(run_git_command("status", "--porcelain")),
            "git_status": run_git_command("status", "--short"),
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {
            "git_commit": "unknown",
            "git_branch": "unknown",
            "git_dirty": True,
            "git_status": "Git information unavailable",
        }


def save_code_snapshot(repro_dir: Path) -> None:
    """
    Save tracked changes relative to HEAD and a direct copy of train.py.
    The direct copy also preserves the script if it is untracked.
    """
    patch_path = repro_dir / "code_snapshot.patch"

    try:
        result = subprocess.run(
            ["git", "diff", "HEAD", "--binary"],
            cwd=PROJECT_DIR,
            capture_output=True,
            check=True,
        )
        patch_path.write_bytes(result.stdout)
    except (subprocess.CalledProcessError, FileNotFoundError):
        patch_path.write_text(
            "Git patch could not be generated.\n",
            encoding="utf-8",
        )

    script_path = Path(__file__).resolve()
    if script_path.is_file():
        copy_file(script_path, repro_dir / "train.py")


def get_dvc_info() -> dict:
    """Read the dataset version recorded in datasets/doclaynet.dvc."""
    if not DVC_FILE.exists():
        return {
            "dvc_available": False,
            "dvc_md5": "not_available",
            "dvc_dataset_path": "not_available",
            "dvc_size": 0,
            "dvc_files": 0,
        }

    with DVC_FILE.open("r", encoding="utf-8") as file:
        dvc_data = yaml.safe_load(file) or {}

    outputs = dvc_data.get("outs", [])
    if not outputs:
        return {
            "dvc_available": True,
            "dvc_md5": "unknown",
            "dvc_dataset_path": "unknown",
            "dvc_size": 0,
            "dvc_files": 0,
        }

    output = outputs[0]
    return {
        "dvc_available": True,
        "dvc_md5": output.get("md5", "unknown"),
        "dvc_dataset_path": output.get("path", "unknown"),
        "dvc_size": output.get("size", 0),
        "dvc_files": output.get("nfiles", 0),
    }


def get_environment_info() -> dict:
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "mlflow_version": mlflow.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "CPU"
        ),
    }


def configure_mlflow() -> None:
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.resolve()}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("MLflow tracking URI:", mlflow.get_tracking_uri())
    print("MLflow experiment:", EXPERIMENT_NAME)


def log_metrics(prefix: str, metrics) -> dict:
    values = {
        f"{prefix}_map50": float(metrics.box.map50),
        f"{prefix}_map50_95": float(metrics.box.map),
        f"{prefix}_precision": float(metrics.box.mp),
        f"{prefix}_recall": float(metrics.box.mr),
    }
    mlflow.log_metrics(values)
    return values


def create_run_directory() -> tuple[str, Path]:
    """Create a unique run folder, without overwriting an older run."""
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:8]
    run_name = f"run_{timestamp}_{short_id}"
    run_dir = RUNS_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_name, run_dir


def resolve_initial_weights(model: YOLO) -> Path:
    """Find the actual checkpoint loaded by Ultralytics."""
    checkpoint = getattr(model, "ckpt_path", None)

    if checkpoint:
        candidate = Path(checkpoint).expanduser()
        if candidate.is_file():
            return candidate.resolve()

    candidate = Path(MODEL_WEIGHTS).expanduser()
    if candidate.is_file():
        return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate the initial pretrained checkpoint. "
        "Check that Ultralytics downloaded the weights successfully."
    )


def prepare_pretrained_weights(source: Path) -> Path:
    """
    Keep a canonical copy in models/pretrained.
    Refuse to silently replace an existing file with different weights.
    """
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    destination = PRETRAINED_DIR / source.name

    if destination.exists():
        if sha256_file(destination) != sha256_file(source):
            raise FileExistsError(
                f"{destination} already exists but its SHA256 differs from "
                f"the loaded checkpoint. Rename/archive the old file or "
                f"deliberately replace it before starting this run."
            )
    else:
        copy_file(source, destination)

    return destination


def save_reproducibility_files(
    run_dir: Path,
    training_config: dict,
    environment: dict,
    git_info: dict,
    dvc_info: dict,
    initial_weights: Path,
) -> None:
    repro_dir = run_dir / "reproducibility"
    repro_dir.mkdir(parents=True, exist_ok=True)

    initial_dir = repro_dir / "initial_weights"
    copy_file(initial_weights, initial_dir / initial_weights.name)

    write_yaml(repro_dir / "training_config.yaml", training_config)

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")
    copy_file(DATA_YAML, repro_dir / "dataset.yaml")

    if DVC_FILE.exists():
        copy_file(DVC_FILE, repro_dir / "doclaynet.dvc")

    if ROOT_REQUIREMENTS.exists():
        copy_file(ROOT_REQUIREMENTS, repro_dir / "requirements.txt")
    else:
        # Fallback for environments where the repository has no requirements file.
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=True,
        )
        (repro_dir / "requirements.txt").write_text(
            result.stdout,
            encoding="utf-8",
        )

    write_json(repro_dir / "environment.json", environment)
    write_json(repro_dir / "git_info.json", git_info)
    write_json(repro_dir / "dataset_version.json", dvc_info)
    save_code_snapshot(repro_dir)


# ============================================================
# 3. MODEL METADATA
# ============================================================

def build_model_metadata(
    run_id: str,
    run_name: str,
    model_path: Path,
    dataset_config: dict,
    training_config: dict,
    environment: dict,
    git_info: dict,
    dvc_info: dict,
    metrics: dict,
) -> dict:
    return {
        "model_name": "document-layout-yolov8n",
        "model_version": MODEL_VERSION,
        "architecture": MODEL_ARCHITECTURE,
        "classes": dataset_config.get("names", {}),
        "weights": model_path.name,
        "weights_sha256": sha256_file(model_path),
        "mlflow_experiment": EXPERIMENT_NAME,
        "mlflow_run_id": run_id,
        "run_name": run_name,
        "git": git_info,
        "dataset": dvc_info,
        "training_config": training_config,
        "environment": environment,
        "evaluation_metrics": metrics,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


# ============================================================
# 4. MAIN TRAINING PIPELINE
# ============================================================

def main() -> None:
    configure_mlflow()

    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

    with DATA_YAML.open("r", encoding="utf-8") as file:
        dataset_config = yaml.safe_load(file) or {}

    # Protect an existing deployment version before spending time on training.
    if DEPLOY_DIR.exists():
        raise FileExistsError(
            f"{DEPLOY_DIR} already exists. To protect an existing deployment, "
            f"change MODEL_VERSION (for example v2) before starting this run."
        )

    run_name, run_dir = create_run_directory()

    training_dir = run_dir / "training"
    evaluation_dir = run_dir / "evaluation"
    run_model_dir = run_dir / "model"

    # Do not create training_dir here: Ultralytics must create the exact
    # "training" directory itself when exist_ok=False.
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    run_model_dir.mkdir(parents=True, exist_ok=True)

    git_info = get_git_info()
    dvc_info = get_dvc_info()
    environment = get_environment_info()

    started_at = datetime.now(timezone.utc)

    print("\nRun:", run_name)
    print("Run directory:", run_dir)
    print("Environment:", environment)
    print("Git:", git_info)
    print("DVC:", dvc_info)

    # Load the model before the run so we can capture the exact initial weights.
    model = YOLO(MODEL_WEIGHTS)
    initial_weights_source = resolve_initial_weights(model)
    canonical_pretrained = prepare_pretrained_weights(initial_weights_source)

    training_config = {
        "model_architecture": MODEL_ARCHITECTURE,
        "model_weights": canonical_pretrained.name,
        "initial_weights_sha256": sha256_file(canonical_pretrained),
        "model_version": MODEL_VERSION,
        "seed": SEED,
        "dataset_yaml": str(DATA_YAML.relative_to(PROJECT_DIR)),
        "training_arguments": TRAIN_ARGS,
    }

    save_reproducibility_files(
        run_dir=run_dir,
        training_config=training_config,
        environment=environment,
        git_info=git_info,
        dvc_info=dvc_info,
        initial_weights=canonical_pretrained,
    )

    all_metrics = {}
    run_status = "FAILED"
    mlflow_run_id = None
    best_path = training_dir / "weights" / "best.pt"
    last_path = training_dir / "weights" / "last.pt"

    try:
        with mlflow.start_run(run_name=run_name) as mlflow_run:
            mlflow_run_id = mlflow_run.info.run_id

            mlflow.set_tags({
                "experiment_type": "final_model_training",
                "model_version": MODEL_VERSION,
                "model_architecture": MODEL_ARCHITECTURE,
                "dataset": "DocLayNet",
                "run_name": run_name,
            })

            mlflow.log_params({
                "model_weights": canonical_pretrained.name,
                "model_version": MODEL_VERSION,
                "seed": SEED,
                "dataset_yaml_sha256": sha256_file(DATA_YAML),
                **TRAIN_ARGS,
            })

            mlflow.log_params({
                key: value
                for key, value in dvc_info.items()
                if isinstance(value, (str, int, float, bool))
            })
            mlflow.log_params({
                "git_commit": git_info["git_commit"],
                "git_branch": git_info["git_branch"],
                "git_dirty": git_info["git_dirty"],
                "python_version": environment["python_version"],
                "torch_version": environment["torch_version"],
                "ultralytics_version": environment["ultralytics_version"],
                "mlflow_version": environment["mlflow_version"],
            })

            mlflow.log_param(
                "initial_weights_sha256",
                sha256_file(canonical_pretrained),
            )

            # ------------------------------------------------
            # TRAINING
            # ------------------------------------------------
            print("\nStarting YOLO training...")

            model.train(
                data=str(DATA_YAML),
                project=str(run_dir),
                name="training",
                exist_ok=False,
                seed=SEED,
                **TRAIN_ARGS,
            )

            if not best_path.is_file():
                raise FileNotFoundError(
                    f"YOLO best checkpoint not found: {best_path}"
                )

            # ------------------------------------------------
            # EVALUATION: VALIDATION
            # ------------------------------------------------
            print("\nEvaluating validation split...")

            best_model = YOLO(str(best_path))

            val_metrics = best_model.val(
                data=str(DATA_YAML),
                split="val",
                plots=True,
                project=str(evaluation_dir),
                name="validation",
                exist_ok=True,
            )
            all_metrics.update(log_metrics("val", val_metrics))

            # ------------------------------------------------
            # EVALUATION: HELD-OUT TEST
            # ------------------------------------------------
            if "test" in dataset_config:
                print("\nEvaluating held-out test split...")

                test_metrics = best_model.val(
                    data=str(DATA_YAML),
                    split="test",
                    plots=True,
                    project=str(evaluation_dir),
                    name="test",
                    exist_ok=True,
                )
                all_metrics.update(log_metrics("test", test_metrics))
            else:
                print("\nNo 'test' split is defined in dataset YAML; skipping test.")

            # Number of completed epochs.
            results_csv = training_dir / "results.csv"
            if results_csv.is_file():
                import pandas as pd

                results = pd.read_csv(results_csv)
                mlflow.log_metric("epochs_completed", len(results))

            # ------------------------------------------------
            # RUN-SCOPED MODEL COPY
            # ------------------------------------------------
            run_best_path = run_model_dir / "best.pt"
            copy_file(best_path, run_best_path)

            run_model_metadata = build_model_metadata(
                run_id=mlflow_run_id,
                run_name=run_name,
                model_path=run_best_path,
                dataset_config=dataset_config,
                training_config=training_config,
                environment=environment,
                git_info=git_info,
                dvc_info=dvc_info,
                metrics=all_metrics,
            )
            write_json(run_model_dir / "metadata.json", run_model_metadata)

            # ------------------------------------------------
            # VERSIONED DEPLOYMENT MODEL
            # ------------------------------------------------
            # Never silently overwrite an existing model version.
            DEPLOY_DIR.mkdir(parents=True, exist_ok=False)
            deploy_model_path = DEPLOY_DIR / "best.pt"
            copy_file(best_path, deploy_model_path)

            deploy_metadata = build_model_metadata(
                run_id=mlflow_run_id,
                run_name=run_name,
                model_path=deploy_model_path,
                dataset_config=dataset_config,
                training_config=training_config,
                environment=environment,
                git_info=git_info,
                dvc_info=dvc_info,
                metrics=all_metrics,
            )
            write_json(DEPLOY_DIR / "metadata.json", deploy_metadata)

            # ------------------------------------------------
            # RUN METADATA
            # ------------------------------------------------
            finished_at = datetime.now(timezone.utc)
            run_metadata = {
                "run_name": run_name,
                "run_id": mlflow_run_id,
                "status": "FINISHED",
                "model_version": MODEL_VERSION,
                "started_at": started_at.isoformat(),
                "finished_at": finished_at.isoformat(),
                "duration_seconds": (finished_at - started_at).total_seconds(),
                "project_directory": str(PROJECT_DIR),
                "run_directory": str(run_dir),
                "training_config": training_config,
                "git": git_info,
                "dataset": dvc_info,
                "environment": environment,
                "metrics": all_metrics,
                "checkpoints": {
                    "best": str(best_path.relative_to(run_dir)),
                    "last": (
                        str(last_path.relative_to(run_dir))
                        if last_path.exists()
                        else None
                    ),
                    "run_model": str(run_best_path.relative_to(run_dir)),
                    "deployment_model": str(deploy_model_path),
                },
            }
            write_json(run_dir / "run_metadata.json", run_metadata)

            # ------------------------------------------------
            # MLFLOW ARTIFACTS
            # ------------------------------------------------
            # The complete self-contained run is stored in MLflow.
            mlflow.log_artifacts(str(run_dir), artifact_path="run")

            # Also log the versioned deployment model metadata and weights.
            mlflow.log_artifact(
                str(deploy_model_path),
                artifact_path="deployment",
            )
            mlflow.log_artifact(
                str(DEPLOY_DIR / "metadata.json"),
                artifact_path="deployment",
            )

            run_status = "FINISHED"

            print("\n" + "=" * 60)
            print("TRAINING COMPLETED")
            print("=" * 60)
            print("Run directory:", run_dir)
            print("MLflow Run ID:", mlflow_run_id)
            print("Run model:", run_best_path)
            print("Deployment model:", deploy_model_path)
            print("Validation mAP50:", all_metrics.get("val_map50"))
            print("Validation mAP50-95:", all_metrics.get("val_map50_95"))
            if "test_map50" in all_metrics:
                print("Test mAP50:", all_metrics["test_map50"])
                print("Test mAP50-95:", all_metrics["test_map50_95"])
            print("All run artifacts logged to MLflow.")

    except Exception as error:
        # Preserve a useful record even when training/evaluation fails.
        failure_metadata = {
            "run_name": run_name,
            "run_id": mlflow_run_id,
            "status": run_status,
            "started_at": started_at.isoformat(),
            "failed_at": datetime.now(timezone.utc).isoformat(),
            "error_type": type(error).__name__,
            "error": str(error),
            "git": git_info,
            "dataset": dvc_info,
            "environment": environment,
            "training_config": training_config,
        }
        write_json(run_dir / "run_metadata.json", failure_metadata)
        raise


if __name__ == "__main__":
    main()
