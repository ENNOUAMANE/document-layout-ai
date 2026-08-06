import pandas as pd
import matplotlib.pyplot as plt


def plot_losses(csv_path):


    """
    Plot YOLO training and validation losses in a 2x2 grid.
    """
    df = pd.read_csv(csv_path)

    # Compute total losses
    df["train/total_loss"] = (
        df["train/box_loss"]
        + df["train/cls_loss"]
        + df["train/dfl_loss"]
    )

    df["val/total_loss"] = (
        df["val/box_loss"]
        + df["val/cls_loss"]
        + df["val/dfl_loss"]
    )

    loss_pairs = [
        ("train/box_loss", "val/box_loss", "Box Loss"),
        ("train/cls_loss", "val/cls_loss", "Classification Loss"),
        ("train/dfl_loss", "val/dfl_loss", "DFL Loss"),
        ("train/total_loss", "val/total_loss", "Total Loss"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    for ax, (train_col, val_col, title) in zip(axes, loss_pairs):

        ax.plot(
            df["epoch"],
            df[train_col],
            label="Train",
            linewidth=2,
        )

        ax.plot(
            df["epoch"],
            df[val_col],
            label="Validation",
            linewidth=2,
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.show()


def plot_metrics(csv_path):
    """
    Plot YOLO validation metrics in a 2x2 grid.

    Parameters
    ----------
    csv_path : str
        Path to the YOLO results.csv file.
    """
    df = pd.read_csv(csv_path)

    metrics = [
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall"),
        ("metrics/mAP50(B)", "mAP@50"),
        ("metrics/mAP50-95(B)", "mAP@50-95"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    for ax, (col, title) in zip(axes, metrics):

        ax.plot(
            df["epoch"],
            df[col],
            linewidth=2,
            label=title,
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_ylim(0, 1)      # Metrics are between 0 and 1
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.show()