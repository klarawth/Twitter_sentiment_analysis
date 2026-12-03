"""Metrics that every training script records, and helpers to store them."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1"]


def fold_metrics(y_true, y_pred):
    """Accuracy, macro-averaged precision/recall/F1 and the confusion-matrix counts."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_results(rows, path):
    """Write the per-fold results to a CSV file.

    Rows of models that were run again replace their old rows; results of other
    models already in the file are kept.
    """
    new = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        keys = ["approach", "model", "features", "fold"]
        merged = old.merge(new[keys].drop_duplicates(), on=keys, how="left", indicator=True)
        old = old[(merged["_merge"] == "left_only").to_numpy()]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def summarize(results):
    """Mean and standard deviation of each metric over the folds, per model."""
    group = ["approach", "model", "features"]
    extra = {}
    if "val_accuracy" in results.columns:
        # Accuracy on the validation data that was used to choose the settings (tuned models only).
        extra["val_accuracy_mean"] = ("val_accuracy", "mean")
    summary = results.groupby(group, sort=False, observed=True).agg(
        n_folds=("fold", "nunique"),
        **{f"{m}_mean": (m, "mean") for m in METRIC_COLUMNS},
        **{f"{m}_std": (m, "std") for m in METRIC_COLUMNS},
        **extra,
    )
    return summary.reset_index()


def pooled_confusion_matrix(results):
    """Sum the confusion-matrix counts of all folds into one 2x2 matrix."""
    counts = results[["tn", "fp", "fn", "tp"]].sum()
    return np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
