"""Collect the results of all training scripts into one table and two figures.

Reads whichever of results/metrics/{classical,lstm}.csv exist.

Output
    results/summary.md                        best setting per model, and all settings with
                                              mean ± standard deviation over the folds
    results/figures/accuracy_comparison.png   accuracy of every model
    results/figures/confusion_matrices.png    best model of each approach
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from twitter_sentiment.config import FIGURES_DIR, METRICS_DIR, RESULTS_DIR
from twitter_sentiment.evaluation import METRIC_COLUMNS, pooled_confusion_matrix, summarize

APPROACHES = ["Classical ML", "LSTM"]
COLORS = {"Classical ML": "#257de0", "LSTM": "#f47230"}
INK, INK_SECONDARY = "#191919", "#666666"


def load_results():
    frames = [pd.read_csv(METRICS_DIR / f"{name}.csv") for name in ("classical", "lstm")
              if (METRICS_DIR / f"{name}.csv").exists()]
    if not frames:
        raise SystemExit("No results found. Run the training scripts first.")
    results = pd.concat(frames, ignore_index=True)
    results["approach"] = pd.Categorical(results["approach"], categories=APPROACHES, ordered=True)
    return results.sort_values(["approach", "model", "features", "fold"])


def chosen_settings(results):
    """For every model and feature setting: the settings chosen by tuning, with how many folds chose them."""
    if "params" not in results.columns:
        return {}
    settings = {}
    for (model, features), group in results.dropna(subset=["params"]).groupby(["model", "features"]):
        counts = group["params"].value_counts()
        settings[(model, features)] = "; ".join(
            f"{params} ({count}×)" if len(counts) > 1 else params for params, count in counts.items()
        )
    return settings


def best_per_model(summary):
    """Best feature setting per model.

    For the tuned classical models it is chosen by the accuracy on the validation
    data, so the test folds are not used for this choice either. The LSTM variants
    are all listed.
    """
    parts = []
    for approach in APPROACHES:
        part = summary[summary["approach"] == approach]
        if part.empty:
            continue
        if approach == "Classical ML" and "val_accuracy_mean" in part and part["val_accuracy_mean"].notna().all():
            part = part.loc[part.groupby("model", observed=True)["val_accuracy_mean"].idxmax()]
        parts.append(part.sort_values("accuracy_mean", ascending=False))
    return pd.concat(parts)


def write_table(results, summary):
    def fmt(row, metric):
        mean = 100 * row[f"{metric}_mean"]
        if row["n_folds"] > 1:
            return f"{mean:.2f} ± {100 * row[f'{metric}_std']:.2f}"
        return f"{mean:.2f}"

    settings = chosen_settings(results)
    lines = [
        "### Best setting per model",
        "",
        "| Approach | Model | Features / input | Accuracy (%) | F1 (%) |",
        "|---|---|---|---|---|",
    ]
    for _, row in best_per_model(summary).iterrows():
        lines.append(f"| {row['approach']} | {row['model']} | {row['features']} | "
                     f"{fmt(row, 'accuracy')} | {fmt(row, 'f1')} |")
    lines += [
        "",
        "For the classical models, the feature setting is the one with the highest accuracy on the validation data; "
        "for the LSTMs, all kinds of word vectors are listed.",
        "",
    ]

    for approach in APPROACHES:
        part = summary[summary["approach"] == approach].sort_values("accuracy_mean", ascending=False)
        if part.empty:
            continue
        with_settings = any((row["model"], row["features"]) in settings for _, row in part.iterrows())
        header = "| Model | Features / input | Folds | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |"
        rule = "|---|---|---|---|---|---|---|"
        if with_settings:
            header += " Validation accuracy (%) | Chosen settings |"
            rule += "---|---|"
        lines += [f"### {approach}", "", header, rule]
        for _, row in part.iterrows():
            values = " | ".join(fmt(row, m) for m in METRIC_COLUMNS)
            line = f"| {row['model']} | {row['features']} | {row['n_folds']} | {values} |"
            if with_settings:
                chosen = settings.get((row["model"], row["features"]), "")
                line += f" {100 * row['val_accuracy_mean']:.2f} | {chosen} |"
            lines.append(line)
        lines.append("")
    lines.append("Mean ± standard deviation over the test folds. Precision, recall and F1 are macro averages over both classes.")
    if settings:
        lines.append("Chosen settings: the values selected on the validation data in each fold "
                     "(vocabulary = number of most frequent words, and of word pairs if used; "
                     "for the LSTMs, the number of words with their own id).")
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")


def plot_accuracy(summary):
    data = summary.sort_values(["approach", "accuracy_mean"], ascending=[False, True]).reset_index(drop=True)
    labels = [f"{m}  ·  {f}" for m, f in zip(data["model"], data["features"])]
    y = np.arange(len(data))

    fig, ax = plt.subplots(figsize=(10, 0.38 * len(data) + 1.5))
    for approach in APPROACHES:
        mask = (data["approach"] == approach).to_numpy()
        if not mask.any():
            continue
        ax.errorbar(
            100 * data.loc[mask, "accuracy_mean"],
            y[mask],
            xerr=100 * data.loc[mask, "accuracy_std"].fillna(0),
            fmt="o",
            markersize=8,
            color=COLORS[approach],
            ecolor=COLORS[approach],
            elinewidth=2,
            capsize=0,
            label=approach,
        )
    for yi, value in zip(y, data["accuracy_mean"]):
        ax.text(100 * value + 0.8, yi, f"{100 * value:.1f}", va="center", fontsize=9, color=INK)

    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.set_xlabel("Accuracy on the test folds (%), mean ± standard deviation", color=INK_SECONDARY)
    low = np.floor(100 * data["accuracy_mean"].min() / 5) * 5 - 5
    ax.set_xlim(low, 100)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="x", colors=INK_SECONDARY)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Accuracy of all models", loc="left", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "accuracy_comparison.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(results, summary):
    # Best model per approach among the settings listed in "Best setting per model".
    candidates = best_per_model(summary)
    best = [candidates[candidates["approach"] == a].nlargest(1, "accuracy_mean") for a in APPROACHES]
    best = [b.iloc[0] for b in best if not b.empty]

    fig, axes = plt.subplots(1, len(best), figsize=(4.6 * len(best), 4.4), squeeze=False)
    for ax, row in zip(axes[0], best):
        subset = results[(results["model"] == row["model"]) & (results["features"] == row["features"])]
        matrix = pooled_confusion_matrix(subset)
        shares = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]:,}\n({100 * shares[i, j]:.1f} %)", ha="center", va="center",
                        color="white" if shares[i, j] > 0.5 else INK, fontsize=10)
        ax.set_xticks([0, 1], ["negative", "positive"])
        ax.set_yticks([0, 1], ["negative", "positive"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{row['model']}\n{row['features']}", fontsize=10, color=INK)
    fig.suptitle("Best model per approach (all evaluated test folds combined)", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()
    summary = summarize(results)
    summary = summary[summary["n_folds"] > 0]
    write_table(results, summary)
    plot_accuracy(summary)
    plot_confusion_matrices(results, summary)
    print((RESULTS_DIR / "summary.md").read_text())


if __name__ == "__main__":
    main()
