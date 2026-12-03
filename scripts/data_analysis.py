"""Explore the dataset: class balance, most frequent words and tweet lengths.

Outputs
    results/figures/wordclouds.png
    results/figures/tweet_length_distribution.png
    results/metrics/dataset_stats.json
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import STOPWORDS, WordCloud

from twitter_sentiment.config import FIGURES_DIR, LABEL_NAMES, METRICS_DIR, SEED
from twitter_sentiment.data import load_dataset


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()

    # Class balance and tweet length (number of words separated by spaces).
    lengths = df["tweet"].str.split().str.len()
    stats = {
        "n_tweets": int(len(df)),
        "n_per_class": {LABEL_NAMES[k]: int(v) for k, v in df["sentiment"].value_counts().sort_index().items()},
        "n_empty_tweets": int((lengths == 0).sum()),
        "words_per_tweet": {
            "mean": round(float(lengths.mean()), 2),
            "median": float(lengths.median()),
            "min": int(lengths.min()),
            "max": int(lengths.max()),
        },
    }
    (METRICS_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    # Word clouds of the raw tweets, one per class.
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, (label, name) in zip(axes, LABEL_NAMES.items()):
        text = " ".join(df.loc[df["sentiment"] == label, "tweet"])
        cloud = WordCloud(
            width=1200,
            height=700,
            background_color="white",
            stopwords=STOPWORDS,
            random_state=SEED,
        ).generate(text)
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(f"{name.capitalize()} tweets", fontsize=16)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "wordclouds.png", dpi=150)
    plt.close(fig)

    # Histogram of tweet lengths.
    fig, ax = plt.subplots(figsize=(10, 5))
    bins = range(0, int(lengths.max()) + 2)
    ax.hist(lengths, bins=bins, color="#257de0", edgecolor="white", linewidth=1)
    ax.set_xlabel("Number of words")
    ax.set_ylabel("Number of tweets")
    ax.set_title("Tweet length distribution")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "tweet_length_distribution.png", dpi=150)
    plt.close(fig)

    print(f"Figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
