"""Classical machine-learning models on bag-of-words and TF-IDF features, with tuning.

Every combination of model x feature type x n-gram setting is evaluated with the
same stratified 5-fold cross-validation as the LSTMs. Within each fold:

1. 10 % of the training part is held back as validation data (as for the LSTMs).
2. For every setting in the model's small search grid (see ``SEARCH_SPACE``), a
   fresh model is trained on the remaining 90 % and scored on the validation data.
3. The model with the highest validation accuracy is kept and evaluated once on
   the test fold.

The test fold is therefore never used to choose any setting.

Output
    results/metrics/classical.csv   (one row per model, feature setting and fold,
                                     incl. the chosen settings and the validation accuracy)
    models/classical/...            (only with --save-models)

Examples
    python scripts/train_classical.py
    python scripts/train_classical.py --models logreg nb --features tfidf
"""

import argparse
import itertools
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from twitter_sentiment.config import METRICS_DIR, MODELS_DIR, SEED
from twitter_sentiment.data import get_folds, load_dataset, split_validation
from twitter_sentiment.evaluation import fold_metrics, save_results, summarize
from twitter_sentiment.features import FEATURE_TYPES, NGRAM_SETTINGS, make_vectorizer
from twitter_sentiment.preprocessing import load_tokens

MODEL_NAMES = {
    "knn": "kNN",
    "logreg": "Logistic regression",
    "nb": "Naive Bayes",
    "tree": "Decision tree",
    "forest": "Random forest",
    "xgboost": "XGBoost",
}
FEATURE_NAMES = {"bow": "Bag of words", "tfidf": "TF-IDF"}
NGRAM_NAMES = {"unigram": "unigrams", "unigram+bigram": "unigrams + bigrams"}

# Small search grid per model. "vocabulary" is the number of most frequent words
# (and, with bigrams, additionally of word pairs) used as features. The tree-based
# models keep 5,000, because rare words are hardly ever used for a split and a
# larger vocabulary would mainly slow them down.
SEARCH_SPACE = {
    "knn": {"vocabulary": (5000, 10000, 20000), "n_neighbors": (3, 5, 11, 21, 35, 49)},
    "logreg": {"vocabulary": (5000, 10000, 20000), "C": (0.1, 0.3, 1.0, 3.0, 10.0)},
    "nb": {"vocabulary": (5000, 10000, 20000), "alpha": (0.3, 1.0, 3.0, 10.0)},
    "tree": {"vocabulary": (5000,), "min_samples_leaf": (1, 5, 20, 50)},
    "forest": {"vocabulary": (5000,), "min_samples_leaf": (1, 2, 5)},
    "xgboost": {"vocabulary": (5000,), "max_depth": (4, 6, 8)},
}

# XGBoost adds trees until the validation loss has not improved for this many rounds.
XGB_MAX_TREES = 500
XGB_EARLY_STOPPING = 20


def make_model(name, params):
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=params["n_neighbors"], n_jobs=-1)
    if name == "logreg":
        return LogisticRegression(C=params["C"], max_iter=2000)
    if name == "nb":
        return MultinomialNB(alpha=params["alpha"])
    if name == "tree":
        return DecisionTreeClassifier(
            criterion="entropy", min_samples_leaf=params["min_samples_leaf"], random_state=SEED
        )
    if name == "forest":
        return RandomForestClassifier(
            n_estimators=100, min_samples_leaf=params["min_samples_leaf"], n_jobs=-1, random_state=SEED
        )
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=XGB_MAX_TREES,
            max_depth=params["max_depth"],
            early_stopping_rounds=XGB_EARLY_STOPPING,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=SEED,
        )
    raise ValueError(f"Unknown model: {name}")


def grid(model_name):
    space = SEARCH_SPACE[model_name]
    return [dict(zip(space, values)) for values in itertools.product(*space.values())]


def describe(params):
    return ", ".join(f"{key}={value:g}" if isinstance(value, float) else f"{key}={value}"
                     for key, value in params.items())


class FeatureCache:
    """Fits each vectoriser once per fold and vocabulary size and reuses the matrices."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.cache = {}

    def get(self, feature_type, ngrams, vocabulary, fold, fit_idx, val_idx, test_idx):
        key = (feature_type, ngrams, vocabulary, fold)
        if key not in self.cache:
            vectorizer = make_vectorizer(feature_type, ngrams, vocabulary)
            x_fit = vectorizer.fit_transform(list(self.tokens[fit_idx]))
            x_val = vectorizer.transform(list(self.tokens[val_idx]))
            x_test = vectorizer.transform(list(self.tokens[test_idx]))
            self.cache[key] = (vectorizer, x_fit, x_val, x_test)
        return self.cache[key]

    def clear(self):
        self.cache = {}


def tune_knn(features, fit_idx, val_idx, labels):
    """Validation accuracy of every k for every vocabulary.

    The neighbours are searched only once per vocabulary (for the largest k); the
    votes for all smaller k are read off the same, distance-ordered neighbour list.
    """
    space = SEARCH_SPACE["knn"]
    largest_k = max(space["n_neighbors"])
    y_fit, y_val = labels[fit_idx], labels[val_idx]
    scores = []
    for vocabulary in space["vocabulary"]:
        _, x_fit, x_val, _ = features(vocabulary)
        searcher = KNeighborsClassifier(n_neighbors=largest_k, n_jobs=-1).fit(x_fit, y_fit)
        neighbours = searcher.kneighbors(x_val, return_distance=False)
        for k in space["n_neighbors"]:
            # Majority vote of the k nearest neighbours (k is odd, so there are no ties).
            predictions = (y_fit[neighbours[:, :k]].mean(axis=1) > 0.5).astype(int)
            scores.append(({"vocabulary": vocabulary, "n_neighbors": k}, accuracy_score(y_val, predictions)))
    params, val_accuracy = max(scores, key=lambda item: item[1])
    _, x_fit, _, _ = features(params["vocabulary"])
    model = make_model("knn", params).fit(x_fit, y_fit)
    return model, params, val_accuracy


def tune(model_name, features, fit_idx, val_idx, labels):
    """Train one model per grid setting and return the one with the best validation accuracy."""
    if model_name == "knn":
        return tune_knn(features, fit_idx, val_idx, labels)

    y_fit, y_val = labels[fit_idx], labels[val_idx]
    best = None
    for params in grid(model_name):
        _, x_fit, x_val, _ = features(params["vocabulary"])
        model = make_model(model_name, params)
        if model_name == "xgboost":
            model.fit(x_fit, y_fit, eval_set=[(x_val, y_val)], verbose=False)
            params = {**params, "n_trees": model.best_iteration + 1}
        else:
            model.fit(x_fit, y_fit)
        val_accuracy = accuracy_score(y_val, predict(model, x_val))
        if best is None or val_accuracy > best[2]:
            best = (model, params, val_accuracy)
    return best


def predict(model, x):
    if hasattr(model, "best_iteration"):
        # XGBoost: use only the trees up to the best validation round.
        return model.predict(x, iteration_range=(0, model.best_iteration + 1))
    return model.predict(x)


def remove_outdated_results(path):
    """Drop results from the earlier version without tuning, so the two are never mixed."""
    if not path.exists():
        return
    old = pd.read_csv(path)
    if "val_accuracy" not in old.columns:
        path.unlink()
        print(f"Removed {path.name} from the earlier version without tuning.")
        return
    keep = old[old["model"].isin(MODEL_NAMES.values())]
    if len(keep) < len(old):
        keep.to_csv(path, index=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_NAMES), default=list(MODEL_NAMES))
    parser.add_argument("--features", nargs="+", choices=FEATURE_TYPES, default=list(FEATURE_TYPES))
    parser.add_argument("--ngrams", nargs="+", choices=NGRAM_SETTINGS, default=list(NGRAM_SETTINGS))
    parser.add_argument("--save-models", action="store_true", help="store the selected model of every fold")
    return parser.parse_args()


def main():
    args = parse_args()
    out_path = METRICS_DIR / "classical.csv"
    remove_outdated_results(out_path)

    df = load_dataset()
    tokens = np.array(load_tokens(df), dtype=object)
    labels = df["sentiment"].to_numpy()
    folds = get_folds(labels)
    splits = [(*split_validation(train_idx, labels), test_idx) for train_idx, test_idx in folds]
    cache = FeatureCache(tokens)

    results = None
    for feature_type in args.features:
        for ngrams in args.ngrams:
            feature_label = f"{FEATURE_NAMES[feature_type]}, {NGRAM_NAMES[ngrams]}"
            for model_name in args.models:
                rows = []
                for fold, (fit_idx, val_idx, test_idx) in enumerate(splits, start=1):
                    start = time.time()

                    def features(vocabulary):
                        return cache.get(feature_type, ngrams, vocabulary, fold, fit_idx, val_idx, test_idx)

                    model, params, val_accuracy = tune(model_name, features, fit_idx, val_idx, labels)
                    vectorizer, _, _, x_test = features(params["vocabulary"])
                    metrics = fold_metrics(labels[test_idx], predict(model, x_test))
                    rows.append(
                        {
                            "approach": "Classical ML",
                            "model": MODEL_NAMES[model_name],
                            "features": feature_label,
                            "fold": fold,
                            **metrics,
                            "val_accuracy": val_accuracy,
                            "params": describe(params),
                        }
                    )
                    print(
                        f"{MODEL_NAMES[model_name]:<20} | {feature_label:<32} | fold {fold} | "
                        f"validation {val_accuracy:.4f} | test {metrics['accuracy']:.4f} | "
                        f"{describe(params)} | {time.time() - start:.0f}s",
                        flush=True,
                    )
                    if args.save_models:
                        out_dir = MODELS_DIR / "classical"
                        out_dir.mkdir(parents=True, exist_ok=True)
                        pipeline = Pipeline([("features", vectorizer), ("model", model)])
                        joblib.dump(pipeline, out_dir / f"{model_name}_{feature_type}_{ngrams}_fold{fold}.joblib")

                # Save after every model so that finished results are kept if a later run is interrupted.
                results = save_results(rows, out_path)
            cache.clear()

    if results is not None:
        print("\nMean over folds:")
        columns = ["model", "features", "val_accuracy_mean", "accuracy_mean", "accuracy_std"]
        print(summarize(results)[columns].to_string(index=False))


if __name__ == "__main__":
    main()
