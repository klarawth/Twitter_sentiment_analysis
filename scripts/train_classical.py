"""Classical machine-learning models on bag-of-words and TF-IDF features.

Every combination of model x feature type x n-gram setting is evaluated with the
same stratified 5-fold cross-validation. For each fold a fresh model is trained on
the training part and evaluated on the held-out test part.

Output
    results/metrics/classical.csv   (one row per model, feature setting and fold)
    models/classical/...            (only with --save-models)

Examples
    python scripts/train_classical.py
    python scripts/train_classical.py --models logreg nb --features tfidf
"""

import argparse
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from twitter_sentiment.config import METRICS_DIR, MODELS_DIR, SEED
from twitter_sentiment.data import get_folds, load_dataset
from twitter_sentiment.evaluation import fold_metrics, save_results, summarize
from twitter_sentiment.features import FEATURE_TYPES, NGRAM_SETTINGS, make_vectorizer
from twitter_sentiment.preprocessing import load_tokens

MODEL_NAMES = {
    "knn": "kNN (k=3)",
    "logreg": "Logistic regression",
    "nb": "Naive Bayes",
    "tree": "Decision tree",
    "forest": "Random forest",
    "xgboost": "XGBoost",
}
FEATURE_NAMES = {"bow": "Bag of words", "tfidf": "TF-IDF"}
NGRAM_NAMES = {"unigram": "unigrams", "unigram+bigram": "unigrams + bigrams"}


def make_model(name):
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=3, n_jobs=-1)
    if name == "logreg":
        return LogisticRegression(max_iter=1000)
    if name == "nb":
        return MultinomialNB()
    if name == "tree":
        return DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    if name == "forest":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED)
    raise ValueError(f"Unknown model: {name}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_NAMES), default=list(MODEL_NAMES))
    parser.add_argument("--features", nargs="+", choices=FEATURE_TYPES, default=list(FEATURE_TYPES))
    parser.add_argument("--ngrams", nargs="+", choices=NGRAM_SETTINGS, default=list(NGRAM_SETTINGS))
    parser.add_argument(
        "--max-features",
        type=int,
        default=5000,
        help="number of most frequent words (and, if used, word pairs) kept as features",
    )
    parser.add_argument("--save-models", action="store_true", help="store the trained model of every fold")
    return parser.parse_args()


def main():
    args = parse_args()
    df = load_dataset()
    tokens = np.array(load_tokens(df), dtype=object)
    labels = df["sentiment"].to_numpy()
    folds = get_folds(labels)

    rows = []
    for feature_type in args.features:
        for ngrams in args.ngrams:
            feature_label = f"{FEATURE_NAMES[feature_type]}, {NGRAM_NAMES[ngrams]}"
            for model_name in args.models:
                for fold, (train_idx, test_idx) in enumerate(folds, start=1):
                    start = time.time()
                    pipeline = Pipeline(
                        [
                            ("features", make_vectorizer(feature_type, ngrams, args.max_features)),
                            ("model", make_model(model_name)),
                        ]
                    )
                    pipeline.fit(list(tokens[train_idx]), labels[train_idx])
                    predictions = pipeline.predict(list(tokens[test_idx]))
                    metrics = fold_metrics(labels[test_idx], predictions)
                    rows.append(
                        {
                            "approach": "Classical ML",
                            "model": MODEL_NAMES[model_name],
                            "features": feature_label,
                            "fold": fold,
                            **metrics,
                        }
                    )
                    print(
                        f"{MODEL_NAMES[model_name]:<20} | {feature_label:<32} | fold {fold} | "
                        f"accuracy {metrics['accuracy']:.4f} | {time.time() - start:.0f}s"
                    )
                    if args.save_models:
                        out_dir = MODELS_DIR / "classical"
                        out_dir.mkdir(parents=True, exist_ok=True)
                        joblib.dump(pipeline, out_dir / f"{model_name}_{feature_type}_{ngrams}_fold{fold}.joblib")

                # Save after every model so that finished results are kept if a later run is interrupted.
                results = save_results(rows, METRICS_DIR / "classical.csv")
                rows = []

    print("\nMean over folds:")
    print(summarize(results)[["model", "features", "accuracy_mean", "accuracy_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
