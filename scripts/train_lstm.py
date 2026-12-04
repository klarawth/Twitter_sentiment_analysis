"""LSTM models with four kinds of word vectors, with tuning.

* "Skip-gram embeddings (frozen)": word vectors are first learned with a skip-gram
  model on the training tweets of the fold and then kept fixed.
* "Trainable embedding layer": the word vectors start random and are learned
  together with the LSTM.
* "GloVe Twitter (frozen)": pre-trained GloVe vectors, learned by others on about
  2 billion tweets, kept fixed.
* "GloVe Twitter (fine-tuned)": the GloVe vectors are the starting point and are
  adjusted together with the LSTM.

Same stratified 5-fold cross-validation as the other scripts. Within each fold, 10 %
of the training part is held back as validation data. For every setting in
``SEARCH_SPACE`` a fresh LSTM is trained on the remaining 90 % (with early stopping on
the validation data); the setting with the highest validation accuracy is the one
reported for the test fold. The test fold is never used to choose anything.

Output
    results/metrics/lstm.csv
    models/lstm/...          (only with --save-models)

Examples
    python scripts/train_lstm.py --glove-path /path/to/glove.twitter.27B.zip
    python scripts/train_lstm.py --embeddings trainable glove_finetuned
    python scripts/train_lstm.py --architectures lstm bilstm
"""

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from twitter_sentiment.config import METRICS_DIR, MODELS_DIR, SEED
from twitter_sentiment.data import get_folds, load_dataset, split_validation
from twitter_sentiment.evaluation import fold_metrics, save_results, summarize
from twitter_sentiment.preprocessing import load_tokens
from twitter_sentiment.pretrained import glove_matrix, load_glove
from twitter_sentiment.sequences import build_vocabulary, encode, train_skipgram

MAX_LENGTH = 50
EMBEDDING_DIM = 100
LSTM_UNITS = 100
MAX_EPOCHS = 20
BATCH_SIZE = 128

# Small search grid: number of words with their own id, and the share of the input
# that is randomly switched off during training (dropout) to reduce memorising.
SEARCH_SPACE = {"vocabulary": (5000, 20000), "dropout": (0.0, 0.4)}

EMBEDDING_NAMES = {
    "skipgram": "Skip-gram embeddings (frozen)",
    "trainable": "Trainable embedding layer",
    "glove": "GloVe Twitter (frozen)",
    "glove_finetuned": "GloVe Twitter (fine-tuned)",
}
ARCHITECTURE_NAMES = {"lstm": "LSTM", "bilstm": "Bidirectional LSTM"}


def build_model(n_words, bidirectional, dropout, embedding_matrix=None, trainable=True):
    from tensorflow import keras

    if embedding_matrix is None:
        embedding = keras.layers.Embedding(n_words, EMBEDDING_DIM, mask_zero=True)
    else:
        embedding = keras.layers.Embedding(
            n_words,
            EMBEDDING_DIM,
            embeddings_initializer=keras.initializers.Constant(embedding_matrix),
            trainable=trainable,
            mask_zero=True,
        )
    lstm = keras.layers.LSTM(LSTM_UNITS, dropout=dropout)
    model = keras.Sequential(
        [
            keras.Input(shape=(MAX_LENGTH,), dtype="int32"),
            embedding,
            keras.layers.Bidirectional(lstm) if bidirectional else lstm,
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def grid():
    return [dict(zip(SEARCH_SPACE, values)) for values in itertools.product(*SEARCH_SPACE.values())]


def describe(params):
    return ", ".join(f"{key}={value:g}" if isinstance(value, float) else f"{key}={value}"
                     for key, value in params.items())


def remove_outdated_results(path):
    """Drop results from the earlier version without tuning, so the two are never mixed."""
    if path.exists() and "val_accuracy" not in pd.read_csv(path).columns:
        path.unlink()
        print(f"Removed {path.name} from the earlier version without tuning.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", nargs="+", choices=list(EMBEDDING_NAMES), default=list(EMBEDDING_NAMES))
    parser.add_argument("--architectures", nargs="+", choices=list(ARCHITECTURE_NAMES), default=["lstm"])
    parser.add_argument(
        "--glove-path",
        help="location of glove.twitter.27B.zip (or an extracted / converted GloVe Twitter file); "
        "only needed for the first run with GloVe, afterwards a small cache is used",
    )
    parser.add_argument("--save-models", action="store_true", help="store the selected model of every fold")
    return parser.parse_args()


def main():
    args = parse_args()
    from tensorflow import keras

    out_path = METRICS_DIR / "lstm.csv"
    remove_outdated_results(out_path)

    df = load_dataset()
    tokens = load_tokens(df)
    labels = df["sentiment"].to_numpy()
    folds = get_folds(labels)

    glove = None
    if any(e.startswith("glove") for e in args.embeddings):
        # Only the vectors of words that occur in our tweets are kept (no labels are used).
        glove = load_glove({word for tweet in tokens for word in tweet}, EMBEDDING_DIM, args.glove_path)

    results = None
    for fold, (train_idx, test_idx) in enumerate(folds, start=1):
        print(f"\n===== Fold {fold}/{len(folds)} =====")
        fit_idx, val_idx = split_validation(train_idx, labels)

        # Word ids and word vectors per vocabulary size, from the training part of this fold only.
        data = {}
        for vocab_size in SEARCH_SPACE["vocabulary"]:
            vocabulary = build_vocabulary([tokens[i] for i in train_idx], vocab_size)
            n_words = len(vocabulary) + 2
            entry = {
                "n_words": n_words,
                "fit": encode([tokens[i] for i in fit_idx], vocabulary, MAX_LENGTH),
                "val": encode([tokens[i] for i in val_idx], vocabulary, MAX_LENGTH),
                "test": encode([tokens[i] for i in test_idx], vocabulary, MAX_LENGTH),
            }
            if "skipgram" in args.embeddings:
                print(f"Training skip-gram word vectors (vocabulary {vocab_size}) ...")
                x_train = encode([tokens[i] for i in train_idx], vocabulary, MAX_LENGTH)
                entry["skipgram"] = train_skipgram(x_train, n_words, dim=EMBEDDING_DIM, seed=SEED + fold)
            if glove is not None:
                entry["glove"], coverage = glove_matrix(vocabulary, glove, EMBEDDING_DIM, seed=SEED + fold)
                print(f"GloVe knows {100 * coverage:.1f} % of the {len(vocabulary):,} vocabulary words")
            data[vocab_size] = entry

        rows = []
        for embedding in args.embeddings:
            for architecture in args.architectures:
                start = time.time()
                best = None
                for params in grid():
                    entry = data[params["vocabulary"]]
                    matrix = {"skipgram": entry.get("skipgram"), "glove": entry.get("glove"),
                              "glove_finetuned": entry.get("glove")}.get(embedding)
                    keras.utils.set_random_seed(SEED + fold)
                    model = build_model(
                        entry["n_words"],
                        bidirectional=(architecture == "bilstm"),
                        dropout=params["dropout"],
                        embedding_matrix=matrix,
                        trainable=embedding == "glove_finetuned",
                    )
                    early_stopping = keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=2, restore_best_weights=True
                    )
                    history = model.fit(
                        entry["fit"],
                        labels[fit_idx],
                        validation_data=(entry["val"], labels[val_idx]),
                        epochs=MAX_EPOCHS,
                        batch_size=BATCH_SIZE,
                        callbacks=[early_stopping],
                        verbose=0,
                    )
                    val_probabilities = model.predict(entry["val"], batch_size=1024, verbose=0).ravel()
                    val_accuracy = float(np.mean((val_probabilities > 0.5) == labels[val_idx]))
                    epochs = len(history.history["loss"])
                    print(
                        f"  {ARCHITECTURE_NAMES[architecture]} + {EMBEDDING_NAMES[embedding]} | "
                        f"{describe(params)} | validation {val_accuracy:.4f} | {epochs} epochs",
                        flush=True,
                    )
                    if best is None or val_accuracy > best["val_accuracy"]:
                        # Test predictions are stored for the current best setting only; they
                        # play no role in choosing it.
                        best = {
                            "params": params,
                            "val_accuracy": val_accuracy,
                            "epochs": epochs,
                            "test_probabilities": model.predict(entry["test"], batch_size=1024, verbose=0).ravel(),
                        }
                        if args.save_models:
                            out_dir = MODELS_DIR / "lstm"
                            out_dir.mkdir(parents=True, exist_ok=True)
                            model.save(out_dir / f"{architecture}_{embedding}_fold{fold}.keras")
                    keras.backend.clear_session()

                metrics = fold_metrics(labels[test_idx], (best["test_probabilities"] > 0.5).astype(int))
                rows.append(
                    {
                        "approach": "LSTM",
                        "model": ARCHITECTURE_NAMES[architecture],
                        "features": EMBEDDING_NAMES[embedding],
                        "fold": fold,
                        **metrics,
                        "epochs_trained": best["epochs"],
                        "val_accuracy": best["val_accuracy"],
                        "params": describe(best["params"]),
                    }
                )
                print(
                    f"{ARCHITECTURE_NAMES[architecture]} + {EMBEDDING_NAMES[embedding]} | fold {fold} | "
                    f"chosen {describe(best['params'])} | validation {best['val_accuracy']:.4f} | "
                    f"test {metrics['accuracy']:.4f} | {time.time() - start:.0f}s",
                    flush=True,
                )

        # Save after every fold so that finished folds are kept if the run is interrupted.
        results = save_results(rows, out_path)

    if results is not None:
        print("\nMean over folds:")
        columns = ["model", "features", "val_accuracy_mean", "accuracy_mean", "accuracy_std"]
        print(summarize(results)[columns].to_string(index=False))


if __name__ == "__main__":
    main()
