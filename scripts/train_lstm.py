"""LSTM and bidirectional LSTM models with two kinds of word vectors.

* "Skip-gram embeddings (frozen)": word vectors are first learned with a skip-gram
  model on the training tweets and then kept fixed while the LSTM is trained.
* "Trainable embedding layer": the word vectors start random and are learned
  together with the LSTM.

Same stratified 5-fold cross-validation as the other scripts. In every fold the
vocabulary, the skip-gram vectors and a fresh LSTM are fitted on the training part
only; 10 % of it is held back for early stopping. The test fold is used only for
the final evaluation.

Output
    results/metrics/lstm.csv
    models/lstm/...          (only with --save-models)

Examples
    python scripts/train_lstm.py
    python scripts/train_lstm.py --embeddings skipgram --architectures lstm
"""

import argparse
import time

import numpy as np

from twitter_sentiment.config import METRICS_DIR, MODELS_DIR, SEED
from twitter_sentiment.data import get_folds, load_dataset, split_validation
from twitter_sentiment.evaluation import fold_metrics, save_results, summarize
from twitter_sentiment.preprocessing import load_tokens
from twitter_sentiment.sequences import build_vocabulary, encode, train_skipgram

VOCAB_SIZE = 5000
MAX_LENGTH = 50
EMBEDDING_DIM = 100
LSTM_UNITS = 100
MAX_EPOCHS = 20
BATCH_SIZE = 128

EMBEDDING_NAMES = {"skipgram": "Skip-gram embeddings (frozen)", "trainable": "Trainable embedding layer"}
ARCHITECTURE_NAMES = {"lstm": "LSTM", "bilstm": "Bidirectional LSTM"}


def build_model(bidirectional, embedding_matrix=None):
    from tensorflow import keras

    if embedding_matrix is None:
        embedding = keras.layers.Embedding(VOCAB_SIZE, EMBEDDING_DIM, mask_zero=True)
    else:
        embedding = keras.layers.Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIM,
            embeddings_initializer=keras.initializers.Constant(embedding_matrix),
            trainable=False,
            mask_zero=True,
        )
    lstm = keras.layers.LSTM(LSTM_UNITS)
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", nargs="+", choices=list(EMBEDDING_NAMES), default=list(EMBEDDING_NAMES))
    parser.add_argument("--architectures", nargs="+", choices=list(ARCHITECTURE_NAMES), default=list(ARCHITECTURE_NAMES))
    parser.add_argument("--save-models", action="store_true", help="store the trained model of every fold")
    return parser.parse_args()


def main():
    args = parse_args()
    from tensorflow import keras

    df = load_dataset()
    tokens = load_tokens(df)
    labels = df["sentiment"].to_numpy()
    folds = get_folds(labels)

    for fold, (train_idx, test_idx) in enumerate(folds, start=1):
        print(f"\n===== Fold {fold}/{len(folds)} =====")
        fit_idx, val_idx = split_validation(train_idx, labels)

        # Vocabulary and word vectors come from the training part of this fold only.
        vocabulary = build_vocabulary([tokens[i] for i in train_idx], VOCAB_SIZE)
        x_train = encode([tokens[i] for i in train_idx], vocabulary, MAX_LENGTH)
        x_fit = encode([tokens[i] for i in fit_idx], vocabulary, MAX_LENGTH)
        x_val = encode([tokens[i] for i in val_idx], vocabulary, MAX_LENGTH)
        x_test = encode([tokens[i] for i in test_idx], vocabulary, MAX_LENGTH)

        skipgram_vectors = None
        if "skipgram" in args.embeddings:
            print("Training skip-gram word vectors ...")
            skipgram_vectors = train_skipgram(x_train, VOCAB_SIZE, dim=EMBEDDING_DIM, seed=SEED + fold)

        rows = []
        for embedding in args.embeddings:
            for architecture in args.architectures:
                start = time.time()
                keras.utils.set_random_seed(SEED + fold)
                model = build_model(
                    bidirectional=(architecture == "bilstm"),
                    embedding_matrix=skipgram_vectors if embedding == "skipgram" else None,
                )
                early_stopping = keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=2, restore_best_weights=True
                )
                history = model.fit(
                    x_fit,
                    labels[fit_idx],
                    validation_data=(x_val, labels[val_idx]),
                    epochs=MAX_EPOCHS,
                    batch_size=BATCH_SIZE,
                    callbacks=[early_stopping],
                    verbose=2,
                )
                probabilities = model.predict(x_test, batch_size=1024, verbose=0).ravel()
                metrics = fold_metrics(labels[test_idx], (probabilities > 0.5).astype(int))
                rows.append(
                    {
                        "approach": "LSTM",
                        "model": ARCHITECTURE_NAMES[architecture],
                        "features": EMBEDDING_NAMES[embedding],
                        "fold": fold,
                        **metrics,
                        "epochs_trained": len(history.history["loss"]),
                    }
                )
                print(
                    f"{ARCHITECTURE_NAMES[architecture]} + {EMBEDDING_NAMES[embedding]} | fold {fold} | "
                    f"accuracy {metrics['accuracy']:.4f} | {time.time() - start:.0f}s"
                )
                if args.save_models:
                    out_dir = MODELS_DIR / "lstm"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    model.save(out_dir / f"{architecture}_{embedding}_fold{fold}.keras")
                keras.backend.clear_session()

        # Save after every fold so that finished folds are kept if the run is interrupted.
        results = save_results(rows, METRICS_DIR / "lstm.csv")

    print("\nMean over folds:")
    print(summarize(results)[["model", "features", "accuracy_mean", "accuracy_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
