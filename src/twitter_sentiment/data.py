"""Loading the dataset and creating the cross-validation folds."""

import html

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import DATA_PATH, N_FOLDS, SEED, VALIDATION_SIZE


def load_dataset(path=DATA_PATH):
    """Load the tweets as a DataFrame with the columns ``sentiment`` (0/1) and ``tweet``.

    HTML entities such as ``&quot;`` or ``&lt;3`` are decoded into the characters
    they stand for, so that e.g. the ``<3`` emoticon can be recognised later.
    """
    df = pd.read_csv(path, header=None, names=["sentiment", "tweet"])
    df["tweet"] = df["tweet"].fillna("").astype(str).map(html.unescape)
    df["sentiment"] = df["sentiment"].astype(int)
    return df


def get_folds(labels, n_folds=N_FOLDS, seed=SEED):
    """Return a list of ``(train_idx, test_idx)`` pairs for stratified k-fold CV.

    All approaches use exactly these folds, so their results are directly comparable.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(labels)), labels))


def split_validation(train_idx, labels, size=VALIDATION_SIZE, seed=SEED):
    """Split a training fold into a smaller training part and a validation part."""
    train_idx = np.asarray(train_idx)
    fit_idx, val_idx = train_test_split(
        train_idx,
        test_size=size,
        stratify=np.asarray(labels)[train_idx],
        random_state=seed,
    )
    return fit_idx, val_idx
