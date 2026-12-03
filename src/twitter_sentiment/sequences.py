"""Turning token lists into padded number sequences, and training skip-gram word vectors.

Used by the LSTM models. Everything here is fitted on the training part of a fold only.
"""

from collections import Counter

import numpy as np

PAD_ID = 0
OOV_ID = 1  # words that are not in the vocabulary


def build_vocabulary(token_lists, vocab_size):
    """Map the ``vocab_size - 2`` most frequent words to the ids 2, 3, ...

    Id 0 is reserved for padding and id 1 for out-of-vocabulary words.
    """
    counts = Counter(word for tokens in token_lists for word in tokens)
    most_common = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[: vocab_size - 2]
    return {word: index for index, (word, _) in enumerate(most_common, start=2)}


def encode(token_lists, vocabulary, max_length):
    """Convert token lists into a ``(n_tweets, max_length)`` array of word ids.

    Sequences are cut after ``max_length`` words and padded with zeros at the end.
    A tweet without any words is encoded as a single out-of-vocabulary id, so that
    no sequence consists of padding only.
    """
    sequences = np.full((len(token_lists), max_length), PAD_ID, dtype=np.int32)
    for row, tokens in enumerate(token_lists):
        ids = [vocabulary.get(word, OOV_ID) for word in tokens][:max_length] or [OOV_ID]
        sequences[row, : len(ids)] = ids
    return sequences


def train_skipgram(
    sequences,
    vocab_size,
    dim=100,
    window=2,
    negatives=4,
    epochs=3,
    learning_rate=0.025,
    batch_size=8192,
    seed=42,
    verbose=True,
):
    """Learn word vectors with the skip-gram model (word2vec with negative sampling).

    For every word in a tweet, the model learns to tell the words that really appear
    within ``window`` positions around it apart from ``negatives`` randomly drawn words.
    Words that occur in similar contexts end up with similar vectors.

    ``sequences`` is the output of :func:`encode`. Padding and out-of-vocabulary ids
    are ignored. Returns an array of shape ``(vocab_size, dim)`` whose row ``i`` is the
    vector of the word with id ``i`` (rows 0 and 1 are zero).
    """
    rng = np.random.default_rng(seed)

    # 1) Positive pairs: (word, neighbouring word).
    targets, contexts = [], []
    for row in sequences:
        ids = row[row > OOV_ID]
        for i, target in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    targets.append(target)
                    contexts.append(ids[j])
    targets = np.asarray(targets, dtype=np.int64)
    contexts = np.asarray(contexts, dtype=np.int64)

    # 2) Negative words are drawn with probability proportional to frequency^0.75.
    frequencies = np.bincount(sequences[sequences > OOV_ID], minlength=vocab_size).astype(float)
    sampling_probs = frequencies**0.75
    sampling_probs /= sampling_probs.sum()

    word_vectors = (rng.random((vocab_size, dim)) - 0.5) / dim
    context_vectors = np.zeros((vocab_size, dim))
    n_pairs = len(targets)
    total_steps = epochs * int(np.ceil(n_pairs / batch_size))
    step = 0

    for epoch in range(epochs):
        order = rng.permutation(n_pairs)
        total_loss = 0.0
        for start in range(0, n_pairs, batch_size):
            batch = order[start : start + batch_size]
            lr = learning_rate * max(1e-4, 1 - step / total_steps)  # linearly decaying
            step += 1

            t = np.repeat(targets[batch], negatives + 1)
            c = np.empty((len(batch), negatives + 1), dtype=np.int64)
            c[:, 0] = contexts[batch]
            c[:, 1:] = rng.choice(vocab_size, size=(len(batch), negatives), p=sampling_probs)
            c = c.ravel()
            labels = np.zeros((len(batch), negatives + 1))
            labels[:, 0] = 1.0
            labels = labels.ravel()

            v, u = word_vectors[t], context_vectors[c]
            scores = 1.0 / (1.0 + np.exp(-np.clip((v * u).sum(axis=1), -10, 10)))
            total_loss -= np.sum(labels * np.log(scores + 1e-10) + (1 - labels) * np.log(1 - scores + 1e-10))

            gradient = (scores - labels)[:, None]
            np.add.at(word_vectors, t, -lr * gradient * u)
            np.add.at(context_vectors, c, -lr * gradient * v)

        if verbose:
            print(f"  skip-gram epoch {epoch + 1}/{epochs}: loss per pair {total_loss / n_pairs:.4f}")

    word_vectors[: OOV_ID + 1] = 0.0
    return word_vectors.astype(np.float32)
