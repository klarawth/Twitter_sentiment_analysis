"""Bag-of-words and TF-IDF features for the classical models.

Both vectorisers work on the already preprocessed token lists. They are fitted on
the training fold only and then applied to the test fold.
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion

FEATURE_TYPES = ("bow", "tfidf")
NGRAM_SETTINGS = ("unigram", "unigram+bigram")


def unigrams(tokens):
    return list(tokens)


def bigrams(tokens):
    return [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


def _vectorizer(feature_type, analyzer, max_features):
    if feature_type == "bow":
        # Binary bag of words: 1 if the word (pair) occurs in the tweet, else 0.
        return CountVectorizer(analyzer=analyzer, binary=True, max_features=max_features)
    if feature_type == "tfidf":
        return TfidfVectorizer(analyzer=analyzer, max_features=max_features)
    raise ValueError(f"Unknown feature type: {feature_type}")


def make_vectorizer(feature_type, ngrams, max_features=5000):
    """Create a vectoriser.

    ``ngrams="unigram"`` uses the ``max_features`` most frequent words.
    ``ngrams="unigram+bigram"`` additionally appends the ``max_features`` most
    frequent word pairs, so the feature vector is twice as long.
    """
    unigram_vectorizer = _vectorizer(feature_type, unigrams, max_features)
    if ngrams == "unigram":
        return unigram_vectorizer
    if ngrams == "unigram+bigram":
        bigram_vectorizer = _vectorizer(feature_type, bigrams, max_features)
        return FeatureUnion([("unigrams", unigram_vectorizer), ("bigrams", bigram_vectorizer)])
    raise ValueError(f"Unknown n-gram setting: {ngrams}")
