"""Text preprocessing shared by the classical models and the LSTM models.

Pipeline for every tweet (see README, section "Preprocessing"):

1. Twitter-specific clean-up: links -> ``URL``, user mentions -> ``MENTION``,
   ``#topic`` -> ``HASHTAG topic``.
2. Emoticons such as ``:)`` or ``<3`` are replaced by a word (``smile``, ``love``),
   so they survive the punctuation removal.
3. Apostrophes inside words are dropped (``can't`` -> ``cant``), all other
   punctuation is replaced by spaces.
4. Lower-casing, splitting into words and removing English stop words. Negation
   words (``no``, ``not``, ``nor``) are kept because they flip the sentiment.
5. Letters repeated three or more times are reduced to one and to two letters,
   and both variants are kept (``heeey`` -> ``hey``, ``heey``).
6. Part-of-speech tagging and lemmatisation (``ponies`` -> ``pony``,
   ``was`` -> ``be``). Words without a known part of speech are treated as nouns.
"""

import itertools
import re
import string
from pathlib import Path

import pandas as pd

from .config import CACHE_DIR

# Bump this whenever the preprocessing changes, so old cache files are not reused.
PREPROCESSING_VERSION = 1

NEGATION_WORDS = {"no", "not", "nor"}

# NLTK resource name -> path used to check whether it is already installed.
NLTK_RESOURCES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",  # NLTK >= 3.9
    "averaged_perceptron_tagger": "taggers/averaged_perceptron_tagger",  # older NLTK versions
    "universal_tagset": "taggers/universal_tagset",
}

# Emoticon -> word. Based on the emoticon list in the GitHub Gist
# "yangshun/emoticon-emoji.json", with the emojis replaced by words and a few
# emoticons added that occur in this dataset.
EMOTICONS = {
    ":)": "smile",
    ":]": "smile",
    ":-)": "smile",
    "(:": "smile",
    ":D": "smile",
    ":-D": "smile",
    "=D": "smile",
    "=-D": "smile",
    ":*)": "smile",
    "O:)": "smile",
    "3-)": "smile",
    ":')": "laugh",
    ":'-)": "laugh",
    ":>": "laugh",
    ":->": "laugh",
    "XD": "laugh",
    ";)": "wink",
    ";-)": "wink",
    ";D": "wink",
    ":p": "cheeky",
    ":P": "cheeky",
    ":-p": "cheeky",
    ":-P": "cheeky",
    ";p": "cheeky",
    ";P": "cheeky",
    ";-p": "cheeky",
    "8)": "love",
    "<3": "love",
    ":*": "kiss",
    ":-*": "kiss",
    "B)": "cool",
    "B-)": "cool",
    ":j": "smirk",
    ":-j": "smirk",
    "3(": "frown",
    ":|": "frown",
    ":(": "frown",
    ":-(": "frown",
    ":'(": "frown",
    ":/": "frown",
    ":-/": "frown",
    ":\\": "frown",
    ":-\\": "frown",
    ":@": "frown",
    "D:": "frown",
    ">:(": "angry",
    ">:-(": "angry",
    ":o": "shock",
    ":-o": "shock",
    ":O": "shock",
    ":$": "shock",
    ":-$": "shock",
    "8o": "shock",
    "8-o": "shock",
    "%)": "shock",
    "%-)": "shock",
    ";o": "afraid",
    ";-o": "afraid",
    "}:)": "devious",
    "}:-)": "devious",
    ":o)": "monkey",
    "</3": "heartbreak",
    "<_<": "moon",
    ">_>": "moon",
    "9_9": "eyeroll",
}


def _emoticon_pattern(emoticon):
    # Emoticons that start or end with a letter/digit (e.g. "XD", ":p", "D:") must not
    # be glued to a word, otherwise "BAD:" or "http:p" would be matched.
    pattern = re.escape(emoticon)
    if emoticon[0].isalnum():
        pattern = r"(?<!\w)" + pattern
    if emoticon[-1].isalnum():
        pattern = pattern + r"(?!\w)"
    return pattern


# Longer emoticons first, so ">:(" is matched before ":(".
_EMOTICON_REGEX = re.compile(
    "|".join(_emoticon_pattern(e) for e in sorted(EMOTICONS, key=len, reverse=True))
)
_URL_REGEX = re.compile(r"(https?://|www\.)\S+", flags=re.IGNORECASE)
_MENTION_REGEX = re.compile(r"@\w+")
_HASHTAG_REGEX = re.compile(r"#(\w+)")
_APOSTROPHE_REGEX = re.compile(r"(\w)['’](\w)")
_PUNCTUATION_TABLE = str.maketrans({c: " " for c in string.punctuation + "’‘“”…"})
_REPEAT_REGEX = re.compile(r"(.)\1{2,}")


def ensure_nltk_data():
    """Download the NLTK resources needed for preprocessing (only on first use)."""
    import nltk

    for resource, path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True, raise_on_error=False)


def replace_emoticons(text):
    """Replace emoticons by a word surrounded by spaces, e.g. ``great:)`` -> ``great smile``."""
    return _EMOTICON_REGEX.sub(
        lambda match: f" {EMOTICONS[match.group(0)]} ", text
    )


def clean_text(text):
    """Steps 1-3 of the pipeline: Twitter-specific clean-up, emoticons, punctuation."""
    text = _URL_REGEX.sub(" URL ", text)
    text = _MENTION_REGEX.sub(" MENTION ", text)
    text = _HASHTAG_REGEX.sub(r" HASHTAG \1 ", text)
    text = replace_emoticons(text)
    text = _APOSTROPHE_REGEX.sub(r"\1\2", text)
    return text.translate(_PUNCTUATION_TABLE)


def expand_repeated_letters(word, max_runs=3):
    """Reduce letters repeated 3+ times to one and to two letters.

    Returns all resulting spellings, e.g. ``"heeey"`` -> ``["heey", "hey"]``.
    For words with more than ``max_runs`` such runs only the two variants
    "all runs as one letter" and "all runs as two letters" are returned,
    to avoid an explosion of combinations.
    """
    runs = list(_REPEAT_REGEX.finditer(word))
    if not runs:
        return [word]
    if len(runs) > max_runs:
        choices = [(1,) * len(runs), (2,) * len(runs)]
    else:
        choices = itertools.product((1, 2), repeat=len(runs))

    variants = set()
    for choice in choices:
        parts, last = [], 0
        for run, n in zip(runs, choice):
            parts.append(word[last : run.start()])
            parts.append(run.group(1) * n)
            last = run.end()
        parts.append(word[last:])
        variants.add("".join(parts))
    return sorted(variants)


def tokenize(text, stop_words):
    """Steps 4-5: lower-case, split, remove stop words, expand repeated letters."""
    tokens = []
    for word in text.lower().split():
        if word in stop_words:
            continue
        tokens.extend(expand_repeated_letters(word))
    return tokens


def preprocess_tweets(texts):
    """Run the full pipeline on a list of tweets and return one token list per tweet."""
    from nltk import pos_tag_sents
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    ensure_nltk_data()
    stop_words = set(stopwords.words("english")) - NEGATION_WORDS
    tokenized = [tokenize(clean_text(text), stop_words) for text in texts]

    # Step 6: POS tagging (universal tag set) and lemmatisation.
    tagged = pos_tag_sents(tokenized, tagset="universal")
    lemmatizer = WordNetLemmatizer()
    wordnet_pos = {"ADJ": "a", "VERB": "v", "NOUN": "n", "ADV": "r"}
    return [
        [lemmatizer.lemmatize(word, pos=wordnet_pos.get(tag, "n")) for word, tag in sentence]
        for sentence in tagged
    ]


def load_tokens(df, cache_dir=CACHE_DIR):
    """Return the preprocessed tokens for ``df["tweet"]``, cached on disk after the first run."""
    cache_dir = Path(cache_dir)
    cache_file = cache_dir / f"tokens_v{PREPROCESSING_VERSION}.pkl"
    if cache_file.exists():
        try:
            tokens = pd.read_pickle(cache_file)
            if len(tokens) == len(df):
                return list(tokens)
        except Exception:  # e.g. cache written by a different pandas version
            pass

    print("Preprocessing tweets (only needed once, the result is cached) ...")
    tokens = preprocess_tweets(df["tweet"].tolist())
    cache_dir.mkdir(parents=True, exist_ok=True)
    pd.Series(tokens, dtype=object).to_pickle(cache_file)
    return tokens
