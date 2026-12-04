"""Pre-trained GloVe Twitter word vectors for the LSTM models.

The GloVe Twitter vectors [Pennington et al., 2014] were learned by the Stanford NLP
group on about 2 billion tweets, without any sentiment labels. They are available at
https://nlp.stanford.edu/projects/glove/ (file ``glove.twitter.27B.zip``).

The full file is large, so it is read only once: the vectors of all words that occur
in our preprocessed tweets are extracted and stored in a small cache file in
``data/processed/``. Later runs only need this cache.
"""

import gzip
import zipfile
from pathlib import Path

import numpy as np

from .config import CACHE_DIR

# Our preprocessing writes these placeholder words; GloVe Twitter uses its own ones.
PLACEHOLDERS = {"mention": "<user>", "url": "<url>", "hashtag": "<hashtag>"}


def cache_path(dim, cache_dir=CACHE_DIR):
    return Path(cache_dir) / f"glove_twitter_{dim}d.npz"


def _open_lines(path, dim):
    """Yield the text lines of a GloVe file (.txt, .txt.gz / .gz or the original .zip)."""
    path = Path(path).expanduser()
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            member = next((n for n in archive.namelist() if n.endswith(f".{dim}d.txt")), None)
            if member is None:
                raise SystemExit(f"{path.name} contains no file with {dim}-dimensional vectors.")
            with archive.open(member) as handle:
                for raw in handle:
                    yield raw.decode("utf-8", errors="ignore")
    elif path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
            yield from handle
    else:
        with open(path, encoding="utf-8", errors="ignore") as handle:
            yield from handle


def glove_key(word):
    """The word under which GloVe Twitter stores our token."""
    if word in PLACEHOLDERS:
        return PLACEHOLDERS[word]
    if word.isdigit():
        return "<number>"
    return word


def load_glove(words, dim, glove_path=None, cache_dir=CACHE_DIR):
    """Return a dict ``word -> vector`` for those of ``words`` that GloVe knows.

    Uses the cache file if it exists; otherwise reads ``glove_path`` and creates it.
    """
    cache = cache_path(dim, cache_dir)
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        return dict(zip(data["words"].tolist(), data["vectors"]))

    if glove_path is None:
        raise SystemExit(
            "The GloVe vectors are needed once. Download glove.twitter.27B.zip from "
            "https://nlp.stanford.edu/projects/glove/ and pass its location with --glove-path."
        )

    print(f"Reading GloVe vectors from {glove_path} (only needed once) ...")
    wanted = {}
    for word in words:
        wanted.setdefault(glove_key(word), []).append(word)

    found = {}
    for line in _open_lines(glove_path, dim):
        key, _, rest = line.rstrip("\n").partition(" ")
        if key in wanted:
            values = np.array(rest.split(" "), dtype=np.float32)
            if len(values) == dim:  # skips a possible header line
                for word in wanted[key]:
                    found[word] = values

    if not found:
        raise SystemExit(f"No vectors found in {glove_path}. Is it the GloVe Twitter file?")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, words=np.array(list(found)), vectors=np.stack(list(found.values())))
    print(f"Saved the {len(found):,} vectors needed to {cache}")
    return found


def glove_matrix(vocabulary, glove, dim, seed=42):
    """Embedding matrix with one row per word id.

    Words that GloVe does not know get small random vectors with the same spread as the
    GloVe vectors; rows 0 (padding) and 1 (unknown word) are zero. Returns the matrix and
    the share of vocabulary words found in GloVe.
    """
    rng = np.random.default_rng(seed)
    spread = np.std(np.stack(list(glove.values())))
    matrix = rng.normal(0.0, spread, size=(len(vocabulary) + 2, dim)).astype(np.float32)
    matrix[:2] = 0.0
    hits = 0
    for word, index in vocabulary.items():
        if word in glove:
            matrix[index] = glove[word]
            hits += 1
    return matrix, hits / max(len(vocabulary), 1)
