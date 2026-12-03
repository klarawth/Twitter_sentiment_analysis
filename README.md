# Twitter Sentiment Analysis: Classical ML vs. LSTM

This project (course project at NUS) classifies tweets as **positive** or **negative** and compares two families of methods on the same data and the same evaluation folds:

1. **Classical machine learning** (kNN, logistic regression, naive Bayes, decision tree, random forest, XGBoost) on bag-of-words and TF-IDF features
2. **Recurrent neural networks** (LSTM and bidirectional LSTM) on word embeddings

Sentiment analysis of tweets has many applications, such as brand monitoring, analysing customer feedback or detecting trends. Tweets are harder than formal text: they are short, informal and full of slang, spelling errors, links, user mentions, hashtags and emoticons.

The data consist of 100,000 tweets, split evenly between the two classes. To make the comparison fair, all models are trained and tested on exactly the same stratified 5-fold cross-validation splits. Everything that is learned from the data (the vocabulary, the TF-IDF weights and the word embeddings) is fitted on the training part of each fold only, so that no information from the test tweets leaks into training. The settings of the classical models are tuned on a separate validation part of the training data. Before any model sees a tweet, it goes through one shared preprocessing pipeline that cleans the text, replaces links, mentions and hashtags by placeholders, translates emoticons into words and reduces words to their base form.

The central question is whether a more complex neural network can beat a simple, well-understood model on short texts. In short: on this dataset it cannot, and a logistic regression is at least as good as an LSTM (see [Results](#results)). The README also shows examples of tweets that are hard to classify even for a human reader because they are very short, ironic or mixed. All figures and numbers in this README are produced by the scripts in this repository and can be reproduced with the steps in [How to reproduce](#how-to-reproduce).

---

## Contents

- [Results](#results)
- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Methods](#methods)
- [Evaluation](#evaluation)
- [Discussion](#discussion)
- [Repository structure](#repository-structure)
- [How to reproduce](#how-to-reproduce)
- [References](#references)

---

## Results

**The best model is a simple logistic regression on TF-IDF features of single words and word pairs, with 78.3 % accuracy.** XGBoost reaches 77.9 % and the best LSTM 77.8 %, i.e. the neural networks do not outperform the best classical models on this dataset.

Best setting of each model (accuracy on the held-out test folds, mean ± standard deviation over 5 folds; for the classical models, the feature setting with the highest accuracy on the validation data):

| Approach | Model | Best features / embeddings | Accuracy (%) | F1 (%) |
|---|---|---|---|---|
| Classical ML | **Logistic regression** | TF-IDF, unigrams + bigrams | **78.30 ± 0.22** | **78.30 ± 0.22** |
| Classical ML | XGBoost | Bag of words, unigrams + bigrams | 77.93 ± 0.28 | 77.91 ± 0.28 |
| Classical ML | Naive Bayes | Bag of words, unigrams + bigrams | 77.34 ± 0.49 | 77.34 ± 0.48 |
| Classical ML | Random forest | TF-IDF, unigrams + bigrams | 77.02 ± 0.23 | 77.02 ± 0.23 |
| Classical ML | Decision tree | Bag of words, unigrams | 73.27 ± 0.38 | 73.25 ± 0.38 |
| Classical ML | kNN | Bag of words, unigrams | 69.89 ± 0.43 | 69.65 ± 0.41 |
| LSTM | **LSTM** | Trainable embedding layer | **77.84 ± 0.25** | **77.83 ± 0.25** |
| LSTM | Bidirectional LSTM | Trainable embedding layer | 77.82 ± 0.22 | 77.82 ± 0.22 |
| LSTM | LSTM | Skip-gram embeddings (frozen) | 76.56 ± 0.54 | 76.52 ± 0.57 |
| LSTM | Bidirectional LSTM | Skip-gram embeddings (frozen) | 76.35 ± 0.65 | 76.31 ± 0.69 |

All 28 combinations, including precision, recall and the settings chosen in each fold, are listed in [`results/summary.md`](results/summary.md).

![Accuracy of all models](results/figures/accuracy_comparison.png)

![Confusion matrices of the best models](results/figures/confusion_matrices.png)

**Key observations**

- **About 78 % seems to be the limit for these methods on this data.** Logistic regression, XGBoost, naive Bayes, random forest and all LSTM variants end up between 76 % and 78.3 %. Part of the reason is the tweets themselves: many are very short, ironic or mixed, and hard to judge even for a person (see [Hard cases](#hard-cases-even-for-humans) below).
- **Word pairs help a little.** Adding bigrams to the single words improves logistic regression, naive Bayes, random forest and XGBoost, e.g. logistic regression with TF-IDF from 77.48 % to 78.30 %. Pairs such as *not good* carry information that single words cannot.
- **Bag of words and TF-IDF perform almost equally for the stronger models.** For logistic regression, naive Bayes, random forest and XGBoost the differences are below one percentage point, and neither is better for every model. kNN and the decision tree work better with the binary bag of words.
- **The models make errors in both directions to a similar degree.** Logistic regression recognises 79.7 % of the positive and 76.9 % of the negative tweets, the best LSTM 76.8 % and 78.9 %.
- **The tuned settings point to simple, robust models.** Logistic regression mostly prefers a moderate regularisation and a larger vocabulary, kNN works best with many neighbours (mostly 35–49), the decision tree with at least 20 tweets per leaf, and XGBoost with deep trees (depth 6–8) and several hundred boosting rounds.
- **kNN and a single decision tree are clearly weaker.** kNN finds 78.5 % of the positive but only 61.2 % of the negative tweets: with thousands of features and only a handful of words per tweet, the "closest" tweets are often not similar in a meaningful way. A single decision tree learns the training tweets too closely and generalises poorly; averaging many trees (random forest) gains 4–6 percentage points.
- **Reading the tweet word by word (LSTM) does not beat counting words and word pairs.** With short tweets and 80,000 training examples, word order adds little beyond what bigrams already capture. The LSTMs also start to memorise the training tweets quickly: with a trainable embedding layer, training stopped after 3–4 epochs because the validation loss no longer improved.
- **Learning the word vectors for the task works better than fixing them in advance.** A trainable embedding layer beats the frozen skip-gram vectors by 1.3–1.5 percentage points, because the vectors can adapt to what matters for sentiment. Reading the tweet in both directions (bidirectional LSTM) brings no gain.
- **The differences between the top models are small.** The three best models (logistic regression, XGBoost and LSTM) lie within 0.5 percentage points, while the standard deviations over the folds are 0.2–0.7 points (except for kNN with TF-IDF), so the ranking among them should not be over-interpreted.

### Hard cases even for humans

Many tweets are difficult to classify not because of the models, but because the sentiment is unclear even to a human reader. Some examples from the dataset, with the label they were given (taken from [`data/twitter_dataset.csv`](data/twitter_dataset.csv); only HTML characters such as `&amp;` decoded and usernames replaced by `@user`):

| Line | Tweet | Label | Why it is hard |
|---|---|---|---|
| 20406 | Homework | negative | One word, no sentiment of its own |
| 52820 | coronation street | positive | Only the name of a TV show |
| 33609 | @user thanks! | negative | Sounds positive, yet labelled negative |
| 37321 | Oh great, food poisoning, my fave! | negative | Irony: positive words (*great*, *fave*) express the opposite |
| 8696 | This is just great... | negative | Positive word, negative meaning; no context to tell |
| 2357 | at work and tired. doing reports... fun! no not really | negative | The positive word *fun* is taken back at the end |
| 80563 | /Oh great start, train driver says the train is going to Aberdeen, the train manager thinks it is going to Glasgow, this will be fun | positive | Reads ironic, but is labelled positive |
| 63451 | Oh great. No a/c in the house. & it won't be fixed until Monday :/ Mall tomorrow after work with the BFF! | positive | Starts negative, ends positive |
| 3264 | just poked herself in the eye the mascara but i love mascara, its a god sent | negative | Mixed: a bad moment and a positive statement |

Short tweets without context, irony and tweets with mixed feelings could be read either way, and some labels are debatable. No model can be right on such tweets in a reliable way, which limits the reachable accuracy.

### Note on earlier results

An earlier version of this project reported higher accuracies (up to 88.6 % for an LSTM). These numbers were too optimistic: the same LSTM was trained further on every fold, so from the second fold on it had already seen the test tweets during training; in addition, the skip-gram vectors were assigned to the wrong words. This repository trains a fresh model for every fold and never uses the test fold for training decisions, so the numbers above are lower but reflect how well the models work on tweets they have not seen.

---

## Dataset

The dataset (`data/twitter_dataset.csv`) contains **100,000 English tweets**, each labelled as negative (`0`) or positive (`1`). The classes are perfectly balanced with 50,000 tweets each. The file has no header; the first column is the label and the second the tweet text.

A tweet contains 13.1 words on average (median 12, maximum 35, counted as words separated by spaces). Even the longest tweets therefore fit into the maximum sequence length of 50 words used for the LSTM.

![Word clouds](results/figures/wordclouds.png)

![Tweet length distribution](results/figures/tweet_length_distribution.png)

Both figures are created by `scripts/data_analysis.py`.

---

## Preprocessing

Combining Twitter-specific and general text preprocessing works well for tweet sentiment analysis [1]. The pipeline in [`src/twitter_sentiment/preprocessing.py`](src/twitter_sentiment/preprocessing.py) is used by all models. Before anything else, HTML entities in the raw data are decoded (`&quot;` → `"`, `&lt;3` → `<3`).

**Twitter-specific steps**

- **Links, mentions and hashtags.** Parts of a tweet that carry little meaning on their own are replaced by a keyword: links become `URL`, user mentions become `MENTION`, and `#topic` becomes `HASHTAG topic` (the topic word is kept).
- **Emoticons.** Emoticons such as `;)`, `<3` or `:p` would be lost when punctuation is removed. About 60 common emoticons are therefore replaced by a word (`smile`, `frown`, `love`, …), based on a public emoticon list [2] extended with emoticons found in this dataset.
- **Repeated letters.** Letters that are repeated three or more times are reduced to one and to two letters, and both spellings are kept, e.g. `heeey` → `hey`, `heey` [3].

**General steps**

- Apostrophes inside words are removed (`can't` → `cant`), all other punctuation is replaced by spaces.
- The text is lower-cased and split into words.
- English stop words (very common words with little meaning, such as *the* or *is*) are removed. The negation words *no*, *not* and *nor* are **kept**, because they can turn the sentiment around (*not happy*).
- Every word is tagged with its part of speech (noun, verb, adjective, adverb) using NLTK. Words that cannot be assigned are treated as nouns, the most common part of speech.
- Each word is reduced to its dictionary form (lemmatisation), e.g. *ponies* → *pony*, *was* → *be*. Unlike stemming, this always produces real words.

The preprocessed tweets are cached in `data/processed/` after the first run.

---

## Methods

```mermaid
flowchart LR
    A["Raw tweets"] --> B["Preprocessing"]
    B --> C["Bag of words / TF-IDF"]
    B --> D["Word sequences"]
    C --> E["kNN · Logistic regression · Naive Bayes<br/>Decision tree · Random forest · XGBoost"]
    D --> F["Skip-gram vectors (frozen)<br/>or trainable embedding layer"]
    F --> G["LSTM · Bidirectional LSTM"]
```

### 1. Classical machine learning

[`scripts/train_classical.py`](scripts/train_classical.py)

**Features.** Each tweet is turned into a vector of numbers in one of two ways:

- **Bag of words (binary):** one entry per word of a fixed vocabulary, set to 1 if the word occurs in the tweet and 0 otherwise.
- **TF-IDF:** like bag of words, but each word is weighted by how often it appears in the tweet and down-weighted the more tweets contain it. Very common words therefore count less than rarer, more telling ones (*horrible*, *amazing*). For a word *t* in tweet *d*, the weight is tf(*t*, *d*) · (ln((1 + *n*) / (1 + df(*t*))) + 1), where *n* is the number of tweets and df(*t*) the number of tweets containing *t*; each tweet vector is then scaled to length 1 (scikit-learn's `TfidfVectorizer`).

Both are computed for two vocabularies: the most frequent **unigrams** (single words), and these unigrams plus the same number of most frequent **bigrams** (pairs of neighbouring words, e.g. *not good*), which capture a bit of context [4]. The size of the vocabulary is one of the tuned settings (see below). The vocabulary is learned on the training tweets of each fold only.

**Models** (scikit-learn and XGBoost):

| Model | Idea | Settings (values in braces are tuned) |
|---|---|---|
| kNN | A tweet gets the majority label of the *k* most similar training tweets. | *k* ∈ {3, 5, 11, 21, 35, 49}; vocabulary ∈ {5,000, 10,000, 20,000} |
| Logistic regression | Predicts the probability of the positive class with a weighted sum of the features passed through the logistic function. | L2 regularisation with strength *C* ∈ {0.1, 0.3, 1, 3, 10} (smaller *C* = stronger regularisation); vocabulary ∈ {5,000, 10,000, 20,000} |
| Naive Bayes | Uses Bayes' rule, P(class \| words) ∝ P(words \| class) · P(class), assuming words occur independently of each other. | multinomial, smoothing *α* ∈ {0.3, 1, 3, 10}; vocabulary ∈ {5,000, 10,000, 20,000} |
| Decision tree | Splits the tweets step by step by single features until it reaches a class. | entropy criterion, minimum number of tweets per leaf ∈ {1, 5, 20, 50}; vocabulary 5,000 |
| Random forest | Trains many decision trees on random subsets of data and features and takes the majority vote. | 100 trees, minimum number of tweets per leaf ∈ {1, 2, 5}; vocabulary 5,000 |
| XGBoost | Builds trees one after another, each one correcting the errors of the previous ones (gradient boosting). | maximum tree depth ∈ {4, 6, 8}; trees are added (up to 500) until the loss on the validation data has not improved for 20 rounds; vocabulary 5,000 |

The tree-based models use a fixed vocabulary of 5,000 because rare words are hardly ever used for a split, and a larger vocabulary would mainly slow them down.

**Tuning.** Within every fold, 10 % of the training tweets are held back as validation data (the same split as for the LSTMs). Every combination of the values above is trained on the remaining 90 % and scored on the validation data; only the combination with the highest validation accuracy is evaluated on the test fold. The final models are therefore trained on 90 % of the training tweets, like the LSTMs. For kNN, the neighbours are searched once for the largest *k*, and the votes for all smaller *k* are read off the same list. The feature setting shown for each model in the [results](#results) is chosen the same way, by its validation accuracy.

### 2. Recurrent neural networks (LSTM)

[`scripts/train_lstm.py`](scripts/train_lstm.py)

Here a tweet is a sequence of words. The 4,998 most frequent words of the training tweets get an id (plus one id for padding and one for unknown words); tweets are cut or padded to 50 words.

Each word is represented by a vector of 100 numbers (word embedding). Two kinds are compared:

- **Skip-gram embeddings (frozen):** before training the classifier, a skip-gram model [5] learns the word vectors from the training tweets of the fold, by learning to tell words that appear within two positions of each other apart from randomly drawn words (word2vec with negative sampling, implemented in NumPy in [`src/twitter_sentiment/sequences.py`](src/twitter_sentiment/sequences.py)). Words used in similar contexts end up with similar vectors. These vectors are then kept fixed.
- **Trainable embedding layer:** the vectors start random and are learned together with the LSTM, so they adapt directly to the sentiment task.

Unlike the classical models, a recurrent network reads a tweet word by word and keeps an internal state that summarises what it has read so far. In *"I am not happy"*, it has seen *not* before *happy*. Two architectures are compared:

- **LSTM** [6]: a recurrent layer with 100 units that uses three gates (forget, input, output) to decide what to keep, add and pass on.
- **Bidirectional LSTM**: two LSTM layers, one reading the tweet forwards and one backwards, so each position sees the words before and after it.

Both end in a single output unit with a sigmoid function. Training uses the Adam optimiser, binary cross-entropy loss and batches of 128 tweets for up to 20 epochs; training stops early when the loss on the validation data has not improved for 2 epochs, and the best weights are restored.

---

## Evaluation

- **Same folds for every model:** The 100,000 tweets are split once into 5 stratified folds (each fold has the same share of positive and negative tweets, fixed random seed). Each model is trained 5 times, each time on 4 folds, and tested on the remaining fold.
- **No information from the test fold:** Everything that is learned (vocabularies, TF-IDF weights, skip-gram vectors, model weights) is fitted on the training folds only. A fresh model is created for every fold.
- **Validation data:** The classical models need data to choose their settings, and the LSTMs to decide when to stop training. For this, the same 10 % of the training folds are held back for both; the test fold is never used for such decisions.
- **Metrics:** Accuracy is the main metric, which is a fair measure because the classes are balanced. Precision, recall and F1 score (averaged over both classes) and the confusion matrices show whether a model handles positive and negative tweets equally well. All numbers are reported as mean ± standard deviation over the test folds.

---

## Discussion

### What the results show

The best model is a logistic regression on TF-IDF features of single words and word pairs (78.30 ± 0.22 %). The best LSTM, with a trainable embedding, reaches 77.84 ± 0.25 %, and the bidirectional LSTM 77.82 ± 0.22 %. The gap of about 0.5 percentage points is hardly larger than the fluctuation between the folds, so the additional complexity of the neural networks did not pay off. XGBoost (77.93 %), naive Bayes (77.34 %) and the random forest (77.02 %) are also close. Only the decision tree (73.27 %) and kNN (69.89 %) fall clearly behind, probably because two short tweets rarely share many words, which gives distance-based methods and single decision rules little to hold on to.

### Why simple models work so well here

In short texts, the sentiment is carried mostly by a few words ("love", "sad") and by short combinations such as "not good", which the word pairs and the kept negation words capture directly. A linear model can weight these words immediately, and its weights show which words push a tweet towards positive or negative. An LSTM, in contrast, has to learn the meaning and order of words from at most 80,000 training tweets per fold, which is not much for a neural network. This fits the observation that the embedding learned together with the network (77.8 %) worked better than the skip-gram vectors trained beforehand on the same tweets (76.5 %): the amount of text available for learning word vectors was probably too small to help.

### Limits of the comparison

- **Noisy labels.** The labels were not assigned by hand but automatically, based on emoticons such as `:)` and `:(` that were in the tweets when they were collected. These emoticons were removed from the tweet texts afterwards, so the models cannot see them. As a result, some labels are doubtful or wrong: an ironic tweet that happened to contain a smiley is labelled positive. As the [hard cases](#hard-cases-even-for-humans) show, even a person cannot always decide whether a tweet is positive or negative. Part of the remaining errors is therefore probably not the fault of the models. Human performance was not measured in this project.
- **Small search grids.** Only the most important settings were tuned, each with a few values. For some models the chosen value often lies at the edge of the grid (XGBoost frequently used close to all 500 trees and the largest depth of 8; kNN mostly 35–49 neighbours), so these models might improve slightly with a wider search. kNN with TF-IDF varies strongly between folds, because the validation data favour very few neighbours in some folds and many in others. For the LSTMs, only the number of epochs is chosen on the validation data; their size and learning settings were not tuned.
- **Narrow scope.** The results are based on 100,000 English tweets, one dataset and only two classes (no neutral tweets) and may differ for other data.
- **No pre-trained language models.** They were not part of this comparison. They would be a natural next step, but they need considerably more computing power.

---

## Repository structure

```
├── data/
│   └── twitter_dataset.csv          # 100,000 labelled tweets
├── src/twitter_sentiment/
│   ├── config.py                    # paths, random seed, number of folds
│   ├── data.py                      # loading the data, cross-validation folds
│   ├── preprocessing.py             # text preprocessing pipeline
│   ├── features.py                  # bag of words and TF-IDF
│   ├── sequences.py                 # word ids, padding, skip-gram word vectors
│   └── evaluation.py                # metrics and result tables
├── scripts/
│   ├── data_analysis.py             # dataset statistics, word clouds, length plot
│   ├── train_classical.py           # classical ML models
│   ├── train_lstm.py                # LSTM models
│   └── summarize_results.py         # summary table and comparison figures
├── results/
│   ├── metrics/                     # per-fold results of every model (CSV)
│   ├── figures/                     # all figures shown in this README
│   └── summary.md                   # best setting per model, mean ± standard deviation of all models
└── pyproject.toml                   # package and dependencies
```

Everything in `results/` is produced by the scripts.

---

## How to reproduce

**1. Install** (Python 3.10 or newer):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[lstm]"           # without "[lstm]" only the classical models can be run
```

The NLTK data needed for preprocessing is downloaded automatically on the first run.

**2. Run the scripts** from the repository root:

```bash
python scripts/data_analysis.py
python scripts/train_classical.py
python scripts/train_lstm.py
python scripts/summarize_results.py
```

Each training script writes one row per model and fold to `results/metrics/`. Single models can be run on their own, e.g. `python scripts/train_classical.py --models logreg nb --features tfidf`; see `--help` of each script for all options. With `--save-models`, the trained models are stored in `models/` (not part of the repository).

---

## References

[1] Bakliwal, A., Arora, P., Madhappan, S., Kapre, N., Singh, M., & Varma, V. (2012). Mining sentiments from tweets. *Proceedings of the 3rd Workshop on Computational Approaches to Subjectivity and Sentiment Analysis*, 11–18.

[2] Tay, T. (2016). emoticon-emoji.json. GitHub Gist. https://gist.github.com/yangshun/6d456e4d4eb5a9df19bcf7ef9c5e6285

[3] Bora, N. N. (2012). Summarizing public opinions in tweets. *Journal Proceedings of CICLing 2012*, New Delhi, India.

[4] Go, A., Bhayani, R., & Huang, L. (2009). Twitter sentiment classification using distant supervision. Stanford University.

[5] Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Distributed representations of words and phrases and their compositionality. *Advances in Neural Information Processing Systems 26*.

[6] Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
