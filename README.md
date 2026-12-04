# Twitter Sentiment Analysis: Classical ML vs. LSTM

This project classifies tweets as **positive** or **negative** and compares two families of methods on the same data and the same evaluation folds:

1. **Classical machine learning** (kNN, logistic regression, naive Bayes, decision tree, random forest, XGBoost) on bag-of-words and TF-IDF features
2. **Recurrent neural networks** (LSTM) on word embeddings, either learned from the tweets or pre-trained on a much larger collection of tweets (GloVe Twitter)

Sentiment analysis of tweets has many applications, such as brand monitoring, analysing customer feedback or detecting trends. Tweets are harder than formal text: they are short, informal and full of slang, spelling errors, links, user mentions, hashtags and emoticons.

The data consist of 100,000 tweets, split evenly between the two classes. To make the comparison fair, all models are trained and tested on exactly the same stratified 5-fold cross-validation splits. Everything that is learned from the data (the vocabulary, the TF-IDF weights and the word embeddings) is fitted on the training part of each fold only, so that no information from the test tweets leaks into training. The settings of all models are tuned on a separate validation part of the training data. Before any model sees a tweet, it goes through one shared preprocessing pipeline that cleans the text, replaces links, mentions and hashtags by placeholders, translates emoticons into words and reduces words to their base form.

The central question is whether a more complex neural network can beat a simple, well-understood model on short texts. In short: an LSTM that learns everything from these tweets is not better than a logistic regression. With word vectors pre-trained on a much larger collection of tweets, it is slightly better (79.5 % instead of 78.3 % accuracy, see [Results](#results) and [Discussion](#discussion)). The README also shows examples of tweets that are hard to classify even for a human reader because they are very short, ironic or mixed. All figures and numbers in this README are produced by the scripts in this repository and can be reproduced with the steps in [How to reproduce](#how-to-reproduce).

This was a course project at the National University of Singapore (NUS).

---

## Contents

- [Results](#results)
- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Methods](#methods)
- [Evaluation](#evaluation)
- [Discussion](#discussion)
- [Outlook](#outlook)
- [Repository structure](#repository-structure)
- [How to reproduce](#how-to-reproduce)
- [References](#references)

---

## Results

**The best model is an LSTM with pre-trained GloVe Twitter word vectors (79.5 % accuracy), followed by a simple logistic regression on TF-IDF features of single words and word pairs (78.3 %).** An LSTM that learns its word vectors from the tweets alone reaches 77.9 % and does not outperform the best classical models. The pre-trained word vectors add a small gain of about one percentage point.

Best setting of each model (accuracy on the held-out test folds, mean ± standard deviation over 5 folds). For the classical models, the feature setting with the highest accuracy on the validation part is shown:

| Approach | Model | Best features / embeddings | Accuracy (%) | F1 (%) |
|---|---|---|---|---|
| Classical ML | **Logistic regression** | TF-IDF, unigrams + bigrams | **78.30 ± 0.22** | **78.30 ± 0.22** |
| Classical ML | XGBoost | Bag of words, unigrams + bigrams | 77.93 ± 0.28 | 77.91 ± 0.28 |
| Classical ML | Naive Bayes | Bag of words, unigrams + bigrams | 77.34 ± 0.49 | 77.34 ± 0.48 |
| Classical ML | Random forest | TF-IDF, unigrams + bigrams | 77.02 ± 0.23 | 77.02 ± 0.23 |
| Classical ML | Decision tree | Bag of words, unigrams | 73.27 ± 0.38 | 73.25 ± 0.38 |
| Classical ML | kNN | Bag of words, unigrams | 69.89 ± 0.43 | 69.65 ± 0.41 |
| LSTM | **LSTM** | GloVe Twitter (fine-tuned) | **79.52 ± 0.29** | **79.52 ± 0.29** |
| LSTM | LSTM | GloVe Twitter (frozen) | 78.91 ± 0.39 | 78.91 ± 0.38 |
| LSTM | LSTM | Trainable embedding layer | 77.85 ± 0.28 | 77.85 ± 0.27 |
| LSTM | LSTM | Skip-gram embeddings (frozen) | 76.84 ± 0.26 | 76.83 ± 0.26 |

All 28 combinations, including precision, recall and the settings chosen in each fold, are listed in [`results/summary.md`](results/summary.md).

![Accuracy of all models](results/figures/accuracy_comparison.png)

![Confusion matrices of the best models](results/figures/confusion_matrices.png)

**Key observations**

- **Without prior knowledge, about 78 % accuracy was the upper limit of the methods used here:** Logistic regression, XGBoost, naive Bayes, random forest and the LSTMs that learn their word vectors from these tweets alone end up between 76.8 % and 78.3 %. Part of the reason is the tweets themselves: many are very short, ironic or mixed, and hard to judge even for a person (see [Hard cases](#hard-cases-even-for-humans) below).
- **Pre-trained word vectors increase the accuracy by about one percentage point:** Starting the LSTM from GloVe Twitter vectors and adjusting them during training gives 79.52 % accuracy, 1.7 percentage points more than learning the vectors from scratch (77.85 %) and 1.2 percentage points more than logistic regression (78.30 %). Even frozen GloVe vectors (78.91 %) beat the skip-gram vectors learned from our own tweets (76.84 %) by 2.1 percentage points. Both are learned in a similar way, from which words appear together, but GloVe from about 2 billion tweets instead of 80,000.
- **A larger vocabulary only pays off with pre-trained vectors:** With GloVe, the larger vocabulary of 20,000 words was chosen in 7 of 10 folds, because GloVe already knows most of these words, including many rare ones. Without pre-trained vectors, rare words occur too seldom to learn anything useful, and the smaller vocabulary of 5,000 words was chosen in 6 of 10 folds.
- **Adjusting the word vectors to the task helps:** Vectors that are adjusted during training beat vectors that are kept fixed. The trainable embedding layer is 1.0 percentage points more accurate than the frozen skip-gram vectors (77.85 % vs. 76.84 %), and fine-tuned GloVe is 0.6 percentage points more accurate than frozen GloVe (79.52 % vs. 78.91 %). All GloVe models chose a dropout of 0.4 (10 of 10 folds), which keeps the LSTM from memorising the training tweets too quickly.
- **Word pairs help a little:** Adding bigrams to the single words improves logistic regression, naive Bayes, random forest and XGBoost, e.g. logistic regression with TF-IDF from 77.48 % to 78.30 %. Pairs such as *not good* carry information that single words cannot.
- **Bag of words and TF-IDF perform almost equally for the stronger models:** For logistic regression, naive Bayes, random forest and XGBoost the differences are below one percentage point, and neither is better for every model. kNN and the decision tree work better with the binary bag of words.
- **No bias towards one class:** Logistic regression recognises 79.7 % of the positive and 76.9 % of the negative tweets, the best LSTM 79.5 % and 79.6 %.
- **The tuned settings of the classical models point to simple, robust models:** Logistic regression mostly prefers a moderate regularisation and a larger vocabulary, kNN works best with many neighbours (mostly 35–49), the decision tree with at least 20 tweets per leaf, and XGBoost with deep trees (depth 6–8) and several hundred boosting rounds.
- **kNN and a single decision tree are clearly weaker:** kNN finds 78.5 % of the positive but only 61.2 % of the negative tweets: with thousands of features and only a handful of words per tweet, the "closest" tweets are often not similar in a meaningful way. A single decision tree learns the training tweets too closely and generalises poorly. Averaging many trees (random forest) gains 4–6 percentage points of accuracy.
- **The differences are small:** The best LSTM is 1.2 percentage points more accurate than logistic regression. This is about four times the standard deviation over the folds (0.2–0.3 percentage points for both), so the gain is unlikely to be chance. Logistic regression, XGBoost and the LSTM without pre-trained vectors lie within 0.5 percentage points of each other.

### Hard cases even for humans

Many tweets are difficult to classify not because of the models, but because the sentiment is unclear even to a human reader. Some examples from the dataset, with the label they were given (taken from [`data/twitter_dataset.csv`](data/twitter_dataset.csv), only HTML characters such as `&amp;` decoded and usernames replaced by `@user`):

| Line | Tweet | Label | Why it is hard |
|---|---|---|---|
| 20406 | Homework | negative | One word, no sentiment of its own |
| 52820 | coronation street | positive | Only the name of a TV show |
| 33609 | @user thanks! | negative | Sounds positive, yet labelled negative |
| 37321 | Oh great, food poisoning, my fave! | negative | Irony: positive words (*great*, *fave*) express the opposite |
| 8696 | This is just great... | negative | Positive word, negative meaning, no context to tell |
| 2357 | at work and tired. doing reports... fun! no not really | negative | The positive word *fun* is taken back at the end |
| 80563 | /Oh great start, train driver says the train is going to Aberdeen, the train manager thinks it is going to Glasgow, this will be fun | positive | Reads ironic, but is labelled positive |
| 63451 | Oh great. No a/c in the house. & it won't be fixed until Monday :/ Mall tomorrow after work with the BFF! | positive | Starts negative, ends positive |
| 3264 | just poked herself in the eye the mascara but i love mascara, its a god sent | negative | Mixed: a bad moment and a positive statement |

Short tweets without context, irony and tweets with mixed feelings could be read either way, and some labels are debatable. No model can be right on such tweets in a reliable way, which limits the reachable accuracy.

---

## Dataset

The dataset (`data/twitter_dataset.csv`) contains **100,000 English tweets**, each labelled as negative (`0`) or positive (`1`). The classes are perfectly balanced with 50,000 tweets each. The file has no header. The first column is the label and the second the tweet text.

The tweets are a subset of the **Sentiment140** dataset (1.6 million tweets) [4]. Its labels were not assigned by hand but automatically: tweets with a positive emoticon such as `:)` were labelled positive, tweets with a negative one such as `:(` negative, and these emoticons were then removed from the text. The emoticons handled during [preprocessing](#preprocessing) are other, less common ones that remained in the tweets, such as `;)` or `<3`. Some labels are therefore doubtful (see [Discussion](#discussion)).

A tweet contains 13.1 words on average (median 12, maximum 35, counted as words separated by spaces). Even the longest tweets therefore fit into the maximum sequence length of 50 words used for the LSTM.

![Word clouds](results/figures/wordclouds.png)

![Tweet length distribution](results/figures/tweet_length_distribution.png)

Both figures are created by `scripts/data_analysis.py`.

---

## Preprocessing

Combining Twitter-specific and general text preprocessing works well for tweet sentiment analysis [1]. The pipeline in [`src/twitter_sentiment/preprocessing.py`](src/twitter_sentiment/preprocessing.py) is used by all models. Before anything else, HTML entities in the raw data are decoded (`&quot;` → `"`, `&lt;3` → `<3`).

**Twitter-specific steps**

- **Links, mentions and hashtags:** Parts of a tweet that carry little meaning on their own are replaced by a keyword: links become `URL`, user mentions become `MENTION`, and `#topic` becomes `HASHTAG topic` (the topic word is kept).
- **Emoticons:** Emoticons such as `;)`, `<3` or `:p` would be lost when punctuation is removed. About 60 common emoticons are therefore replaced by a word (`smile`, `frown`, `love`, …), based on a public emoticon list [2] extended with emoticons found in this dataset.
- **Repeated letters:** Letters that are repeated three or more times are reduced to one and to two letters, and both spellings are kept, e.g. `heeey` → `hey`, `heey` [3].

**General steps**

- Apostrophes inside words are removed (`can't` → `cant`), and all other punctuation is replaced by spaces.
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
    C --> E["kNN<br/>Logistic regression<br/>Naive Bayes<br/>Decision tree<br/>Random forest<br/>XGBoost"]
    D --> F["Word vectors:<br/>Skip-gram (frozen)<br/>Trainable<br/>GloVe Twitter (frozen)<br/>GloVe Twitter (fine-tuned)"]
    F --> G["LSTM"]
```

### 1. Classical machine learning

[`scripts/train_classical.py`](scripts/train_classical.py)

**Features:** Each tweet is turned into a vector of numbers in one of two ways:

- **Bag of words (binary):** one entry per word of a fixed vocabulary, set to 1 if the word occurs in the tweet and 0 otherwise.
- **TF-IDF:** like bag of words, but each word is weighted by how often it appears in the tweet and down-weighted the more tweets contain it. Very common words therefore count less than rarer, more telling ones (*horrible*, *amazing*). For a word *t* in tweet *d*, the weight is tf(*t*, *d*) · (ln((1 + *n*) / (1 + df(*t*))) + 1), where *n* is the number of tweets and df(*t*) the number of tweets containing *t*. Each tweet vector is then scaled to length 1 (scikit-learn's `TfidfVectorizer`).

Both are computed for two vocabularies: the most frequent **unigrams** (single words), and these unigrams plus the same number of most frequent **bigrams** (pairs of neighbouring words, e.g. *not good*), which capture a bit of context [4]. The size of the vocabulary is one of the tuned settings (see below). The vocabulary is learned on the training tweets of each fold only.

**Models** (scikit-learn and XGBoost):

| Model | Idea | Settings (values in braces are tuned) |
|---|---|---|
| kNN | A tweet gets the majority label of the *k* most similar training tweets. | *k* ∈ {3, 5, 11, 21, 35, 49}, vocabulary ∈ {5,000, 10,000, 20,000} |
| Logistic regression | Predicts the probability of the positive class with a weighted sum of the features passed through the logistic function. | L2 regularisation with strength *C* ∈ {0.1, 0.3, 1, 3, 10} (smaller *C* = stronger regularisation), vocabulary ∈ {5,000, 10,000, 20,000} |
| Naive Bayes | Uses Bayes' rule, P(class \| words) ∝ P(words \| class) · P(class), assuming words occur independently of each other. | multinomial, smoothing *α* ∈ {0.3, 1, 3, 10}, vocabulary ∈ {5,000, 10,000, 20,000} |
| Decision tree | Splits the tweets step by step by single features until it reaches a class. | entropy criterion, minimum number of tweets per leaf ∈ {1, 5, 20, 50}, vocabulary 5,000 |
| Random forest | Trains many decision trees on random subsets of data and features and takes the majority vote. | 100 trees, minimum number of tweets per leaf ∈ {1, 2, 5}, vocabulary 5,000 |
| XGBoost | Builds trees one after another, each one correcting the errors of the previous ones (gradient boosting). | maximum tree depth ∈ {4, 6, 8}, trees are added (up to 500) until the loss on the validation part has not improved for 20 rounds, vocabulary 5,000 |

The tree-based models use a fixed vocabulary of 5,000 because rare words are hardly ever used for a split.

**Tuning:** In every round of the cross-validation, each combination of the values above is trained on the training part and compared on the validation part (see [Evaluation](#evaluation)). Only the best combination is evaluated on the test part. The feature setting shown for each model in the [results](#results) is chosen the same way. For kNN, the neighbours only need to be searched once for the largest *k*, because the votes for all smaller *k* can be read off the same list.

### 2. Recurrent neural networks (LSTM)

[`scripts/train_lstm.py`](scripts/train_lstm.py) · [`src/twitter_sentiment/pretrained.py`](src/twitter_sentiment/pretrained.py)

Here a tweet is a sequence of words. The most frequent words of the training tweets get an id (5,000 or 20,000 words, see tuning below, plus one id for padding and one for unknown words). Tweets are cut or padded to 50 words.

Each word is represented by a vector of 100 numbers (word embedding). Words with a similar meaning should get similar vectors, so that what the model learns about one word carries over to similar words. Four kinds are compared:

| Word vectors | Description | Adjusted during training |
|---|---|---|
| Skip-gram embeddings (frozen) | Learned beforehand from the training tweets of the fold with a skip-gram model [5]: the model learns to tell words that appear within two positions of each other apart from randomly drawn words (word2vec with negative sampling, implemented in NumPy in [`sequences.py`](src/twitter_sentiment/sequences.py)). | no |
| Trainable embedding layer | Random start, learned together with the LSTM. | yes |
| GloVe Twitter (frozen) | Pre-trained GloVe vectors [7], learned by the Stanford NLP group on about 2 billion tweets. | no |
| GloVe Twitter (fine-tuned) | The GloVe vectors are the starting point and are adjusted together with the LSTM. | yes |

Skip-gram and GloVe both place words close together if they appear in similar contexts, and neither uses any sentiment labels. GloVe knows about 98 % of the 5,000 and about 88 % of the 20,000 most frequent words. The remaining words start with small random vectors. To match the GloVe vocabulary, the placeholders `mention`, `url` and `hashtag` are mapped to GloVe's `<user>`, `<url>` and `<hashtag>`, and numbers to `<number>`. The GloVe file is read once, and the vectors needed are then cached in `data/processed/`.

Unlike the classical models, a recurrent network reads a tweet word by word and keeps an internal state that summarises what it has read so far. In *"I am not happy"*, it has seen *not* before *happy*. The model is an **LSTM** [6]: a recurrent layer with 100 units that uses three gates (forget, input, output) to decide what to keep, add and pass on, followed by a single output unit with a sigmoid function. Training uses the Adam optimiser, binary cross-entropy loss and batches of 128 tweets for up to 20 epochs. Training stops early when the loss on the validation part has not improved for 2 epochs, and the best weights are restored.

**Tuning:** As for the classical models, each combination of vocabulary size (5,000 or 20,000 words) and dropout (0 or 0.4) is trained on the training part and compared on the validation part, and only the best one is evaluated on the test part. With a dropout of 0.4, 40 % of the inputs to the LSTM are randomly set to zero in every training step, which makes it harder for the model to memorise single training tweets. A bidirectional LSTM, which reads the tweet in both directions, can be added with `--architectures lstm bilstm`, but it is not part of the results above.

---

## Evaluation

- **Same splits for every model:** The 100,000 tweets are split once into 5 stratified folds of 20,000 tweets (each fold has the same share of positive and negative tweets, fixed random seed). All models use exactly these splits.
- **Three parts per round:** Each model is evaluated in 5 rounds. In each round, one fold is the **test part** (20,000 tweets). Of the remaining 80,000 tweets, 10 % are held back as the **validation part** (8,000 tweets), and the rest is the **training part** (72,000 tweets).
- **What the parts are used for:** The models learn from the training part. The validation part is used to choose the settings of each model and, for the LSTMs, to decide when to stop training. The test part is used only at the end, to measure the accuracy.
- **Metrics:** Accuracy is the main metric, which is a fair measure because the classes are balanced. Precision, recall and F1 score (averaged over both classes) and the confusion matrices show whether a model handles positive and negative tweets equally well. All numbers are reported as mean ± standard deviation over the test folds.

---

## Discussion

### What the results show

Without prior knowledge, the stronger models end up close together: logistic regression on words and word pairs (78.30 ± 0.22 %), XGBoost (77.93 %), an LSTM that learns its word vectors from the tweets (77.85 %), naive Bayes (77.34 %) and the random forest (77.02 %). Only the decision tree (73.27 %) and kNN (69.89 %) fall clearly behind, probably because two short tweets rarely share many words, which gives distance-based methods and single decision rules little to hold on to. Pre-trained word vectors move the LSTM slightly ahead (79.52 ± 0.29 %). This gain is real, but small: about one percentage point of accuracy, while large pre-trained language models reach close to 90 % on this dataset [9].

### Why simple models work so well, and what prior knowledge adds

In short texts, the sentiment is carried mostly by a few words ("love", "sad") and by short combinations such as "not good", which the word pairs and the kept negation words capture directly. A linear model can weight these words immediately, and its weights show which words push a tweet towards positive or negative. An LSTM, in contrast, has to learn the meaning of words from 72,000 training tweets per round, which is not much for a neural network: many words occur too seldom to learn anything useful about them. Pre-trained word vectors address exactly this. With GloVe, a word that the model has rarely or never seen in training already lies close to similar, more frequent words, so what the LSTM learns about *great* carries over to *fabulous*. This also explains why the larger vocabulary only helped with GloVe. The skip-gram vectors work in a similar way but are learned from far less text, which makes them the weakest LSTM variant.

### Limitations

- **Label noise and ambiguous tweets:** The labels of Sentiment140 were assigned automatically from emoticons such as `:)` and `:(`, not by people reading the tweets (see [Dataset](#dataset)). These emoticons were removed from the tweets afterwards, so the models never see the signal the labels are based on. Only other, less common emoticons such as `;)` remained, which are handled in preprocessing. As a result, some labels are doubtful or wrong: an ironic tweet that happened to contain a smiley is labelled positive. Such noise makes it hard for models trained on emoticon labels to reach a satisfactory performance [8]. Every model is also *evaluated* against these labels, so part of the remaining errors are probably not errors of the model, and no model can reach 100 %. As the [hard cases](#hard-cases-even-for-humans) show, even a person cannot always decide whether a tweet is positive or negative.
- **Word vectors without context:** Skip-gram and GloVe give every word exactly one vector, regardless of the sentence it appears in. *great* in "Oh great, food poisoning" looks the same as in "great day", so irony and words whose meaning depends on the rest of the tweet cannot be captured by the word vectors. The LSTM has to recover this from the word order alone. GloVe was also learned without sentiment labels, so words that are used in similar sentences, such as *good* and *bad*, can end up close together. Language models such as BERT instead compute a separate representation of each word in the context of the whole tweet (see [Outlook](#outlook)).
- **Less data:** The 100,000 tweets are a small part of the 1.6 million tweets in Sentiment140. In the study that introduced the dataset [4], classical models trained on all 1.6 million tweets reached at most 83.0 % accuracy (maximum entropy on unigrams and bigrams). These numbers were measured on a small, manually labelled test set and are therefore not directly comparable with the results here.

---

## Outlook

The two main limitations point to the next steps. To address the missing context, two kinds of models would be natural to compare on the same folds:

- **A language model pre-trained on tweets (BERTweet):** BERTweet [10] is a language model of the BERT family that was pre-trained on 850 million English tweets. Unlike GloVe, it represents each word in the context of the whole tweet, and it outperformed the general-purpose models RoBERTa-base and XLM-R-base on several tasks with tweets [10]. It continues the idea of this project: GloVe Twitter adds prior knowledge about single words from tweets, BERTweet would add prior knowledge about how words are used in a sentence.
- **Large language models without training:** Large language models such as ChatGPT can be asked directly whether a tweet is positive or negative, without any training on this dataset. Already in 2023, ChatGPT was found to rival a fine-tuned BERT model in sentiment classification, while it stayed behind specialised, fully trained models [11]. Large language models have improved considerably since then. Since such a model never sees the emoticon-based labels, comparing it with the models here would also show how often its judgement differs from these labels.

For both comparisons, the small, manually labelled test set of Sentiment140 [4] would help to separate errors of the models from errors in the labels.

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
│   ├── pretrained.py                # GloVe Twitter word vectors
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

**2. Download the GloVe Twitter vectors** (only needed for the LSTMs with GloVe): `glove.twitter.27B.zip` from the [GloVe project page](https://nlp.stanford.edu/projects/glove/), also available on [Hugging Face](https://huggingface.co/stanfordnlp/glove). Either the zip file or the extracted `glove.twitter.27B.100d.txt` can be used. It is read once on the first run. Afterwards, the vectors needed are taken from `data/processed/`, and the file is no longer required.

**3. Run the scripts** from the repository root:

```bash
python scripts/data_analysis.py
python scripts/train_classical.py
python scripts/train_lstm.py --glove-path path/to/glove.twitter.27B.zip
python scripts/summarize_results.py
```

Each training script writes one row per model and fold to `results/metrics/`. Single models can be run on their own, e.g. `python scripts/train_classical.py --models logreg nb --features tfidf` or `python scripts/train_lstm.py --embeddings trainable glove_finetuned`. Results of separate runs are collected in the same file. See `--help` of each script for all options. With `--save-models`, the trained models are stored in `models/` (not part of the repository).

---

## References

[1] Bakliwal, A., Arora, P., Madhappan, S., Kapre, N., Singh, M., & Varma, V. (2012). Mining sentiments from tweets. *Proceedings of the 3rd Workshop on Computational Approaches to Subjectivity and Sentiment Analysis*, 11–18.

[2] Tay, T. (2016). emoticon-emoji.json. GitHub Gist. https://gist.github.com/yangshun/6d456e4d4eb5a9df19bcf7ef9c5e6285

[3] Bora, N. N. (2012). Summarizing public opinions in tweets. *Journal Proceedings of CICLing 2012*, New Delhi, India.

[4] Go, A., Bhayani, R., & Huang, L. (2009). Twitter sentiment classification using distant supervision. Stanford University.

[5] Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Distributed representations of words and phrases and their compositionality. *Advances in Neural Information Processing Systems 26*.

[6] Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.

[7] Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. *Proceedings of EMNLP 2014*, 1532–1543.

[8] Liu, K.-L., Li, W.-J., & Guo, M. (2012). Emoticon smoothed language models for Twitter sentiment analysis. *Proceedings of the AAAI Conference on Artificial Intelligence*, 26(1).

[9] Tan, K. L., Lee, C. P., Anbananthen, K. S. M., & Lim, K. M. (2022). RoBERTa-LSTM: A hybrid model for sentiment analysis with transformer and recurrent neural network. *IEEE Access*, 10, 21517–21525.

[10] Nguyen, D. Q., Vu, T., & Nguyen, A. T. (2020). BERTweet: A pre-trained language model for English Tweets. *Proceedings of EMNLP 2020: System Demonstrations*, 9–14.

[11] Wang, Z., Xie, Q., Ding, Z., Feng, Y., & Xia, R. (2023). Is ChatGPT a good sentiment analyzer? A preliminary study. arXiv:2304.04339.
