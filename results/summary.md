### Best setting per model

| Approach | Model | Features / input | Accuracy (%) | F1 (%) |
|---|---|---|---|---|
| Classical ML | Logistic regression | TF-IDF, unigrams + bigrams | 78.30 ± 0.22 | 78.30 ± 0.22 |
| Classical ML | XGBoost | Bag of words, unigrams + bigrams | 77.93 ± 0.28 | 77.91 ± 0.28 |
| Classical ML | Naive Bayes | Bag of words, unigrams + bigrams | 77.34 ± 0.49 | 77.34 ± 0.48 |
| Classical ML | Random forest | TF-IDF, unigrams + bigrams | 77.02 ± 0.23 | 77.02 ± 0.23 |
| Classical ML | Decision tree | Bag of words, unigrams | 73.27 ± 0.38 | 73.25 ± 0.38 |
| Classical ML | kNN | Bag of words, unigrams | 69.89 ± 0.43 | 69.65 ± 0.41 |
| LSTM | LSTM | GloVe Twitter (fine-tuned) | 79.52 ± 0.29 | 79.52 ± 0.29 |
| LSTM | LSTM | GloVe Twitter (frozen) | 78.91 ± 0.39 | 78.91 ± 0.38 |
| LSTM | LSTM | Trainable embedding layer | 77.85 ± 0.28 | 77.85 ± 0.27 |
| LSTM | LSTM | Skip-gram embeddings (frozen) | 76.84 ± 0.26 | 76.83 ± 0.26 |

For the classical models, the feature setting is the one with the highest accuracy on the validation data; for the LSTMs, all kinds of word vectors are listed.

### Classical ML

| Model | Features / input | Folds | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | Validation accuracy (%) | Chosen settings |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | Bag of words, unigrams + bigrams | 5 | 78.31 ± 0.26 | 78.34 ± 0.26 | 78.31 ± 0.26 | 78.30 ± 0.26 | 78.19 | vocabulary=20000, C=0.3 (3×); vocabulary=20000, C=1 (1×); vocabulary=5000, C=0.3 (1×) |
| Logistic regression | TF-IDF, unigrams + bigrams | 5 | 78.30 ± 0.22 | 78.33 ± 0.21 | 78.30 ± 0.22 | 78.30 ± 0.22 | 78.29 | vocabulary=10000, C=1 (2×); vocabulary=20000, C=0.3 (2×); vocabulary=10000, C=0.3 (1×) |
| XGBoost | Bag of words, unigrams + bigrams | 5 | 77.93 ± 0.28 | 78.03 ± 0.27 | 77.93 ± 0.28 | 77.91 ± 0.28 | 77.72 | vocabulary=5000, max_depth=8, n_trees=500 (2×); vocabulary=5000, max_depth=8, n_trees=347 (1×); vocabulary=5000, max_depth=6, n_trees=495 (1×); vocabulary=5000, max_depth=8, n_trees=498 (1×) |
| XGBoost | Bag of words, unigrams | 5 | 77.73 ± 0.34 | 77.81 ± 0.33 | 77.73 ± 0.34 | 77.72 ± 0.34 | 77.62 | vocabulary=5000, max_depth=8, n_trees=434 (1×); vocabulary=5000, max_depth=8, n_trees=417 (1×); vocabulary=5000, max_depth=8, n_trees=327 (1×); vocabulary=5000, max_depth=6, n_trees=500 (1×); vocabulary=5000, max_depth=8, n_trees=499 (1×) |
| Logistic regression | TF-IDF, unigrams | 5 | 77.48 ± 0.21 | 77.50 ± 0.21 | 77.48 ± 0.21 | 77.48 ± 0.21 | 77.46 | vocabulary=20000, C=1 (4×); vocabulary=10000, C=0.3 (1×) |
| XGBoost | TF-IDF, unigrams + bigrams | 5 | 77.41 ± 0.29 | 77.52 ± 0.27 | 77.41 ± 0.29 | 77.39 ± 0.30 | 77.21 | vocabulary=5000, max_depth=6, n_trees=456 (1×); vocabulary=5000, max_depth=6, n_trees=500 (1×); vocabulary=5000, max_depth=6, n_trees=494 (1×); vocabulary=5000, max_depth=6, n_trees=496 (1×); vocabulary=5000, max_depth=8, n_trees=408 (1×) |
| Naive Bayes | Bag of words, unigrams + bigrams | 5 | 77.34 ± 0.49 | 77.35 ± 0.49 | 77.34 ± 0.49 | 77.34 ± 0.48 | 77.22 | vocabulary=20000, alpha=1 (2×); vocabulary=20000, alpha=3 (2×); vocabulary=10000, alpha=3 (1×) |
| Logistic regression | Bag of words, unigrams | 5 | 77.30 ± 0.25 | 77.32 ± 0.25 | 77.30 ± 0.25 | 77.30 ± 0.25 | 77.20 | vocabulary=20000, C=0.3 (3×); vocabulary=20000, C=0.1 (1×); vocabulary=5000, C=0.3 (1×) |
| Random forest | Bag of words, unigrams + bigrams | 5 | 77.17 ± 0.29 | 77.17 ± 0.28 | 77.17 ± 0.29 | 77.17 ± 0.29 | 77.04 | vocabulary=5000, min_samples_leaf=2 |
| XGBoost | TF-IDF, unigrams | 5 | 77.15 ± 0.23 | 77.24 ± 0.22 | 77.15 ± 0.23 | 77.13 ± 0.23 | 76.97 | vocabulary=5000, max_depth=8, n_trees=461 (1×); vocabulary=5000, max_depth=8, n_trees=363 (1×); vocabulary=5000, max_depth=6, n_trees=482 (1×); vocabulary=5000, max_depth=8, n_trees=447 (1×); vocabulary=5000, max_depth=4, n_trees=500 (1×) |
| Random forest | TF-IDF, unigrams + bigrams | 5 | 77.02 ± 0.23 | 77.03 ± 0.23 | 77.02 ± 0.23 | 77.02 ± 0.23 | 77.15 | vocabulary=5000, min_samples_leaf=2 (4×); vocabulary=5000, min_samples_leaf=1 (1×) |
| Naive Bayes | TF-IDF, unigrams + bigrams | 5 | 77.01 ± 0.35 | 77.04 ± 0.36 | 77.01 ± 0.35 | 77.01 ± 0.35 | 76.84 | vocabulary=20000, alpha=10 (3×); vocabulary=20000, alpha=3 (1×); vocabulary=10000, alpha=10 (1×) |
| Random forest | Bag of words, unigrams | 5 | 76.87 ± 0.22 | 76.87 ± 0.22 | 76.87 ± 0.22 | 76.87 ± 0.22 | 76.88 | vocabulary=5000, min_samples_leaf=2 |
| Random forest | TF-IDF, unigrams | 5 | 76.63 ± 0.17 | 76.64 ± 0.16 | 76.63 ± 0.17 | 76.63 ± 0.17 | 76.63 | vocabulary=5000, min_samples_leaf=2 (4×); vocabulary=5000, min_samples_leaf=1 (1×) |
| Naive Bayes | Bag of words, unigrams | 5 | 76.46 ± 0.44 | 76.47 ± 0.45 | 76.46 ± 0.44 | 76.45 ± 0.44 | 76.42 | vocabulary=10000, alpha=10 (2×); vocabulary=20000, alpha=1 (1×); vocabulary=20000, alpha=10 (1×); vocabulary=20000, alpha=3 (1×) |
| Naive Bayes | TF-IDF, unigrams | 5 | 76.24 ± 0.38 | 76.28 ± 0.39 | 76.24 ± 0.38 | 76.23 ± 0.38 | 76.07 | vocabulary=10000, alpha=10 (2×); vocabulary=5000, alpha=10 (1×); vocabulary=20000, alpha=3 (1×); vocabulary=20000, alpha=10 (1×) |
| Decision tree | Bag of words, unigrams + bigrams | 5 | 73.34 ± 0.48 | 73.38 ± 0.47 | 73.34 ± 0.48 | 73.33 ± 0.48 | 73.26 | vocabulary=5000, min_samples_leaf=20 |
| Decision tree | Bag of words, unigrams | 5 | 73.27 ± 0.38 | 73.32 ± 0.37 | 73.27 ± 0.38 | 73.25 ± 0.38 | 73.27 | vocabulary=5000, min_samples_leaf=20 |
| Decision tree | TF-IDF, unigrams | 5 | 71.51 ± 0.48 | 71.52 ± 0.48 | 71.51 ± 0.48 | 71.51 ± 0.48 | 71.77 | vocabulary=5000, min_samples_leaf=20 (4×); vocabulary=5000, min_samples_leaf=50 (1×) |
| Decision tree | TF-IDF, unigrams + bigrams | 5 | 71.48 ± 0.53 | 71.50 ± 0.52 | 71.48 ± 0.53 | 71.47 ± 0.53 | 71.70 | vocabulary=5000, min_samples_leaf=20 (3×); vocabulary=5000, min_samples_leaf=50 (2×) |
| kNN | Bag of words, unigrams | 5 | 69.89 ± 0.43 | 70.56 ± 0.66 | 69.89 ± 0.43 | 69.65 ± 0.41 | 69.88 | vocabulary=20000, n_neighbors=49 (3×); vocabulary=20000, n_neighbors=35 (2×) |
| kNN | Bag of words, unigrams + bigrams | 5 | 68.67 ± 0.47 | 69.65 ± 0.45 | 68.67 ± 0.47 | 68.27 ± 0.62 | 68.63 | vocabulary=20000, n_neighbors=49 (2×); vocabulary=5000, n_neighbors=35 (1×); vocabulary=10000, n_neighbors=49 (1×); vocabulary=5000, n_neighbors=21 (1×) |
| kNN | TF-IDF, unigrams + bigrams | 5 | 66.99 ± 2.68 | 67.40 ± 3.19 | 66.99 ± 2.68 | 66.83 ± 2.51 | 67.35 | vocabulary=20000, n_neighbors=49 (3×); vocabulary=5000, n_neighbors=5 (2×) |
| kNN | TF-IDF, unigrams | 5 | 66.09 ± 4.54 | 67.65 ± 3.74 | 66.09 ± 4.54 | 65.13 ± 5.56 | 66.35 | vocabulary=20000, n_neighbors=49 (3×); vocabulary=5000, n_neighbors=3 (2×) |

### LSTM

| Model | Features / input | Folds | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | Validation accuracy (%) | Chosen settings |
|---|---|---|---|---|---|---|---|---|
| LSTM | GloVe Twitter (fine-tuned) | 5 | 79.52 ± 0.29 | 79.54 ± 0.30 | 79.52 ± 0.29 | 79.52 ± 0.29 | 79.50 | vocabulary=20000, dropout=0.4 (3×); vocabulary=5000, dropout=0.4 (2×) |
| LSTM | GloVe Twitter (frozen) | 5 | 78.91 ± 0.39 | 78.93 ± 0.40 | 78.91 ± 0.39 | 78.91 ± 0.38 | 79.05 | vocabulary=20000, dropout=0.4 (4×); vocabulary=5000, dropout=0.4 (1×) |
| LSTM | Trainable embedding layer | 5 | 77.85 ± 0.28 | 77.88 ± 0.28 | 77.85 ± 0.28 | 77.85 ± 0.27 | 77.93 | vocabulary=5000, dropout=0.4 (2×); vocabulary=5000, dropout=0 (1×); vocabulary=20000, dropout=0 (1×); vocabulary=20000, dropout=0.4 (1×) |
| LSTM | Skip-gram embeddings (frozen) | 5 | 76.84 ± 0.26 | 76.85 ± 0.25 | 76.84 ± 0.26 | 76.83 ± 0.26 | 76.65 | vocabulary=5000, dropout=0.4 (3×); vocabulary=20000, dropout=0 (1×); vocabulary=20000, dropout=0.4 (1×) |

Mean ± standard deviation over the test folds. Precision, recall and F1 are macro averages over both classes.
Chosen settings: the values selected on the validation data in each fold (vocabulary = number of most frequent words, and of word pairs if used; for the LSTMs, the number of words with their own id).
