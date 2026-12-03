### Classical ML

| Model | Features / input | Folds | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---|---|---|---|---|---|
| Logistic regression | TF-IDF, unigrams + bigrams | 5 | 78.27 ± 0.25 | 78.29 ± 0.24 | 78.27 ± 0.25 | 78.26 ± 0.25 |
| Logistic regression | Bag of words, unigrams + bigrams | 5 | 77.89 ± 0.16 | 77.92 ± 0.16 | 77.89 ± 0.16 | 77.88 ± 0.16 |
| Logistic regression | TF-IDF, unigrams | 5 | 77.32 ± 0.22 | 77.33 ± 0.22 | 77.32 ± 0.22 | 77.32 ± 0.22 |
| Logistic regression | Bag of words, unigrams | 5 | 77.18 ± 0.25 | 77.20 ± 0.25 | 77.18 ± 0.25 | 77.18 ± 0.25 |
| Naive Bayes | Bag of words, unigrams + bigrams | 5 | 77.15 ± 0.44 | 77.15 ± 0.44 | 77.15 ± 0.44 | 77.15 ± 0.44 |
| Random forest | TF-IDF, unigrams + bigrams | 5 | 76.94 ± 0.19 | 76.94 ± 0.20 | 76.94 ± 0.19 | 76.94 ± 0.19 |
| Random forest | TF-IDF, unigrams | 5 | 76.62 ± 0.20 | 76.62 ± 0.20 | 76.62 ± 0.20 | 76.61 ± 0.20 |
| Naive Bayes | TF-IDF, unigrams + bigrams | 5 | 76.58 ± 0.43 | 76.58 ± 0.43 | 76.58 ± 0.43 | 76.58 ± 0.43 |
| Random forest | Bag of words, unigrams + bigrams | 5 | 76.37 ± 0.22 | 76.39 ± 0.22 | 76.37 ± 0.22 | 76.37 ± 0.22 |
| Naive Bayes | Bag of words, unigrams | 5 | 76.29 ± 0.40 | 76.29 ± 0.40 | 76.29 ± 0.40 | 76.29 ± 0.40 |
| Random forest | Bag of words, unigrams | 5 | 76.02 ± 0.34 | 76.05 ± 0.35 | 76.02 ± 0.34 | 76.01 ± 0.34 |
| Naive Bayes | TF-IDF, unigrams | 5 | 75.74 ± 0.44 | 75.74 ± 0.44 | 75.74 ± 0.44 | 75.74 ± 0.44 |
| XGBoost | Bag of words, unigrams + bigrams | 5 | 75.39 ± 0.46 | 75.53 ± 0.61 | 75.39 ± 0.46 | 75.36 ± 0.43 |
| XGBoost | TF-IDF, unigrams + bigrams | 5 | 75.20 ± 0.52 | 75.42 ± 0.61 | 75.20 ± 0.52 | 75.14 ± 0.51 |
| XGBoost | Bag of words, unigrams | 5 | 75.09 ± 0.47 | 75.15 ± 0.57 | 75.09 ± 0.47 | 75.07 ± 0.44 |
| XGBoost | TF-IDF, unigrams | 5 | 74.94 ± 0.44 | 75.02 ± 0.53 | 74.94 ± 0.44 | 74.92 ± 0.41 |
| Decision tree | Bag of words, unigrams | 5 | 71.05 ± 0.46 | 71.06 ± 0.47 | 71.05 ± 0.46 | 71.05 ± 0.46 |
| Decision tree | Bag of words, unigrams + bigrams | 5 | 71.04 ± 0.32 | 71.04 ± 0.32 | 71.04 ± 0.32 | 71.03 ± 0.32 |
| Decision tree | TF-IDF, unigrams + bigrams | 5 | 70.56 ± 0.25 | 70.57 ± 0.25 | 70.56 ± 0.25 | 70.56 ± 0.25 |
| Decision tree | TF-IDF, unigrams | 5 | 70.39 ± 0.30 | 70.39 ± 0.30 | 70.39 ± 0.30 | 70.39 ± 0.30 |
| kNN (k=3) | TF-IDF, unigrams + bigrams | 5 | 63.94 ± 0.40 | 65.90 ± 0.38 | 63.94 ± 0.40 | 62.79 ± 0.46 |
| kNN (k=3) | Bag of words, unigrams + bigrams | 5 | 63.41 ± 0.52 | 66.45 ± 0.45 | 63.41 ± 0.52 | 61.63 ± 0.64 |
| kNN (k=3) | Bag of words, unigrams | 5 | 61.83 ± 0.40 | 66.78 ± 0.43 | 61.83 ± 0.40 | 58.79 ± 0.52 |
| kNN (k=3) | TF-IDF, unigrams | 5 | 61.58 ± 0.24 | 65.21 ± 0.22 | 61.58 ± 0.24 | 59.15 ± 0.32 |

### LSTM

| Model | Features / input | Folds | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---|---|---|---|---|---|
| LSTM | Trainable embedding layer | 5 | 77.84 ± 0.25 | 77.86 ± 0.25 | 77.84 ± 0.25 | 77.83 ± 0.25 |
| Bidirectional LSTM | Trainable embedding layer | 5 | 77.82 ± 0.22 | 77.84 ± 0.24 | 77.82 ± 0.22 | 77.82 ± 0.22 |
| LSTM | Skip-gram embeddings (frozen) | 5 | 76.56 ± 0.54 | 76.74 ± 0.43 | 76.56 ± 0.54 | 76.52 ± 0.57 |
| Bidirectional LSTM | Skip-gram embeddings (frozen) | 5 | 76.35 ± 0.65 | 76.53 ± 0.55 | 76.35 ± 0.65 | 76.31 ± 0.69 |

Mean ± standard deviation over the test folds. Precision, recall and F1 are macro averages over both classes.
