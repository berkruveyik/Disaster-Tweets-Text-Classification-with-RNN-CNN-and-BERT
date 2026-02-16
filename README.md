# Natural Language Processing with Disaster Tweets

This project builds and compares multiple NLP models to classify whether a tweet is about a real disaster (`1`) or not (`0`).

The full workflow is implemented in:

- `Natural_Language_Processing_with_Disaster_Tweets.ipynb`
- `Natural_Language_Processing_with_Disaster_Tweets-en.ipynb`

## Notebook Language Versions

This repository includes two notebook versions so different audiences can use the same project content:

- `Natural_Language_Processing_with_Disaster_Tweets.ipynb` -> Turkish markdown explanations
- `Natural_Language_Processing_with_Disaster_Tweets-en.ipynb` -> English markdown explanations

Both notebooks follow the same project flow and experiments; the main difference is the explanation language in markdown cells.

A trained model artifact is also included:

- `model_4.keras`

## Try the Model

If you want to test the classifier without running the notebook locally, use the Hugging Face Space:

- [Disaster Tweets Classification Demo](https://huggingface.co/spaces/berkeruveyik/Disaster_Tweets_classification)

## Project Objective

Social media posts are noisy but useful for crisis detection.  
The objective is to automatically identify disaster-related tweets from short text inputs.

## Dataset

Source: Kaggle - *Natural Language Processing with Disaster Tweets*  
Files used: `train.csv`, `test.csv` (downloaded inside the notebook)

- Training samples: `7,613`
- Test samples: `3,263`
- Total samples: `10,876`
- Class balance (train):
  - `0` (not disaster): `4,342` (`57.03%`)
  - `1` (disaster): `3,271` (`42.97%`)
- Validation split: `10%` from train (`762` samples), with `random_state=42`

## Preprocessing and Input Pipelines

- Text shuffled with fixed seed for reproducibility.
- Token-level vectorization:
  - `max_vocab_length = 10000`
  - `max_length = 20`
- Character-level pipeline for one model:
  - 95th percentile char length: `140`
  - Character vocabulary size: `64`
- `tf.data` pipelines with `batch(64)` and `prefetch(tf.data.AUTOTUNE)`.

## Models and Why They Were Used

### Model 0 - TF-IDF + Multinomial Naive Bayes (Baseline)
Why: fast, strong classical baseline for sparse text; helps measure whether deep learning adds value.

### Model 1 - Bidirectional LSTM
Why: captures sequential context from both left and right directions in tweets.

### Model 2 - Conv1D (Token Embeddings)
Why: learns local n-gram patterns efficiently; often faster than recurrent layers.

### Model 3 - Conv1D (Character Embeddings)
Why: robust to misspellings, hashtags, and noisy social-media tokens by modeling character patterns.

### Model 4 - Pretrained BERT Classifier (`bert_tiny_en_uncased`)
Why: transfer learning from a pretrained language model improves semantic understanding and generalization.

## Training Setup

- Epochs: `5` (with EarlyStopping `patience=3`)
- Optimizer:
  - Adam (baseline deep models)
  - Adam `5e-5` for BERT
- Loss:
  - Binary crossentropy (BERT and CNN models)
  - Binary crossentropy with label smoothing (`0.2`) for BiLSTM
- Checkpoints saved using `ModelCheckpoint` (best `val_accuracy`)

## Results

All metrics below come from the notebook validation set (`762` samples).  
`accuracy` is shown in `%`; other metrics are converted to `%` for consistency.

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|
| Model 0 - TF-IDF + Naive Bayes | 79.27 | 81.11 | 79.27 | 78.62 |
| Model 1 - Bidirectional LSTM | 75.59 | 77.73 | 75.59 | 74.62 |
| Model 2 - Conv1D (Token) | 76.90 | 76.91 | 76.90 | 76.79 |
| Model 3 - Conv1D (Character) | 76.38 | 76.34 | 76.38 | 76.33 |
| Model 4 - BERT Tiny | **81.36** | **81.64** | **81.36** | **81.20** |

### Inference Speed Snapshot

- Baseline (Model 0): `0.0000177 s/pred`
- BERT Tiny (Model 4): `0.0021267 s/pred`
- BERT Tiny is approximately `120x` slower per prediction than the baseline.

## Conclusion

- Best validation quality: **Model 4 (BERT Tiny)**.
- Best speed: **Model 0 (Naive Bayes baseline)**.
- Practical deployment choice depends on the quality-speed tradeoff.

## Final Collected Scores (Overall)

Overall Score is computed as the average of `Accuracy`, `Precision`, `Recall`, and `F1` (all in `%`).

| Rank | Model | Overall Score (%) |
|---:|---|---:|
| 1 | Model 4 - BERT Tiny | **81.39** |
| 2 | Model 0 - TF-IDF + Naive Bayes | 79.57 |
| 3 | Model 2 - Conv1D (Token) | 76.88 |
| 4 | Model 3 - Conv1D (Character) | 76.36 |
| 5 | Model 1 - Bidirectional LSTM | 75.88 |
