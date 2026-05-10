# Coronavirus Tweets Classification

This project trains a PyTorch/HuggingFace transformer classifier on the Kaggle
COVID-19 NLP text classification dataset.

The model uses only the tweet text (`OriginalTweet` / `Original Tweet`) as input.
The Kaggle training split is split again into train and validation sets, while the
Kaggle test split is kept as the held-out test set.

## Environment

The project is managed with `uv` and is pinned to Python 3.11-3.12 because PyTorch
support for the newest Python releases can lag behind.

```bash
uv sync
```

## Data

Download the Kaggle dataset and create train/validation/test CSV files:

```bash
uv run download-data
```

Outputs:

- `data/processed/train.csv`
- `data/processed/valid.csv`
- `data/processed/test.csv`
- `data/processed/label_mapping.json`

## Training

Train DistilBERT with a simple PyTorch classification head:

```bash
uv run train-model
```

The training script loads the encoder through `AutoModel` and the tokenizer through
`AutoTokenizer`, so the base model can be swapped:

```bash
uv run train-model --model-name microsoft/deberta-v3-small
```

Device selection is automatic:

1. Apple Metal (`mps`) for Apple Silicon Macs
2. CUDA
3. CPU

The defaults use batch size 32 with gradient accumulation of 2, giving an effective
batch size of 64. TensorBoard logs and checkpoints are written to
`runs/distilbert-covid-tweets/`.

```bash
uv run tensorboard --logdir runs/distilbert-covid-tweets/tensorboard
```

## Evaluation

Generate a held-out test classification report:

```bash
uv run evaluate-model
```

Outputs:

- `reports/test_classification_report.txt`
- `reports/test_classification_report.predictions.csv`

The report includes precision, recall, and F1 for each label, along with aggregate
metrics from scikit-learn.

## Approach And Findings

The implementation intentionally keeps the training loop explicit and readable:

- `src/covid_tweets/data.py` downloads the Kaggle dataset with `kagglehub`, normalizes
  column names, maps labels to integer IDs, and creates a stratified validation split.
- `src/covid_tweets/train.py` defines a small `TweetClassifier` module that wraps
  `AutoModel` and adds dropout plus a linear classification layer over the first
  token representation.
- `src/covid_tweets/evaluate.py` loads the best checkpoint and writes a scikit-learn
  classification report for the test split.

Recommended first run:

```bash
uv run download-data
uv run train-model --epochs 3 --learning-rate 2e-5
uv run evaluate-model
```

If validation loss is noisy, lower the learning rate to `1e-5` or increase
`--gradient-accumulation-steps`. Gradient clipping is enabled by default with
`--max-grad-norm 1.0`.

Initial DistilBERT run on Apple `mps`:

- Best validation checkpoint came from epoch 2.
- Validation loss: `0.5280`
- Validation accuracy: `0.7996`
- Validation macro F1: `0.8068`
- Held-out test accuracy: `0.7836`
- Held-out test macro F1: `0.7923`

The test classification report is written to
`reports/test_classification_report.txt`.
