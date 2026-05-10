from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from covid_tweets.train import TweetClassifier, TweetDataset, get_device, make_collate_fn


def evaluate_checkpoint(data_path: Path, checkpoint_path: Path, output_path: Path, batch_size: int, max_length: int) -> None:
    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    id_to_label = {int(key): value for key, value in checkpoint["id_to_label"].items()}

    tokenizer_dir = checkpoint_path.parent / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir if tokenizer_dir.exists() else checkpoint["model_name"])
    model = TweetClassifier(checkpoint["model_name"], checkpoint["num_labels"], dropout=0.0)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    dataset = TweetDataset(data_path)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer, max_length),
    )

    predictions: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="evaluate"):
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch)
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    labels = sorted(id_to_label)
    target_names = [id_to_label[label] for label in labels]
    report = classification_report(targets, predictions, labels=labels, target_names=target_names, digits=4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report)

    predictions_df = pd.DataFrame(
        {
            "text": dataset.data["text"],
            "label": [id_to_label[target] for target in targets],
            "prediction": [id_to_label[prediction] for prediction in predictions],
        }
    )
    predictions_df.to_csv(output_path.with_suffix(".predictions.csv"), index=False)

    print(report)
    print(f"Wrote report to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint and print a classification report.")
    parser.add_argument("--data-path", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--checkpoint-path", type=Path, default=Path("runs/distilbert-covid-tweets/best_model.pt"))
    parser.add_argument("--output-path", type=Path, default=Path("reports/test_classification_report.txt"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_checkpoint(args.data_path, args.checkpoint_path, args.output_path, args.batch_size, args.max_length)


if __name__ == "__main__":
    main()
