from __future__ import annotations

import argparse
import inspect
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


class TweetDataset(Dataset):
    def __init__(self, csv_path: Path) -> None:
        self.data = pd.read_csv(csv_path)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> dict[str, str | int]:
        row = self.data.iloc[index]
        return {"text": str(row["text"]), "label": int(row["label_id"])}


class TweetClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout: float) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.accepts_token_type_ids = "token_type_ids" in inspect.signature(self.encoder.forward).parameters
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoder_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and self.accepts_token_type_ids:
            encoder_inputs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**encoder_inputs)
        pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))


@dataclass
class TrainConfig:
    data_dir: Path = Path("data/processed")
    output_dir: Path = Path("runs/distilbert-covid-tweets")
    model_name: str = "distilbert-base-uncased"
    max_length: int = 128
    train_batch_size: int = 32
    eval_batch_size: int = 64
    gradient_accumulation_steps: int = 2
    epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    dropout: float = 0.2
    seed: int = 42


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_label_mapping(data_dir: Path) -> dict[str, str]:
    with (data_dir / "label_mapping.json").open() as file:
        mapping = json.load(file)
    return mapping["id_to_label"]


def make_collate_fn(tokenizer: AutoTokenizer, max_length: int):
    def collate(batch: list[dict[str, str | int]]) -> dict[str, torch.Tensor]:
        texts = [str(item["text"]) for item in batch]
        labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded

    return collate


def evaluate(
    model: TweetClassifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    losses: list[float] = []
    predictions: list[int] = []
    targets: list[int] = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch)
            loss = criterion(logits, labels)

            losses.append(loss.item())
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    return (
        float(np.mean(losses)),
        accuracy_score(targets, predictions),
        f1_score(targets, predictions, average="macro"),
    )


def train(config: TrainConfig) -> None:
    seed_everything(config.seed)
    device = get_device()

    id_to_label = load_label_mapping(config.data_dir)
    num_labels = len(id_to_label)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    collate_fn = make_collate_fn(tokenizer, config.max_length)

    train_loader = DataLoader(
        TweetDataset(config.data_dir / "train.csv"),
        batch_size=config.train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        TweetDataset(config.data_dir / "valid.csv"),
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model = TweetClassifier(config.model_name, num_labels, config.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    updates_per_epoch = max(1, len(train_loader) // config.gradient_accumulation_steps)
    total_steps = updates_per_epoch * config.epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(config.output_dir / "tokenizer")
    with (config.output_dir / "train_config.json").open("w") as file:
        json.dump({key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()}, file, indent=2)

    writer = SummaryWriter(log_dir=config.output_dir / "tensorboard")
    best_valid_f1 = -1.0
    global_step = 0

    print(f"Training on device: {device}")
    for epoch in range(config.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}/{config.epochs}")

        for step, batch in enumerate(progress, start=1):
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch)
            loss = criterion(logits, labels) / config.gradient_accumulation_steps
            loss.backward()

            if step % config.gradient_accumulation_steps == 0 or step == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                train_loss = loss.item() * config.gradient_accumulation_steps
                writer.add_scalar("train/loss", train_loss, global_step)
                writer.add_scalar("train/learning_rate", scheduler.get_last_lr()[0], global_step)
                progress.set_postfix(loss=f"{train_loss:.4f}")

        valid_loss, valid_acc, valid_f1 = evaluate(model, valid_loader, criterion, device)
        writer.add_scalar("valid/loss", valid_loss, epoch + 1)
        writer.add_scalar("valid/accuracy", valid_acc, epoch + 1)
        writer.add_scalar("valid/macro_f1", valid_f1, epoch + 1)
        print(f"valid_loss={valid_loss:.4f} valid_accuracy={valid_acc:.4f} valid_macro_f1={valid_f1:.4f}")

        if valid_f1 > best_valid_f1:
            best_valid_f1 = valid_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": config.model_name,
                    "num_labels": num_labels,
                    "id_to_label": id_to_label,
                },
                config.output_dir / "best_model.pt",
            )

    writer.close()
    print(f"Best validation macro F1: {best_valid_f1:.4f}")
    print(f"Saved best checkpoint to: {config.output_dir / 'best_model.pt'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DistilBERT tweet classifier with PyTorch.")
    parser.add_argument("--data-dir", type=Path, default=TrainConfig.data_dir)
    parser.add_argument("--output-dir", type=Path, default=TrainConfig.output_dir)
    parser.add_argument("--model-name", default=TrainConfig.model_name)
    parser.add_argument("--max-length", type=int, default=TrainConfig.max_length)
    parser.add_argument("--train-batch-size", type=int, default=TrainConfig.train_batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=TrainConfig.eval_batch_size)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=TrainConfig.gradient_accumulation_steps)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--learning-rate", type=float, default=TrainConfig.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    parser.add_argument("--warmup-ratio", type=float, default=TrainConfig.warmup_ratio)
    parser.add_argument("--max-grad-norm", type=float, default=TrainConfig.max_grad_norm)
    parser.add_argument("--dropout", type=float, default=TrainConfig.dropout)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(TrainConfig(**vars(args)))


if __name__ == "__main__":
    main()
