from __future__ import annotations

import argparse
import json
from pathlib import Path

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split


DATASET = "datatattle/covid-19-nlp-text-classification"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="latin1")


def find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    normalized = {column.lower().replace(" ", "").replace("_", ""): column for column in df.columns}
    for candidate in candidates:
        key = candidate.lower().replace(" ", "").replace("_", "")
        if key in normalized:
            return normalized[key]
    raise ValueError(f"Could not find any of {candidates} in columns: {list(df.columns)}")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    text_col = find_column(df, ("Original Tweet", "OriginalTweet"))
    label_col = find_column(df, ("Label", "Sentiment"))

    data = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    data = data.dropna(subset=["text", "label"]).copy()
    data["text"] = data["text"].astype(str)
    data["label"] = data["label"].astype(str)
    return data


def locate_dataset_files(dataset_dir: Path) -> tuple[Path, Path]:
    csv_files = list(dataset_dir.glob("*.csv"))
    train_candidates = [path for path in csv_files if "train" in path.name.lower()]
    test_candidates = [path for path in csv_files if "test" in path.name.lower()]

    if not train_candidates or not test_candidates:
        raise FileNotFoundError(f"Expected train and test CSV files in {dataset_dir}")

    return train_candidates[0], test_candidates[0]


def prepare_data(output_dir: Path, valid_size: float, seed: int) -> None:
    dataset_dir = Path(kagglehub.dataset_download(DATASET))
    train_path, test_path = locate_dataset_files(dataset_dir)

    train_df = standardize_columns(read_csv(train_path))
    test_df = standardize_columns(read_csv(test_path))

    labels = sorted(train_df["label"].unique())
    label_to_id = {label: index for index, label in enumerate(labels)}

    train_df["label_id"] = train_df["label"].map(label_to_id)
    test_df["label_id"] = test_df["label"].map(label_to_id)
    test_df = test_df.dropna(subset=["label_id"]).copy()
    test_df["label_id"] = test_df["label_id"].astype(int)

    train_split, valid_split = train_test_split(
        train_df,
        test_size=valid_size,
        random_state=seed,
        stratify=train_df["label_id"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_split.to_csv(output_dir / "train.csv", index=False)
    valid_split.to_csv(output_dir / "valid.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    with (output_dir / "label_mapping.json").open("w") as file:
        json.dump({"label_to_id": label_to_id, "id_to_label": {str(v): k for k, v in label_to_id.items()}}, file, indent=2)

    print(f"Downloaded Kaggle data to: {dataset_dir}")
    print(f"Wrote train/valid/test splits to: {output_dir}")
    print(f"Labels: {label_to_id}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and split the Kaggle coronavirus tweets dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--valid-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_data(args.output_dir, args.valid_size, args.seed)


if __name__ == "__main__":
    main()
