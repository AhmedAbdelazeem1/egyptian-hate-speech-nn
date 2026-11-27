"""Download the Egyptian Arabic hate speech dataset into data/raw/ as CSV files.

Source: https://huggingface.co/datasets/IbrahimAmin/egyptian-arabic-hate-speech (MIT)
Usage:  python data/download_data.py
"""
import io
from pathlib import Path

import pandas as pd
import requests

DATASET = "IbrahimAmin/egyptian-arabic-hate-speech"
URL = "https://huggingface.co/api/datasets/{dataset}/parquet/default/{split}/0.parquet"
SPLITS = ("train", "test")
OUT_DIR = Path(__file__).resolve().parent / "raw"


def download_split(split: str) -> pd.DataFrame:
    """Download one split of the dataset and return it as a DataFrame."""
    response = requests.get(URL.format(dataset=DATASET, split=split), timeout=60, allow_redirects=True)
    response.raise_for_status()
    return pd.read_parquet(io.BytesIO(response.content))


def main() -> None:
    """Download all splits and write them to data/raw/<split>.csv."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        df = download_split(split)
        path = OUT_DIR / f"{split}.csv"
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"{split}: {len(df)} rows, columns={list(df.columns)} -> {path}")


if __name__ == "__main__":
    main()
