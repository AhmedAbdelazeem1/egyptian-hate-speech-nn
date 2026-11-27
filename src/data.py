"""Data loading, cleaning, splitting and preprocessing.

Rules from the spec (3.2): stratified Train/Val/Test, fit tokenizer and encoders on the
training set only, handle imbalance, no leakage. The same preprocessing must be reused
by predict.py (no duplicated preprocessing between training and inference).
"""
from typing import Any, Dict, Tuple


def load_raw(config: Dict[str, Any]):
    """Load train and test CSVs listed in the config. TODO."""
    raise NotImplementedError("TODO")


def clean_text(text: str) -> str:
    """Normalise one Arabic comment (e.g. letter variants, diacritics, elongation). TODO: justify each step."""
    raise NotImplementedError("TODO")


def split_train_val(df, val_fraction: float, seed: int):
    """Cut a stratified validation set from the training data. TODO."""
    raise NotImplementedError("TODO")


def build_tokenizer(train_texts, vocab_size: int):
    """Fit the tokenizer / vocabulary on training texts only. TODO."""
    raise NotImplementedError("TODO")


def encode_texts(texts, tokenizer, max_len: int):
    """Turn texts into padded integer sequences of length max_len. TODO."""
    raise NotImplementedError("TODO")


def encode_labels(labels, label_to_id: Dict[str, int]):
    """One-hot encode labels using a mapping fitted on training data. TODO."""
    raise NotImplementedError("TODO")


def compute_class_weights(train_labels) -> Dict[int, float]:
    """Compute class weights from the training labels. TODO."""
    raise NotImplementedError("TODO")


def prepare_datasets(config: Dict[str, Any]) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Run the full pipeline; return train, val, test sets and the fitted preprocessing objects. TODO."""
    raise NotImplementedError("TODO")
