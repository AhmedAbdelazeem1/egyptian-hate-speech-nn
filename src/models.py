"""Baselines and neural architectures (Keras).

Spec 3.3: trivial baseline (majority class) and a simple learned baseline.
Spec 3.4: Model A SimpleRNN, Model B LSTM, Model C GRU, trained from scratch
(no pretrained models or pretrained embeddings). Document output shapes and hand-computed
parameter counts for every layer, and compare with model.summary().
"""
from typing import Any, Dict


def majority_baseline(train_labels):
    """Return a predictor that always outputs the most frequent training class. TODO."""
    raise NotImplementedError("TODO")


def learned_baseline(config: Dict[str, Any]):
    """Build the simple learned baseline (logistic regression or one-hidden-layer MLP). TODO."""
    raise NotImplementedError("TODO")


def build_simple_rnn(config: Dict[str, Any]):
    """Model A: Embedding -> SimpleRNN -> Dropout -> Dense softmax. TODO: justify every choice."""
    raise NotImplementedError("TODO")


def build_lstm(config: Dict[str, Any]):
    """Model B: Embedding -> LSTM -> Dropout -> Dense softmax. TODO."""
    raise NotImplementedError("TODO")


def build_gru(config: Dict[str, Any]):
    """Model C: Embedding -> GRU -> Dropout -> Dense softmax. TODO."""
    raise NotImplementedError("TODO")


def count_params_by_hand(config: Dict[str, Any]) -> Dict[str, int]:
    """Per-layer parameter counts from the spec formulas, to compare with model.summary(). TODO."""
    raise NotImplementedError("TODO")


def build_model(config: Dict[str, Any]):
    """Return the model named in config['model']['name']. TODO."""
    raise NotImplementedError("TODO")
