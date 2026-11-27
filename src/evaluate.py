"""Metrics, confusion matrix, ROC and error analysis on the held-out test set.

Spec 3.6: accuracy, confusion matrix, per-class precision/recall/F1, macro-F1,
one-vs-rest ROC/AUC, at least 20 misclassified samples grouped into failure categories,
the most common confusion and one proposed fix. The test set is used once, at the end.
"""
from typing import Any, Dict


def classification_metrics(y_true, y_prob) -> Dict[str, Any]:
    """Accuracy, per-class precision/recall/F1 and macro-F1. TODO."""
    raise NotImplementedError("TODO")


def plot_confusion_matrix(y_true, y_pred, class_names, path: str) -> None:
    """Save a confusion matrix figure. TODO."""
    raise NotImplementedError("TODO")


def plot_roc_curves(y_true, y_prob, class_names, path: str) -> None:
    """Save one-vs-rest ROC curves with AUC. TODO."""
    raise NotImplementedError("TODO")


def collect_errors(texts, y_true, y_prob, class_names, n: int = 20):
    """Return the n worst misclassified samples with predicted probabilities. TODO."""
    raise NotImplementedError("TODO")


def most_common_confusion(y_true, y_pred, class_names):
    """Find the most frequent (true, predicted) confusion pair. TODO."""
    raise NotImplementedError("TODO")


def evaluate(config_path: str) -> None:
    """Entry point: load the final model, evaluate baselines and final model on the test set. TODO."""
    raise NotImplementedError("TODO")


if __name__ == "__main__":
    # TODO: parse --config and call evaluate().
    raise NotImplementedError("TODO")
