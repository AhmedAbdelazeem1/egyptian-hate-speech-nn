"""Inference on raw input.

Spec 3.7: take one raw text, apply exactly the same preprocessing as training (import it
from src/data.py), and return the predicted class with its confidence. Also measure
inference time per sample and model size on disk.
"""
from typing import Dict


def load_artifacts(model_dir: str = "models"):
    """Load the saved model and every preprocessing object it needs. TODO."""
    raise NotImplementedError("TODO")


def predict(text: str, artifacts=None) -> Dict[str, object]:
    """Return {'label': str, 'confidence': float, 'probabilities': dict} for one raw text. TODO."""
    raise NotImplementedError("TODO")


def benchmark(n_samples: int = 100) -> Dict[str, float]:
    """Measure mean inference time per sample and model size on disk. TODO."""
    raise NotImplementedError("TODO")


if __name__ == "__main__":
    # TODO: simple command-line entry point.
    raise NotImplementedError("TODO")
