"""Inference on raw text. Reuses preprocess_text/encode_texts from data.py (no duplicated preprocessing).

Usage: python -m src.predict "<text>"
"""
import pickle
import sys
import time
import numpy as np
from tensorflow import keras

from src.data import preprocess_text, encode_texts

_MODEL, _PRE = None, None


def _load(model_path='models/final_model.keras', pre_path='models/preprocessing.pkl'):
    """Load model and preprocessing objects once."""
    global _MODEL, _PRE
    if _MODEL is None:
        _MODEL = keras.models.load_model(model_path)
        with open(pre_path, 'rb') as f:
            _PRE = pickle.load(f)
    return _MODEL, _PRE


def predict(text: str):
    """Return (label, confidence, {label: probability}) for one raw comment."""
    model, pre = _load()
    clean = preprocess_text(text, pre.get('light_stem', False))   # same steps as training
    x = encode_texts([clean], pre['word2idx'], pre['max_len'])
    proba = model.predict(x, verbose=0)[0]
    inv = {v: k for k, v in pre['label2idx'].items()}
    probs = {str(inv[i]): float(p) for i, p in enumerate(proba)}
    best = int(np.argmax(proba))
    return str(inv[best]), float(proba[best]), probs


if __name__ == "__main__":
    t0 = time.time()
    print(predict(" ".join(sys.argv[1:])))
    print(f"time: {time.time() - t0:.3f}s (includes model load)")
