"""Baselines and neural architectures (Keras) with hand parameter counts.

Config keys: data.{vocab_size,max_len,num_classes}; model.{name,embedding_dim,
units,dropout,mask_zero,activation_note}. vocab_size/num_classes are filled by
data.prepare_datasets().
"""
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from tensorflow import keras
from tensorflow.keras import layers
from typing import Any, Dict, List


def majority_baseline(train_labels):
    """Predictor that always outputs the most frequent training class."""
    most_frequent = Counter(train_labels).most_common(1)[0][0]

    class MajorityPredictor:
        def predict(self, X):
            return np.full(len(X), most_frequent, dtype=int)
    return MajorityPredictor()


def learned_baseline(config: Dict[str, Any] = None):
    """TF-IDF + class-balanced logistic regression (fit on train texts only)."""
    return {'vectorizer': TfidfVectorizer(min_df=2),
            'classifier': LogisticRegression(max_iter=1000, class_weight='balanced')}


def _build(rnn_layer_fn, config: Dict[str, Any]):
    d, m = config['data'], config['model']
    return keras.Sequential([
        layers.Input(shape=(d['max_len'],)),
        layers.Embedding(d['vocab_size'], m['embedding_dim'],
                         mask_zero=m.get('mask_zero', True)),
        rnn_layer_fn(m['units']),
        layers.Dropout(m['dropout']),
        layers.Dense(d['num_classes'], activation='softmax'),
    ])


def build_simple_rnn(config): return _build(layers.SimpleRNN, config)   # Model A
def build_lstm(config):       return _build(layers.LSTM, config)        # Model B
def build_gru(config):        return _build(layers.GRU, config)         # Model C


def build_model(config: Dict[str, Any]):
    """Return the model named in config['model']['name']."""
    builders = {'simple_rnn': build_simple_rnn, 'lstm': build_lstm, 'gru': build_gru}
    name = config['model']['name']
    if name not in builders:
        raise ValueError(f"Unknown model name: {name}")
    return builders[name](config)


def compile_model(model, config: Dict[str, Any]):
    """Compile with optimizer chosen in config; clipnorm guards exploding gradients."""
    t = config['train']
    opts = {'sgd': lambda: keras.optimizers.SGD(t['lr'], clipnorm=t.get('clipnorm', 1.0)),
            'sgd_momentum': lambda: keras.optimizers.SGD(t['lr'], momentum=0.9, clipnorm=t.get('clipnorm', 1.0)),
            'adam': lambda: keras.optimizers.Adam(t['lr'], clipnorm=t.get('clipnorm', 1.0))}
    model.compile(optimizer=opts[t.get('optimizer', 'adam')](),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def count_params_by_hand(config: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    """Per-layer hand counts for all three models (spec 3.4 formulas)."""
    V = config['data']['vocab_size']; K = config['data']['num_classes']
    E = config['model']['embedding_dim']; U = config['model']['units']
    emb, dense = V * E, U * K + K
    rnn = {'simple_rnn': U * (E + U + 1),
           'lstm': 4 * U * (E + U + 1),
           'gru': 3 * U * (E + U + 2)}          # Keras GRU: reset_after=True -> +2
    return {n: {'embedding': emb, 'recurrent': r, 'dropout': 0, 'dense': dense,
                'total': emb + r + dense} for n, r in rnn.items()}


def verify_params(model, config: Dict[str, Any]) -> None:
    """Assert hand count == model.count_params() and print per-layer table."""
    name = config['model']['name']
    hand = count_params_by_hand(config)[name]
    print(f"{'layer':<22}{'output shape':<22}{'params'}")
    for l in model.layers:
        print(f"{l.name:<22}{str(l.output.shape):<22}{l.count_params()}")
    print("hand:", hand)
    assert hand['total'] == model.count_params(), \
        f"Mismatch: hand={hand['total']} keras={model.count_params()}"
    print("OK: hand count matches model.summary()")
