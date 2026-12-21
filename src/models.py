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


def describe_architectures(config: Dict[str, Any]) -> str:
    """Markdown table for the report: layer, output shape, hand count, Keras count (all 3 models).

    Requires config['data']['vocab_size'] and ['num_classes'] (filled by prepare_datasets).
    """
    import copy
    formulas = {
        'simple_rnn': "units x (features + units + 1)",
        'lstm': "4 x units x (features + units + 1)",
        'gru': "3 x units x (features + units + 2)",
    }
    labels = {'simple_rnn': 'Model A - SimpleRNN', 'lstm': 'Model B - LSTM', 'gru': 'Model C - GRU'}
    hand_all = count_params_by_hand(config)
    lines = []
    for name in ('simple_rnn', 'lstm', 'gru'):
        cfg = copy.deepcopy(config)
        cfg['model']['name'] = name
        model = build_model(cfg)
        hand = hand_all[name]
        keys = ["embedding", "recurrent", "dropout", "dense"]
        lines += [f"### {labels[name]}", "",
                  "| Layer | Output shape | Hand formula | Hand count | Keras count |",
                  "|---|---|---|---:|---:|"]
        V, E, U, K = (cfg['data']['vocab_size'], cfg['model']['embedding_dim'],
                      cfg['model']['units'], cfg['data']['num_classes'])
        form = {'embedding': f"{V} x {E}", 'recurrent': f"{formulas[name]} = " + {
                    'simple_rnn': f"{U} x ({E}+{U}+1)", 'lstm': f"4 x {U} x ({E}+{U}+1)",
                    'gru': f"3 x {U} x ({E}+{U}+2)"}[name],
                'dropout': "no weights", 'dense': f"{U} x {K} + {K}"}
        for layer, key in zip(model.layers, keys):
            lines.append(f"| {layer.name} | {tuple(layer.output.shape)} | {form[key]} | "
                         f"{hand[key]:,} | {layer.count_params():,} |")
        lines.append(f"| **total** | | | **{hand['total']:,}** | **{model.count_params():,}** |")
        assert hand['total'] == model.count_params()
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    import os
    from src.train import load_config
    from src.data import prepare_datasets
    ap = argparse.ArgumentParser(description="Write hand-vs-Keras parameter tables for all 3 models")
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', default='experiments/param_counts.md')
    args = ap.parse_args()
    cfg = load_config(args.config)
    prepare_datasets(cfg, write_artifacts=False)       # fills vocab_size / num_classes
    table = describe_architectures(cfg)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write("# Hand-computed vs Keras parameter counts\n\n" + table)
    print(table)
