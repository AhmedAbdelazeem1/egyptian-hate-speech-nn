"""Baselines and neural architectures (Keras).
Matches the logic from 01_eda.ipynb and the AIE231 spec (3.4).
Includes hand-computed parameter counts to verify against model.summary().
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from tensorflow import keras
from tensorflow.keras import layers
from typing import Any, Dict

def majority_baseline(train_labels):
    """Return a predictor that always outputs the most frequent training class."""
    from collections import Counter
    counts = Counter(train_labels)
    most_frequent_class = counts.most_common(1)[0][0]
    
    class MajorityPredictor:
        def predict(self, X):
            return np.full(len(X), most_frequent_class, dtype=int)
    return MajorityPredictor()

def learned_baseline(config: Dict[str, Any]):
    """Build the simple learned baseline (TF-IDF + Logistic Regression from notebook)."""
    # Note: For a pure Keras pipeline, this returns an sklearn pipeline. 
    # In a real modular setup, we'd use a Keras MLP, but this matches your notebook exactly.
    return {
        'vectorizer': TfidfVectorizer(min_df=2),
        'classifier': LogisticRegression(max_iter=1000, class_weight='balanced')
    }

def build_simple_rnn(config: Dict[str, Any]):
    """Model A: Embedding -> SimpleRNN -> Dropout -> Dense softmax."""
    vocab_size = config['data']['vocab_size']
    embedding_dim = config['model']['embedding_dim']
    units = config['model']['units']
    dropout = config['model']['dropout']
    num_classes = config['data']['num_classes']
    
    model = keras.Sequential([
        layers.Input(shape=(config['data']['max_len'],)),
        layers.Embedding(vocab_size, embedding_dim),
        layers.SimpleRNN(units),
        layers.Dropout(dropout),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def build_lstm(config: Dict[str, Any]):
    """Model B: Embedding -> LSTM -> Dropout -> Dense softmax."""
    vocab_size = config['data']['vocab_size']
    embedding_dim = config['model']['embedding_dim']
    units = config['model']['units']
    dropout = config['model']['dropout']
    num_classes = config['data']['num_classes']
    
    model = keras.Sequential([
        layers.Input(shape=(config['data']['max_len'],)),
        layers.Embedding(vocab_size, embedding_dim),
        layers.LSTM(units),
        layers.Dropout(dropout),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def build_gru(config: Dict[str, Any]):
    """Model C: Embedding -> GRU -> Dropout -> Dense softmax."""
    vocab_size = config['data']['vocab_size']
    embedding_dim = config['model']['embedding_dim']
    units = config['model']['units']
    dropout = config['model']['dropout']
    num_classes = config['data']['num_classes']
    
    model = keras.Sequential([
        layers.Input(shape=(config['data']['max_len'],)),
        layers.Embedding(vocab_size, embedding_dim),
        layers.GRU(units),
        layers.Dropout(dropout),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def count_params_by_hand(config: Dict[str, Any]) -> Dict[str, int]:
    """Per-layer parameter counts from the spec formulas (matches notebook)."""
    vocab_size = config['data']['vocab_size']
    embedding_dim = config['model']['embedding_dim']
    units = config['model']['units']
    num_classes = config['data']['num_classes']
    
    # Formulas from spec 3.4
    emb_params = vocab_size * embedding_dim
    dense_params = units * num_classes + num_classes
    
    # RNN: units * (features + units + 1)
    rnn_params = units * (embedding_dim + units + 1)
    # LSTM: 4 * units * (features + units + 1)
    lstm_params = 4 * units * (embedding_dim + units + 1)
    # GRU: 3 * units * (features + units + 1) [Keras default]
    gru_params = 3 * units * (embedding_dim + units + 1)
    
    return {
        'embedding': emb_params,
        'dense': dense_params,
        'simple_rnn_total': emb_params + rnn_params + dense_params, # 336,709
        'lstm_total': emb_params + lstm_params + dense_params,      # 361,477
        'gru_total': emb_params + gru_params + dense_params         # 353,413
    }

def build_model(config: Dict[str, Any]):
    """Return the model named in config['model']['name']."""
    model_name = config['model']['name']
    
    if model_name == 'simple_rnn':
        return build_simple_rnn(config)
    elif model_name == 'lstm':
        return build_lstm(config)
    elif model_name == 'gru':
        return build_gru(config)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


