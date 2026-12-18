"""Data loading, cleaning, splitting and preprocessing.
Matches the logic from 01_eda.ipynb: loads CSVs, normalizes Arabic text, 
builds vocab with min_freq=2, and pads sequences to max_len=35.
"""
import os
import re
import pickle
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from typing import Any, Dict, Tuple

def load_raw(config: Dict[str, Any]):
    """Load train and test CSVs listed in the config."""
    data_dir = config['data'].get('raw_dir', 'data/raw')
    train_df = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    test_df = pd.read_csv(os.path.join(data_dir, 'test.csv'))
    text_col = 'text'
    label_col = 'label'
    return train_df, test_df, text_col, label_col

def clean_text(text: str) -> str:
    """Normalise one Arabic comment (exact logic from your notebook)."""
    if not isinstance(text, str):
        return ""
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def split_train_val(df, val_fraction: float, seed: int, text_col: str, label_col: str):
    """Cut a stratified validation set from the training data."""
    train_df, val_df = train_test_split(df, test_size=val_fraction, random_state=seed, stratify=df[label_col])
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)

def build_tokenizer(train_texts, min_freq: int = 2):
    """Fit the tokenizer / vocabulary on training texts only (min_freq=2)."""
    counter = Counter()
    for t in train_texts:
        counter.update(t.split())
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for w, c in counter.items():
        if c >= min_freq:
            word2idx[w] = len(word2idx)
    return word2idx

def encode_texts(texts, word2idx, max_len: int = 35):
    """Turn texts into padded integer sequences of length max_len."""
    encoded = []
    for text in texts:
        ids = [word2idx.get(w, 1) for w in text.split()]
        ids = ids[:max_len]
        ids = ids + [0] * (max_len - len(ids))
        encoded.append(ids)
    return np.array(encoded)

def encode_labels(labels):
    """Encode labels to 0-4 based on sorted unique classes."""
    sorted_labels = sorted(set(labels))
    label2idx = {l: i for i, l in enumerate(sorted_labels)}
    return np.array([label2idx[l] for l in labels]), label2idx

def prepare_datasets(config: Dict[str, Any]) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Run the full pipeline; return train, val, test arrays and preprocessing objects."""
    data_cfg = config['data']
    val_frac = data_cfg.get('val_fraction', 0.15)
    seed = data_cfg.get('seed', 42)
    max_len = data_cfg.get('max_len', 35)
    min_freq = data_cfg.get('min_freq', 2)
    
    train_df, test_df, text_col, label_col = load_raw(config)
    train_df['clean_text'] = train_df[text_col].apply(clean_text)
    test_df['clean_text'] = test_df[text_col].apply(clean_text)
    
    train_df, val_df = split_train_val(train_df, val_frac, seed, 'clean_text', label_col)
    word2idx = build_tokenizer(train_df['clean_text'], min_freq)
    
    X_tr = encode_texts(train_df['clean_text'], word2idx, max_len)
    X_val = encode_texts(val_df['clean_text'], word2idx, max_len)
    X_test = encode_texts(test_df['clean_text'], word2idx, max_len)
    
    y_tr, label2idx = encode_labels(train_df[label_col])
    y_val = np.array([label2idx[l] for l in val_df[label_col]])
    y_test = np.array([label2idx[l] for l in test_df[label_col]])
    
    os.makedirs('models', exist_ok=True)
    with open('models/preprocessing.pkl', 'wb') as f:
        pickle.dump({'word2idx': word2idx, 'label2idx': label2idx, 'max_len': max_len}, f)
        
    return (X_tr, y_tr), (X_val, y_val), (X_test, y_test), {'label2idx': label2idx, 'num_classes': len(label2idx)}
