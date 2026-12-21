"""Data loading, cleaning, splitting and preprocessing (leak-free).

Config keys used (config['data']): raw_dir, text_col, label_col, val_fraction,
seed, max_len, min_freq, artifacts_dir, light_stem (optional, default false).
"""
import os
import re
import pickle
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from typing import Any, Dict, Tuple

# Arabic diacritics (tashkeel) + tatweel
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


def load_raw(config: Dict[str, Any]):
    """Load train and test CSVs; paths and column names come from the config."""
    d = config['data']
    data_dir = d.get('raw_dir', 'data/raw')
    train_df = pd.read_csv(os.path.join(data_dir, d.get('train_file', 'train.csv')))
    test_df = pd.read_csv(os.path.join(data_dir, d.get('test_file', 'test.csv')))
    return train_df, test_df, d.get('text_col', 'text'), d.get('label_col', 'label')


def clean_text(text: str) -> str:
    """Normalise one Arabic comment (shared by training AND inference)."""
    if not isinstance(text, str):
        return ""
    text = _DIACRITICS.sub("", text)              # strip tashkeel/tatweel BEFORE punctuation removal
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)    # collapse elongation: هههههه -> هه
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Optional light stemming: Arabic attaches the article/conjunction to the word, so inflected
# forms of one insult look like different tokens (high OOV rate). Used only when
# config['data']['light_stem'] is true (a candidate fix tested on validation, see report).
_CLITICS = ("وال", "بال", "كال", "فال", "لل", "ال")


def light_stem(text: str) -> str:
    """Strip a leading article/conjunction clitic from each word (keeps >= 3 remaining letters)."""
    out = []
    for w in text.split():
        for p in _CLITICS:
            if w.startswith(p) and len(w) - len(p) >= 3:
                w = w[len(p):]
                break
        else:
            if w.startswith("و") and len(w) >= 5:
                w = w[1:]
        out.append(w)
    return " ".join(out)


def preprocess_text(text: str, stem: bool = False) -> str:
    """clean_text (+ optional light_stem). The ONE function training and inference both call."""
    t = clean_text(text)
    return light_stem(t) if stem else t


def remove_duplicates(train_df, test_df, label_col: str):
    """Drop duplicate texts in train, and drop train rows that also appear in test."""
    n0 = len(train_df)
    conflicts = (train_df.groupby('clean_text')[label_col].nunique() > 1).sum()
    train_df = train_df.drop_duplicates(subset='clean_text', keep='first')
    n_dup = n0 - len(train_df)
    overlap = train_df['clean_text'].isin(set(test_df['clean_text']))
    train_df = train_df[~overlap]
    stats = {'train_duplicates_removed': n_dup,
             'conflicting_label_texts': int(conflicts),
             'train_test_overlap_removed': int(overlap.sum())}
    print("Dedup stats:", stats)
    return train_df.reset_index(drop=True), stats


def split_train_val(df, val_fraction: float, seed: int, label_col: str):
    """Stratified validation split from the training data."""
    tr, va = train_test_split(df, test_size=val_fraction, random_state=seed,
                              stratify=df[label_col])
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def build_tokenizer(train_texts, min_freq: int = 2):
    """Fit vocabulary on TRAIN texts only."""
    counter = Counter()
    for t in train_texts:
        counter.update(t.split())
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for w, c in counter.items():
        if c >= min_freq:
            word2idx[w] = len(word2idx)
    return word2idx


def encode_texts(texts, word2idx, max_len: int = 35):
    """Turn cleaned texts into padded integer sequences (post-padding with 0)."""
    out = np.zeros((len(texts), max_len), dtype=np.int32)
    for i, text in enumerate(texts):
        ids = [word2idx.get(w, 1) for w in text.split()][:max_len]
        out[i, :len(ids)] = ids
    return out


def encode_labels(labels, label2idx=None):
    """Encode labels to 0..K-1. Fit the mapping on train, reuse it for val/test."""
    if label2idx is None:
        label2idx = {l: i for i, l in enumerate(sorted(set(labels)))}
    return np.array([label2idx[l] for l in labels]), label2idx


def get_class_weights(y_train) -> Dict[int, float]:
    """Balanced class weights computed from the training labels only."""
    classes = np.unique(y_train)
    w = compute_class_weight('balanced', classes=classes, y=y_train)
    return {int(c): float(x) for c, x in zip(classes, w)}


def prepare_datasets(config: Dict[str, Any], write_artifacts: bool = True) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Full pipeline. Also writes vocab_size / num_classes back into the config.

    Every fitted object (vocabulary, label map, class weights) is fitted on the
    TRAIN split only. With write_artifacts=False the preprocessing pickle in
    artifacts_dir is left untouched (used by evaluate.py so that scoring never
    rewrites the files the demo depends on).
    """
    d = config['data']
    train_df, test_df, text_col, label_col = load_raw(config)
    stem = bool(d.get('light_stem', False))
    train_df['clean_text'] = train_df[text_col].apply(lambda t: preprocess_text(t, stem))
    test_df['clean_text'] = test_df[text_col].apply(lambda t: preprocess_text(t, stem))

    train_df, dedup_stats = remove_duplicates(train_df, test_df, label_col)
    train_df, val_df = split_train_val(train_df, d.get('val_fraction', 0.15),
                                       d.get('seed', 42), label_col)

    max_len = d.get('max_len', 35)
    word2idx = build_tokenizer(train_df['clean_text'], d.get('min_freq', 2))
    X_tr = encode_texts(train_df['clean_text'], word2idx, max_len)
    X_val = encode_texts(val_df['clean_text'], word2idx, max_len)
    X_test = encode_texts(test_df['clean_text'], word2idx, max_len)

    y_tr, label2idx = encode_labels(train_df[label_col])
    y_val, _ = encode_labels(val_df[label_col], label2idx)
    y_test, _ = encode_labels(test_df[label_col], label2idx)

    # derive, don't hard-code
    d['vocab_size'] = len(word2idx)
    d['num_classes'] = len(label2idx)

    if write_artifacts:
        art_dir = d.get('artifacts_dir', 'models')
        os.makedirs(art_dir, exist_ok=True)
        with open(os.path.join(art_dir, 'preprocessing.pkl'), 'wb') as f:
            pickle.dump({'word2idx': word2idx, 'label2idx': label2idx, 'max_len': max_len,
                         'light_stem': stem}, f)

    info = {'label2idx': label2idx, 'num_classes': len(label2idx),
            'vocab_size': len(word2idx), 'class_weights': get_class_weights(y_tr),
            'dedup_stats': dedup_stats,
            'train_texts': train_df['clean_text'].tolist(),
            'val_texts': val_df['clean_text'].tolist(),
            'test_texts': test_df['clean_text'].tolist(),
            'test_raw_texts': test_df[text_col].astype(str).tolist()}
    return (X_tr, y_tr), (X_val, y_val), (X_test, y_test), info
