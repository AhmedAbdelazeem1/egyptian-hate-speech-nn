"""Both required baselines (spec 3.3): majority class and TF-IDF + logistic regression.

Usage: python -m src.baselines --config configs/lstm_ref.yaml
Prints VALIDATION metrics (test numbers come from evaluate.py, used once at the end).
"""
import argparse
import json
import os
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.data import prepare_datasets
from src.models import majority_baseline, learned_baseline
from src.train import load_config


def fit_baselines(info, y_train):
    """Fit both baselines on TRAIN only. Returns (majority_predictor, tfidf_predict, tfidf_predict_proba)."""
    maj = majority_baseline(list(y_train))
    parts = learned_baseline()
    vec, clf = parts['vectorizer'], parts['classifier']
    clf.fit(vec.fit_transform(info['train_texts']), y_train)
    return maj, (lambda texts: clf.predict(vec.transform(texts))), (lambda texts: clf.predict_proba(vec.transform(texts)))


def scores(y_true, y_pred):
    """Accuracy, macro-F1 and per-class recall."""
    return {'accuracy': round(accuracy_score(y_true, y_pred), 4),
            'macro_f1': round(f1_score(y_true, y_pred, average='macro'), 4),
            'recall_per_class': [round(float(r), 3) for r in recall_score(y_true, y_pred, average=None)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    cfg = load_config(ap.parse_args().config)
    (X_tr, y_tr), (X_val, y_val), _, info = prepare_datasets(cfg, write_artifacts=False)
    maj, tfidf_pred, _ = fit_baselines(info, y_tr)
    out = {'majority': scores(y_val, maj.predict(X_val)),
           'tfidf_logreg': scores(y_val, tfidf_pred(info['val_texts']))}
    print(json.dumps(out, indent=2))
    os.makedirs('experiments', exist_ok=True)
    json.dump(out, open('experiments/baselines_val.json', 'w'), indent=2)
