"""Test-set evaluation + error analysis. RUN ONCE, after the final model is chosen.

Usage: python -m src.evaluate
Needs: models/final_model.keras, models/final_config.json (made by run_all.py).
Outputs in experiments/eval/: metrics.json, confusion_matrix.png, roc_curves.png,
errors.csv (>=20 misclassified samples with probabilities and failure category).
"""
import json
import os
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

from src.data import prepare_datasets
from src.baselines import fit_baselines

OUT = 'experiments/eval'


def metric_block(y, pred, proba, names):
    """Full classification metric set for one model."""
    rep = classification_report(y, pred, target_names=names, output_dict=True, zero_division=0)
    auc = None
    if proba is not None:
        try:
            auc = float(roc_auc_score(label_binarize(y, classes=range(len(names))), proba,
                                      average='macro', multi_class='ovr'))
        except ValueError:
            pass
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro')),
            'macro_auc_ovr': auc, 'per_class': {n: rep[n] for n in names}}


def plot_confusion(y, pred, names, path):
    """Confusion matrix figure."""
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha='center', va='center')
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)
    return cm


def plot_roc(y, proba, names, path):
    """One-vs-rest ROC curves with AUC."""
    yb = label_binarize(y, classes=range(len(names)))
    plt.figure(figsize=(5.5, 4.5))
    for i, n in enumerate(names):
        if yb[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(yb[:, i], proba[:, i])
        plt.plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(yb[:, i], proba[:, i]):.2f})")
    plt.plot([0, 1], [0, 1], 'k--'); plt.xlabel('FPR'); plt.ylabel('TPR'); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def categorize(row, max_len, unk_idx_ratio, minority):
    """Rule-based failure category for one misclassified sample."""
    n_tok = len(row['clean'].split())
    if n_tok <= 3:
        return 'very short text (little context)'
    if unk_idx_ratio >= 0.4:
        return 'many unknown words (dialect / spelling variants)'
    if n_tok > max_len:
        return 'long text truncated'
    if row['true'] in minority:
        return 'rare class'
    return 'similar classes / possible label noise'


def main():
    cfg = json.load(open('models/final_config.json'))
    (X_tr, y_tr), _, (X_te, y_te), info = prepare_datasets(cfg)
    inv = {v: k for k, v in info['label2idx'].items()}
    names = [str(inv[i]) for i in range(len(inv))]
    os.makedirs(OUT, exist_ok=True)

    # --- baselines (fit on train, scored on test)
    maj, tfidf_pred, tfidf_proba = fit_baselines(info, y_tr)
    results = {'majority': metric_block(y_te, maj.predict(X_te), None, names),
               'tfidf_logreg': metric_block(y_te, tfidf_pred(info['test_texts']),
                                            tfidf_proba(info['test_texts']), names)}

    # --- final neural model
    model = keras.models.load_model('models/final_model.keras')
    proba = model.predict(X_te, verbose=0)
    pred = proba.argmax(1)
    results['final_model'] = metric_block(y_te, pred, proba, names)
    json.dump(results, open(f'{OUT}/metrics.json', 'w'), indent=2)

    cm = plot_confusion(y_te, pred, names, f'{OUT}/confusion_matrix.png')
    plot_roc(y_te, proba, names, f'{OUT}/roc_curves.png')

    print(f"{'model':<14}{'accuracy':>10}{'macro-F1':>10}{'AUC':>8}")
    for k, v in results.items():
        print(f"{k:<14}{v['accuracy']:>10.4f}{v['macro_f1']:>10.4f}{(v['macro_auc_ovr'] or 0):>8.3f}")
    print(classification_report(y_te, pred, target_names=names, zero_division=0))

    # --- error analysis
    share = Counter(y_tr)
    minority = {inv[c] for c, n in share.items() if n / len(y_tr) < 0.10}
    wrong = np.where(pred != y_te)[0]
    rows = []
    for i in wrong:
        toks = X_te[i][X_te[i] != 0]
        unk = float((toks == 1).mean()) if len(toks) else 0.0
        r = {'raw_text': info['test_raw_texts'][i], 'clean': info['test_texts'][i],
             'true': inv[y_te[i]], 'pred': inv[pred[i]], 'confidence': float(proba[i].max())}
        r.update({f'p_{names[j]}': round(float(proba[i][j]), 3) for j in range(len(names))})
        r['category'] = categorize(r, cfg['data']['max_len'], unk, minority)
        rows.append(r)
    err = pd.DataFrame(rows).sort_values('confidence', ascending=False)
    err.drop(columns=['clean']).to_csv(f'{OUT}/errors.csv', index=False, encoding='utf-8-sig')

    print(f"\nMisclassified: {len(err)} / {len(y_te)}  (inspect top 20+ in {OUT}/errors.csv)")
    print("Failure categories:\n", err['category'].value_counts().to_string())
    pairs = Counter(zip(err['true'], err['pred'])).most_common(3)
    print("Most common confusions (true -> predicted):", pairs)
    if pairs:
        (t, p), n = pairs[0]
        print(f"\nProposed fix for '{t}' -> '{p}' ({n} cases): add class-weighted focal loss or "
              f"oversample '{t}', and add Egyptian-dialect normalisation; then re-run on validation.")


if __name__ == "__main__":
    main()
