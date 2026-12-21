"""Test-set evaluation + error analysis. RUN ONCE, after the final model is chosen (spec 3.6).

Usage (repo root):  python -m src.evaluate
Needs (made by src.run_all): models/final_model.keras, models/final/seed{1,2,3}.keras,
models/final_config.json.

Outputs in experiments/eval/:
  metrics.json            majority + TF-IDF baselines, final model per seed and mean +/- std over seeds
  confusion_matrix.png    final (demo) model on test;  confusion_tfidf.png for the learned baseline
  roc_curves.png          one-vs-rest ROC with AUC for the final model
  errors.csv              every misclassified test sample with probabilities and failure category
  error_examples.md       >= 20 inspected failures grouped by category (for the report)
  val_confusion.json      VALIDATION confusion of the final model: the proposed fix is designed from
                          validation errors only, never from test errors.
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
    """Full classification metric set for one model: accuracy, macro-F1, AUC, per-class P/R/F1, confusion."""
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
            'macro_auc_ovr': auc, 'per_class': {n: rep[n] for n in names},
            'confusion': confusion_matrix(y, pred).tolist()}


def plot_confusion(y, pred, names, path, title=''):
    """Confusion matrix figure (rows = true, columns = predicted)."""
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha='right')
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
    return cm


def plot_roc(y, proba, names, path):
    """One-vs-rest ROC curves with AUC per class."""
    yb = label_binarize(y, classes=range(len(names)))
    plt.figure(figsize=(5.6, 4.6))
    for i, n in enumerate(names):
        if yb[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(yb[:, i], proba[:, i])
        plt.plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(yb[:, i], proba[:, i]):.3f})")
    plt.plot([0, 1], [0, 1], 'k--'); plt.xlabel('false positive rate'); plt.ylabel('true positive rate')
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()


def categorize(n_tok, unk_ratio, confidence, max_len):
    """Rule-based failure category for one misclassified sample (a heuristic: verify by reading)."""
    if n_tok <= 3:
        return 'very short text (little context)'
    if unk_ratio >= 0.3:
        return 'many unknown words (dialect / spelling variants)'
    if n_tok > max_len:
        return 'long text truncated'
    if confidence >= 0.9:
        return 'confident error (guideline ambiguity or label noise)'
    return 'ambiguous (probability split between classes)'


def top_confusions(cm, names, k=3):
    """Most frequent off-diagonal (true, predicted) pairs of a confusion matrix."""
    pairs = [(names[i], names[j], int(cm[i, j])) for i in range(len(names))
             for j in range(len(names)) if i != j and cm[i, j] > 0]
    return sorted(pairs, key=lambda p: -p[2])[:k]


def main():
    """Evaluate baselines and the final model once on the test set and write all outputs."""
    with open('models/final_config.json', encoding='utf-8') as f:
        cfg = json.load(f)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), info = prepare_datasets(cfg, write_artifacts=False)
    inv = {v: k for k, v in info['label2idx'].items()}
    names = [str(inv[i]) for i in range(len(inv))]
    os.makedirs(OUT, exist_ok=True)

    # ---- baselines (fit on train only, scored on test)
    maj, tfidf_pred, tfidf_proba = fit_baselines(info, y_tr)
    tf_pred = tfidf_pred(info['test_texts'])
    results = {'majority': metric_block(y_te, maj.predict(X_te), None, names),
               'tfidf_logreg': metric_block(y_te, tf_pred, tfidf_proba(info['test_texts']), names)}
    plot_confusion(y_te, tf_pred, names, f'{OUT}/confusion_tfidf.png', 'TF-IDF + LogReg (test)')

    # ---- final configuration: every seed on test, then mean +/- std
    seed_blocks = {}
    for seed in (1, 2, 3):
        path = f'models/final/seed{seed}.keras'
        if not os.path.isfile(path):
            continue
        p = keras.models.load_model(path).predict(X_te, verbose=0)
        seed_blocks[f'seed{seed}'] = metric_block(y_te, p.argmax(1), p, names)
    if seed_blocks:
        agg = {}
        for key in ('accuracy', 'macro_f1', 'macro_auc_ovr'):
            vals = [b[key] for b in seed_blocks.values()]
            agg[key] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'per_seed': vals}
        results['final_3_seeds'] = {'per_seed': {k: {m: v[m] for m in ('accuracy', 'macro_f1', 'macro_auc_ovr')}
                                                 for k, v in seed_blocks.items()}, **agg}

    # ---- the demo model (best validation seed): detailed outputs and error analysis
    model = keras.models.load_model('models/final_model.keras')
    proba = model.predict(X_te, verbose=0)
    pred = proba.argmax(1)
    results['final_model_demo_seed'] = metric_block(y_te, pred, proba, names)
    with open(f'{OUT}/metrics.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    plot_confusion(y_te, pred, names, f'{OUT}/confusion_matrix.png', 'Final model (test)')
    plot_roc(y_te, proba, names, f'{OUT}/roc_curves.png')

    print(f"{'model':<24}{'accuracy':>10}{'macro-F1':>10}{'AUC':>8}")
    for k in ('majority', 'tfidf_logreg', 'final_model_demo_seed'):
        v = results[k]
        print(f"{k:<24}{v['accuracy']:>10.4f}{v['macro_f1']:>10.4f}{(v['macro_auc_ovr'] or 0):>8.3f}")
    if 'final_3_seeds' in results:
        a = results['final_3_seeds']
        print(f"final, 3 seeds: accuracy {a['accuracy']['mean']:.4f} +/- {a['accuracy']['std']:.4f}, "
              f"macro-F1 {a['macro_f1']['mean']:.4f} +/- {a['macro_f1']['std']:.4f}")
    print(classification_report(y_te, pred, target_names=names, zero_division=0))

    # ---- error analysis on test (>= 20 samples, grouped by failure category)
    wrong = np.where(pred != y_te)[0]
    rows = []
    for i in wrong:
        toks = X_te[i][X_te[i] != 0]
        unk = float((toks == 1).mean()) if len(toks) else 0.0
        n_tok = len(info['test_texts'][i].split())
        conf = float(proba[i].max())
        r = {'raw_text': info['test_raw_texts'][i], 'true': inv[y_te[i]], 'pred': inv[pred[i]],
             'confidence': round(conf, 3), 'n_tokens': n_tok, 'unk_ratio': round(unk, 2)}
        r.update({f'p_{names[j]}': round(float(proba[i][j]), 3) for j in range(len(names))})
        r['category'] = categorize(n_tok, unk, conf, cfg['data']['max_len'])
        rows.append(r)
    err = pd.DataFrame(rows).sort_values('confidence', ascending=False)
    err.to_csv(f'{OUT}/errors.csv', index=False, encoding='utf-8-sig')
    print(f"\nMisclassified: {len(err)} / {len(y_te)}")
    print("Failure categories:\n", err['category'].value_counts().to_string())
    print("Most common test confusions (true -> predicted):", top_confusions(confusion_matrix(y_te, pred), names))

    with open(f'{OUT}/error_examples.md', 'w', encoding='utf-8') as f:
        f.write(f"# Inspected failures ({len(err)} errors on {len(y_te)} test samples)\n\n")
        for cat, grp in err.groupby('category'):
            f.write(f"## {cat} ({len(grp)} errors)\n\n")
            show = pd.concat([grp.head(4), grp.tail(3)]).drop_duplicates()
            for _, r in show.iterrows():
                probs = ', '.join(f"{n}={r['p_' + n]:.2f}" for n in names)
                f.write(f"- true **{r['true']}** -> predicted **{r['pred']}** (conf {r['confidence']:.2f}); "
                        f"{r['n_tokens']} tokens; probs: {probs}\n  > {r['raw_text']}\n")
            f.write("\n")

    # ---- fix proposal: designed from VALIDATION errors only (the test set is not used for design)
    val_pred = model.predict(X_val, verbose=0).argmax(1)
    vcm = confusion_matrix(y_val, val_pred)
    vtop = top_confusions(vcm, names)
    with open(f'{OUT}/val_confusion.json', 'w', encoding='utf-8') as f:
        json.dump({'labels': names, 'confusion': vcm.tolist(), 'top_confusions': vtop}, f, indent=2)
    print("Most common VALIDATION confusions (used to design the fix):", vtop)


if __name__ == "__main__":
    main()
