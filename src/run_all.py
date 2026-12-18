"""Runs the whole of Phase 4 experiments: tuning, ablations, final 3 seeds.

Usage:  python -m src.run_all --config configs/lstm_ref.yaml --author YourName
        python -m src.run_all --config configs/lstm_ref.yaml --author YourName --quick   (smoke test)
Everything is logged to experiments/experiment_log.csv by train.py.
Model selection uses VALIDATION macro-F1 only. The test set is never touched here.
"""
import argparse
import copy
import json
import os
import shutil
import numpy as np

from src.train import load_config, train


def equal_param_gru_units(emb, units, vocab_unused=None):
    """GRU units whose recurrent parameter count is closest to an LSTM with `units`."""
    target = 4 * units * (emb + units + 1)
    return min(range(8, 512), key=lambda u: abs(3 * u * (emb + u + 2) - target))


def make_cfg(base, tag, author, quick, **over):
    """Copy the reference config and apply overrides like model__units=128."""
    cfg = copy.deepcopy(base)
    cfg['experiment']['author'] = author
    cfg['experiment']['tag'] = tag
    for k, v in over.items():
        section, name = k.split('__', 1)
        cfg[section][name] = v
    if quick:
        cfg['training']['epochs'] = 2
    return cfg


def main(config_path, author, quick):
    base = load_config(config_path)
    emb, units = base['model']['embedding_dim'], base['model']['units']
    plan = [('ref', {})]
    # --- Models A / B / C at the reference setting
    plan += [('modelA_simple_rnn', {'model__name': 'simple_rnn'}), ('modelC_gru', {'model__name': 'gru'})]
    # --- One-factor-at-a-time tuning
    plan += [(f'lr_{v}', {'training__learning_rate': v}) for v in (0.0001, 0.01)]
    plan += [(f'bs_{v}', {'training__batch_size': v}) for v in (32, 128)]
    plan += [(f'opt_{v}', {'training__optimizer': v}) for v in ('sgd', 'sgd_momentum')]
    plan += [(f'units_{v}', {'model__units': v}) for v in (32, 128)]
    # --- Ablations (each changes exactly one thing vs ref)
    plan += [('abl_no_dropout', {'model__dropout': 0.0}),
             ('abl_no_class_weights', {'training__use_class_weights': False}),
             ('abl_no_mask', {'model__mask_zero': False}),
             ('abl_gru_equal_params', {'model__name': 'gru',
                                       'model__units': equal_param_gru_units(emb, units)})]
    results = []
    for tag, over in plan:
        print(f"\n===== {tag} =====")
        cfg = make_cfg(base, tag, author, quick, **over)
        r = train(cfg)
        results.append({'tag': tag, 'val_macro_f1': r['macro_f1'], 'cfg': cfg, 'run_id': r['run_id']})

    # --- Select best config on VALIDATION macro-F1, then 3 seeds
    best = max(results, key=lambda x: x['val_macro_f1'])
    print(f"\nBEST on validation: {best['tag']}  macro-F1={best['val_macro_f1']:.4f}")
    finals = []
    for seed in (1, 2, 3):
        cfg = copy.deepcopy(best['cfg'])
        cfg['experiment']['run_id'] = base['experiment']['run_id']  # reset (train() appends a suffix)
        cfg['experiment']['seed'] = seed
        cfg['experiment']['tag'] = f"final_seed{seed}"
        r = train(cfg)
        finals.append({'seed': seed, 'macro_f1': r['macro_f1'], 'model_path': r['model_path'], 'cfg': cfg})

    f1s = [f['macro_f1'] for f in finals]
    summary = {'selected_from': best['tag'], 'seeds': [1, 2, 3],
               'val_macro_f1_per_seed': f1s,
               'val_macro_f1_mean': float(np.mean(f1s)), 'val_macro_f1_std': float(np.std(f1s))}
    print("FINAL (3 seeds):", json.dumps(summary, indent=2))

    # --- Freeze the best-seed final model + its config for evaluate.py / predict.py
    top = max(finals, key=lambda f: f['macro_f1'])
    art = base['data'].get('artifacts_dir', 'models')
    os.makedirs(art, exist_ok=True)
    shutil.copy(top['model_path'], os.path.join(art, 'final_model.keras'))
    json.dump(top['cfg'], open(os.path.join(art, 'final_config.json'), 'w'), indent=2, default=str)
    json.dump(summary, open('experiments/final_summary.json', 'w'), indent=2)
    print("Saved models/final_model.keras, models/final_config.json, experiments/final_summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--author', required=True)
    ap.add_argument('--quick', action='store_true', help='2 epochs per run, for a smoke test')
    a = ap.parse_args()
    main(a.config, a.author, a.quick)
