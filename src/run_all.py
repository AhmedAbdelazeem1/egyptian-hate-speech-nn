"""Runs the whole experiment programme: tuning, ablations, final 3 seeds (spec 3.5).

Usage (repo root):
    python -m src.run_all --config configs/lstm_ref.yaml --author YourName
    python -m src.run_all --config configs/lstm_ref.yaml --author YourName --quick        # smoke test
    python -m src.run_all --config configs/lstm_ref.yaml --author YourName --max-minutes 4  # resumable chunks

The run is RESUMABLE: every finished run is stored in experiments/run_all_state.json,
so after a crash or a Colab disconnect the same command continues where it stopped.

Selection rules (spec: select on validation only, never on test):
  * The final configuration is the best VALIDATION macro-F1 among the *tuning* runs
    (reference, Models A/C, learning rate, batch size, optimizer, units).
  * Ablation runs answer a question; they are never candidates for the final model.
  * The chosen configuration is then trained with 3 seeds (models/final_prefix/).
  * Phase 3 trains a candidate fix designed from validation errors (light clitic stripping) with the
    same 3 seeds (models/final_fix/) and adopts it only if the validation gain exceeds the
    seed-to-seed std of the unfixed model. The test set plays no part in this decision.
  * The adopted set is copied to models/final/ (3 seeds, so evaluate.py can report test mean +/- std);
    models/final_model.keras is its best-validation seed (used by the demo).
"""
import argparse
import copy
import json
import os
import shutil
import time
import numpy as np
import yaml

from src.train import load_config, train

FINAL_SEEDS = (1, 2, 3)


def equal_param_gru_units(emb: int, units: int) -> int:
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


def build_plan(base):
    """List of (tag, kind, overrides). kind is 'tune' (selection candidate) or 'ablation'."""
    emb, units = base['model']['embedding_dim'], base['model']['units']
    plan = [('ref', 'tune', {})]
    plan += [('modelA_simple_rnn', 'tune', {'model__name': 'simple_rnn'}),
             ('modelC_gru', 'tune', {'model__name': 'gru'})]
    plan += [(f'lr_{v}', 'tune', {'training__learning_rate': v}) for v in (0.0001, 0.01)]
    plan += [(f'bs_{v}', 'tune', {'training__batch_size': v}) for v in (32, 128)]
    plan += [(f'opt_{v}', 'tune', {'training__optimizer': v}) for v in ('sgd', 'sgd_momentum')]
    plan += [(f'units_{v}', 'tune', {'model__units': v}) for v in (32, 128)]
    plan += [('abl_no_dropout', 'ablation', {'model__dropout': 0.0}),
             ('abl_no_class_weights', 'ablation', {'training__use_class_weights': False}),
             ('abl_no_mask', 'ablation', {'model__mask_zero': False}),
             ('abl_gru_equal_params', 'ablation',
              {'model__name': 'gru', 'model__units': equal_param_gru_units(emb, units)}),
             # SGD needs a much larger learning rate than Adam; these two runs show whether the
             # optimizer gap in the tuning study is an optimizer effect or a learning-rate effect.
             ('abl_sgd_lr_0.1', 'ablation', {'training__optimizer': 'sgd', 'training__learning_rate': 0.1}),
             ('abl_sgd_momentum_lr_0.05', 'ablation',
              {'training__optimizer': 'sgd_momentum', 'training__learning_rate': 0.05})]
    return plan


def _load_state(path):
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    return {'runs': {}, 'finals': {}}


def _save_state(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2, default=str)


def main(config_path, author, quick, max_minutes=None):
    """Run (or resume) the programme; stops cleanly when the time budget is used up."""
    t0 = time.time()
    out_of_time = lambda: max_minutes is not None and (time.time() - t0) > max_minutes * 60
    base = load_config(config_path)
    state_path = 'experiments/run_all_state' + ('_quick' if quick else '') + '.json'
    state = _load_state(state_path)

    # ---- phase 1: tuning + ablations at the reference seed
    for tag, kind, over in build_plan(base):
        if tag in state['runs']:
            continue
        if out_of_time():
            print(f"Time budget reached; re-run the same command to resume ({len(state['runs'])} runs done).")
            return False
        print(f"\n===== {tag} ({kind}) =====")
        cfg = make_cfg(base, tag, author, quick, **over)
        r = train(cfg)
        state['runs'][tag] = {'kind': kind, 'val_macro_f1': r['macro_f1'], 'recall': r['recall'],
                              'run_id': r['run_id'], 'cfg': cfg}
        _save_state(state, state_path)

    # ---- phase 2: pick the config on VALIDATION macro-F1 (tuning runs only), then 3 seeds
    pool = {t: v for t, v in state['runs'].items() if v['kind'] == 'tune'}
    best_tag = max(pool, key=lambda t: pool[t]['val_macro_f1'])
    best = pool[best_tag]
    state['selected'] = {'tag': best_tag, 'val_macro_f1': best['val_macro_f1']}
    print(f"\nBEST tuning run on validation: {best_tag}  macro-F1={best['val_macro_f1']:.4f}")

    art = base['data'].get('artifacts_dir', 'models')
    state.setdefault('fix', {})
    if not _train_seeds(state, 'finals', best['cfg'], base, os.path.join(art, 'final_prefix'), 'final_seed',
                        {}, out_of_time, state_path):
        return False

    # ---- phase 3: candidate fix designed from VALIDATION errors (light Arabic clitic stripping).
    # Adopted only if its validation gain beats the seed-to-seed std of the unfixed model.
    fix_over = {'light_stem': True, 'artifacts_dir': os.path.join(art, 'fix')}
    if not _train_seeds(state, 'fix', best['cfg'], base, os.path.join(art, 'final_fix'), 'fix_light_stem_seed',
                        fix_over, out_of_time, state_path):
        return False

    pre = [f['val_macro_f1'] for f in state['finals'].values()]
    fix = [f['val_macro_f1'] for f in state['fix'].values()]
    gain, noise = float(np.mean(fix) - np.mean(pre)), float(np.std(pre))
    adopt = gain > noise
    chosen = state['fix'] if adopt else state['finals']
    state['decision'] = {'val_mean_without_fix': float(np.mean(pre)), 'val_std_without_fix': noise,
                         'val_mean_with_fix': float(np.mean(fix)), 'val_std_with_fix': float(np.std(fix)),
                         'gain': gain, 'rule': 'adopt if gain > std of the unfixed seeds', 'adopted': adopt}
    print("FIX DECISION (validation only):", json.dumps(state['decision'], indent=2))

    # ---- freeze: models/final/ (3 seeds), best-validation seed, preprocessing, configs
    final_dir = os.path.join(art, 'final')
    shutil.rmtree(final_dir, ignore_errors=True)
    os.makedirs(final_dir)
    for key, f in chosen.items():
        shutil.copy(f['model_path'], os.path.join(final_dir, f'{key}.keras'))
    top = max(chosen.values(), key=lambda f: f['val_macro_f1'])
    shutil.copy(top['model_path'], os.path.join(art, 'final_model.keras'))
    pre_src = os.path.join(top['cfg']['data'].get('artifacts_dir', art), 'preprocessing.pkl')
    pre_dst = os.path.join(art, 'preprocessing.pkl')
    if os.path.abspath(pre_src) != os.path.abspath(pre_dst):
        shutil.copy(pre_src, pre_dst)
    final_cfg = copy.deepcopy(top['cfg'])
    final_cfg['data']['artifacts_dir'] = art
    with open(os.path.join(art, 'final_config.json'), 'w', encoding='utf-8') as f:
        json.dump(final_cfg, f, indent=2, default=str)
    final_cfg['experiment'].update({'run_id': 'final', 'tag': ''})
    with open('configs/final.yaml', 'w', encoding='utf-8') as f:
        f.write("# Frozen final configuration (written by src/run_all.py). Retrain with:\n"
                "#   python -m src.train --config configs/final.yaml --seed 1 --tag final\n")
        yaml.safe_dump(final_cfg, f, sort_keys=False, allow_unicode=True)
    f1s = [f['val_macro_f1'] for f in chosen.values()]
    summary = {'selected_from': best_tag, 'fix_adopted': adopt, 'seeds': list(FINAL_SEEDS),
               'val_macro_f1_per_seed': f1s,
               'val_macro_f1_mean': float(np.mean(f1s)), 'val_macro_f1_std': float(np.std(f1s)),
               'demo_model_seed': top['seed'], 'fix_decision': state['decision']}
    with open('experiments/final_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    _save_state(state, state_path)
    print("FINAL (3 seeds, validation):", json.dumps(summary, indent=2))
    print("Saved models/final_model.keras, models/final/seed{1,2,3}.keras, models/preprocessing.pkl, "
          "models/final_config.json, configs/final.yaml, experiments/final_summary.json")
    return True


def _train_seeds(state, key, best_cfg, base, model_dir, tag_prefix, data_over, out_of_time, state_path):
    """Train the 3 final seeds of `best_cfg` (optionally with data overrides); resumable."""
    os.makedirs(model_dir, exist_ok=True)
    for seed in FINAL_SEEDS:
        name = f'seed{seed}'
        if name in state[key]:
            continue
        if out_of_time():
            print("Time budget reached; re-run the same command to resume.")
            return False
        cfg = copy.deepcopy(best_cfg)
        cfg['experiment']['run_id'] = base['experiment']['run_id']   # train() appends a suffix
        cfg['experiment']['seed'] = seed
        cfg['experiment']['tag'] = f"{tag_prefix}{seed}"
        cfg['data'].update(data_over)
        r = train(cfg)
        dst = os.path.join(model_dir, f'{name}.keras')
        shutil.copy(r['model_path'], dst)
        state[key][name] = {'seed': seed, 'val_macro_f1': r['macro_f1'], 'recall': r['recall'],
                            'model_path': dst, 'cfg': cfg}
        _save_state(state, state_path)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--author', required=True)
    ap.add_argument('--quick', action='store_true', help='2 epochs per run, for a smoke test')
    ap.add_argument('--max-minutes', type=float, default=None,
                    help='stop cleanly after this many minutes; re-run to resume')
    a = ap.parse_args()
    main(a.config, a.author, a.quick, a.max_minutes)



