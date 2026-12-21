"""Training loop, callbacks and experiment logging.
Matches AIE231 spec (3.4-3.5). Includes the mandatory tf.GradientTape step.

Usage (repo root):
    python -m src.train --config configs/lstm_ref.yaml
    python -m src.train --config configs/lstm_ref.yaml --set training.learning_rate=0.01 --tag lr_0.01
    python -m src.train --config configs/lstm_ref.yaml --seed 7 --tag seed7
    python -m src.train --config configs/lstm_ref.yaml --gradient-tape-demo
"""
import os
import csv
import json
import time
import copy
import random
import yaml
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, recall_score
from typing import Any, Dict, List, Optional

from src.data import prepare_datasets
from src.models import build_model, verify_params


def load_config(path: str) -> Dict[str, Any]:
    """Read a YAML config file from configs/."""
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def apply_overrides(config: Dict[str, Any], overrides: Optional[List[str]]) -> Dict[str, Any]:
    """Apply 'section.key=value' overrides to a copy (one-factor-at-a-time studies)."""
    cfg = copy.deepcopy(config)
    for item in overrides or []:
        key, value = item.split('=', 1)
        section, name = key.split('.', 1)
        cfg[section][name] = yaml.safe_load(value)
    return cfg


def set_seed(seed: int) -> None:
    """Fix Python, NumPy and TensorFlow random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def make_optimizer(config: Dict[str, Any]):
    """Build the optimizer named in the config (with gradient clipping via clipnorm)."""
    t = config['training']
    name = t['optimizer'].lower()
    lr = t['learning_rate']
    clip = t.get('clipnorm', 1.0)      # guards exploding gradients in recurrent nets
    if name == 'adam':
        return keras.optimizers.Adam(learning_rate=lr, clipnorm=clip)
    if name == 'sgd':
        return keras.optimizers.SGD(learning_rate=lr, clipnorm=clip)
    if name == 'sgd_momentum':
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9, clipnorm=clip)
    raise ValueError(f"Unknown optimizer: {name}")


def make_callbacks(config: Dict[str, Any]):
    """EarlyStopping on val_loss."""
    return [keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=config['training']['early_stopping_patience'],
        restore_best_weights=True)]


def manual_train_step(model, optimizer, x_batch, y_batch, loss_fn):
    """One step with tf.GradientTape: forward pass, loss, gradients, update."""
    with tf.GradientTape() as tape:
        predictions = model(x_batch, training=True)
        loss = loss_fn(y_batch, predictions)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss


def gradient_tape_demo(config: Dict[str, Any], steps: int = 30) -> List[float]:
    """Spec 3.4: run manual steps on a FRESH model and show the loss decreases."""
    set_seed(config['experiment']['seed'])
    (X_tr, y_tr), _, _, _ = prepare_datasets(config)
    model = build_model(config)
    optimizer = make_optimizer(config)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()
    bs = config['training']['batch_size']
    xb, yb = tf.constant(X_tr[:bs]), tf.constant(y_tr[:bs])
    losses = [float(manual_train_step(model, optimizer, xb, yb, loss_fn)) for _ in range(steps)]
    for i in (0, 4, 9, 19, steps - 1):
        print(f"step {i + 1:>3}: loss = {losses[i]:.4f}")
    print("Loss decreased." if np.mean(losses[-5:]) < np.mean(losses[:5]) else "WARNING: loss did not decrease.")
    plt.figure(); plt.plot(losses); plt.xlabel('manual step'); plt.ylabel('loss')
    plt.title('GradientTape manual training'); 
    out = os.path.join(config['outputs']['curves_dir'], 'gradient_tape_demo.png')
    os.makedirs(os.path.dirname(out), exist_ok=True); plt.savefig(out); plt.close()
    with open(os.path.join(os.path.dirname(out), 'gradient_tape_losses.json'), 'w') as f:
        json.dump({'steps': steps, 'losses': losses}, f)
    return losses


def log_run(config, history, train_seconds, params, val_metrics) -> None:
    """Append one row to the experiment CSV."""
    e, t, m, d = config['experiment'], config['training'], config['model'], config['data']
    out_csv = config['outputs']['experiments_csv']
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    best = int(np.argmin(history.history['val_loss']))
    row = {
        'run_id': e['run_id'], 'date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'author': e['author'], 'tag': e.get('tag', ''), 'model': m['name'],
        'units': m['units'], 'embedding_dim': m['embedding_dim'], 'dropout': m['dropout'],
        'mask_zero': m.get('mask_zero', True), 'max_len': d['max_len'],
        'lr': t['learning_rate'], 'batch': t['batch_size'], 'optimizer': t['optimizer'],
        'clipnorm': t.get('clipnorm', 1.0), 'class_weights': t.get('use_class_weights', True),
        'params': params, 'train_seconds': round(train_seconds, 2), 'seed': e['seed'],
        'best_epoch': best + 1,
        'train_loss': round(history.history['loss'][best], 4),
        'train_acc': round(history.history['accuracy'][best], 4),
        'val_loss': round(history.history['val_loss'][best], 4),
        'val_acc': round(history.history['val_accuracy'][best], 4),
        'val_macro_f1': round(val_metrics['macro_f1'], 4),
        'val_recall_per_class': json.dumps(val_metrics['recall']),
    }
    exists = os.path.isfile(out_csv)
    with open(out_csv, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if not exists:
            w.writeheader()
        w.writerow(row)


def save_curves(history, config: Dict[str, Any]) -> None:
    """Save training/validation loss and accuracy curves."""
    out = config['outputs']['curves_dir']
    os.makedirs(out, exist_ok=True)
    run_id = config['experiment']['run_id']
    for metric, label in (('loss', 'Loss'), ('accuracy', 'Accuracy')):
        plt.figure()
        plt.plot(history.history[metric], label=f'train {metric}')
        plt.plot(history.history['val_' + metric], label=f'val {metric}')
        plt.xlabel('epoch'); plt.title(f'{run_id} - {label}'); plt.legend()
        plt.savefig(os.path.join(out, f'{run_id}_{metric}.png')); plt.close()


def train(config: Dict[str, Any]) -> Dict[str, Any]:  # returns val metrics + run_id + model_path
    """Prepare data, build, train, evaluate on VALIDATION only, log."""
    e, t = config['experiment'], config['training']
    set_seed(e['seed'])
    ts = time.strftime('%H%M%S')
    e['run_id'] = f"{e.get('run_id', config['model']['name'])}" \
                  f"{'_' + e['tag'] if e.get('tag') else ''}_s{e['seed']}_{ts}"

    (X_tr, y_tr), (X_val, y_val), _, info = prepare_datasets(config)  # test set unused here

    model = build_model(config)
    verify_params(model, config)                 # hand count must equal summary()
    params = model.count_params()
    model.compile(optimizer=make_optimizer(config),
                  loss=keras.losses.SparseCategoricalCrossentropy(), metrics=['accuracy'])

    class_weight = info['class_weights'] if t.get('use_class_weights', True) else None
    start = time.time()
    history = model.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                        epochs=t['epochs'], batch_size=t['batch_size'],
                        class_weight=class_weight, callbacks=make_callbacks(config), verbose=2)
    train_seconds = time.time() - start

    pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    val_metrics = {'macro_f1': f1_score(y_val, pred, average='macro'),
                   'recall': [round(float(r), 3) for r in recall_score(y_val, pred, average=None)]}

    log_run(config, history, train_seconds, params, val_metrics)
    save_curves(history, config)
    model_dir = config['outputs']['model_dir']
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f"{e['run_id']}.keras")
    model.save(model_path)
    print(f"[{e['run_id']}] val_macro_f1={val_metrics['macro_f1']:.4f} "
          f"per-class recall={val_metrics['recall']}")
    return {**val_metrics, 'run_id': e['run_id'], 'model_path': model_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to config YAML')
    parser.add_argument('--set', action='append', help='override, e.g. training.learning_rate=0.01')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--tag', default='')
    parser.add_argument('--gradient-tape-demo', action='store_true')
    args = parser.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    if args.seed is not None:
        cfg['experiment']['seed'] = args.seed
    cfg['experiment']['tag'] = args.tag
    if args.gradient_tape_demo:
        gradient_tape_demo(cfg)
    else:
        train(cfg)
