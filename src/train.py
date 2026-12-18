"""Training loop, callbacks and experiment logging.
Matches the logic from 01_eda.ipynb and AIE231 spec (3.4-3.5).
Includes the mandatory tf.GradientTape manual training step.
"""
import os
import csv
import time
import yaml
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from typing import Any, Dict

from src.data import prepare_datasets
from src.models import build_model

def load_config(path: str) -> Dict[str, Any]:
    """Read a YAML config file from configs/."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def set_seed(seed: int) -> None:
    """Fix Python, NumPy and TensorFlow random seeds."""
    np.random.seed(seed)
    tf.random.set_seed(seed)

def make_optimizer(config: Dict[str, Any]):
    """Build the optimizer named in the config."""
    opt_name = config['training']['optimizer'].lower()
    lr = config['training']['learning_rate']
    
    if opt_name == 'adam':
        return keras.optimizers.Adam(learning_rate=lr)
    elif opt_name == 'sgd':
        return keras.optimizers.SGD(learning_rate=lr)
    elif opt_name == 'sgd_momentum':
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

def make_callbacks(config: Dict[str, Any]):
    """Create callbacks, including EarlyStopping on val_loss."""
    patience = config['training']['early_stopping_patience']
    return [
        keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=patience, 
            restore_best_weights=True
        )
    ]

def manual_train_step(model, optimizer, x_batch, y_batch, loss_fn):
    """One training step with tf.GradientTape: forward pass, loss, gradients, update.
    Required by spec 3.4 to demonstrate understanding of training."""
    with tf.GradientTape() as tape:
        predictions = model(x_batch, training=True)
        loss = loss_fn(y_batch, predictions)
        
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss

def log_run(config: Dict[str, Any], history, train_seconds: float, params: int) -> None:
    """Append one row to the experiment CSV."""
    exp_cfg = config['experiment']
    out_csv = config['outputs']['experiments_csv']
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    
    # Get best epoch metrics
    best_epoch = int(np.argmin(history.history['val_loss']))
    val_acc = history.history['val_accuracy'][best_epoch]
    val_loss = history.history['val_loss'][best_epoch]
    
    row = {
        'run_id': exp_cfg['run_id'],
        'date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'author': exp_cfg['author'],
        'model': config['model']['name'],
        'dropout': config['model']['dropout'],
        'lr': config['training']['learning_rate'],
        'batch': config['training']['batch_size'],
        'optimizer': config['training']['optimizer'],
        'params': params,
        'train_seconds': round(train_seconds, 2),
        'seed': exp_cfg['seed'],
        'best_epoch': best_epoch + 1,
        'val_acc': round(val_acc, 4),
        'val_loss': round(val_loss, 4),
    }
    
    file_exists = os.path.isfile(out_csv)
    with open(out_csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

def save_curves(history, config: Dict[str, Any]) -> None:
    """Save training/validation curves to experiments/curves/."""
    curves_dir = config['outputs']['curves_dir']
    os.makedirs(curves_dir, exist_ok=True)
    
    run_id = config['experiment']['run_id']
    
    # Loss curve
    plt.figure()
    plt.plot(history.history['loss'], label='train loss')
    plt.plot(history.history['val_loss'], label='val loss')
    plt.xlabel('epoch')
    plt.title(f'{run_id} - Loss')
    plt.legend()
    plt.savefig(os.path.join(curves_dir, f'{run_id}_loss.png'))
    plt.close()
    
    # Accuracy curve
    plt.figure()
    plt.plot(history.history['accuracy'], label='train acc')
    plt.plot(history.history['val_accuracy'], label='val acc')
    plt.xlabel('epoch')
    plt.title(f'{run_id} - Accuracy')
    plt.legend()
    plt.savefig(os.path.join(curves_dir, f'{run_id}_acc.png'))
    plt.close()

def train(config_path: str) -> None:
    """Entry point: load config, prepare data, build model, train, log."""
    # 1. Load config and set seed
    config = load_config(config_path)
    set_seed(config['experiment']['seed'])
    
    # 2. Prepare data
    (X_tr, y_tr), (X_val, y_val), (X_test, y_test), info = prepare_datasets(config)
    config['data']['num_classes'] = info['num_classes']
    
    # 3. Build model
    model = build_model(config)
    params = model.count_params()
    
    # 4. Compile model
    optimizer = make_optimizer(config)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=['accuracy'])
    
    # 5. Run ONE manual GradientTape step (Spec 3.4 requirement)
    print("Running one manual GradientTape training step...")
    manual_loss = manual_train_step(model, optimizer, X_tr[:32], y_tr[:32], loss_fn)
    print(f"Manual step loss: {manual_loss.numpy():.4f}")
    
    # 6. Full training loop
    callbacks = make_callbacks(config)
    start_time = time.time()
    
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=config['training']['epochs'],
        batch_size=config['training']['batch_size'],
        callbacks=callbacks,
        verbose=1
    )
    
    train_seconds = time.time() - start_time
    
    # 7. Log results and save curves
    log_run(config, history, train_seconds, params)
    save_curves(history, config)
    
    # 8. Save final model
    model_dir = config['outputs']['model_dir']
    os.makedirs(model_dir, exist_ok=True)
    model.save(os.path.join(model_dir, f"{config['experiment']['run_id']}.keras"))
    
    print(f"Training complete. Results logged to {config['outputs']['experiments_csv']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    args = parser.parse_args()
    train(args.config)
