"""Training loop, callbacks and experiment logging.

Spec 3.4-3.5: early stopping on validation loss, Dropout, gradient clipping for RNNs,
optimizer comparison (SGD, SGD+momentum, Adam), one manual tf.GradientTape step,
every run logged to experiments/experiments.csv. Never tune or select on the test set.
"""
from typing import Any, Dict


def load_config(path: str) -> Dict[str, Any]:
    """Read a YAML config file from configs/. TODO."""
    raise NotImplementedError("TODO")


def set_seed(seed: int) -> None:
    """Fix Python, NumPy and TensorFlow random seeds. TODO."""
    raise NotImplementedError("TODO")


def make_optimizer(config: Dict[str, Any]):
    """Build the optimizer named in the config. TODO."""
    raise NotImplementedError("TODO")


def make_callbacks(config: Dict[str, Any]):
    """Create callbacks, including EarlyStopping on val_loss. TODO."""
    raise NotImplementedError("TODO")


def manual_train_step(model, optimizer, x_batch, y_batch):
    """One training step with tf.GradientTape: forward pass, loss, gradients, update. TODO."""
    raise NotImplementedError("TODO")


def log_run(config: Dict[str, Any], history, train_seconds: float, params: int) -> None:
    """Append one row to the experiment CSV (run ID, date, author, model, hyperparameters, seed,
    training time, parameters, train/val metrics). TODO."""
    raise NotImplementedError("TODO")


def save_curves(history, config: Dict[str, Any]) -> None:
    """Save training/validation curves to experiments/. TODO."""
    raise NotImplementedError("TODO")


def train(config_path: str) -> None:
    """Entry point: load config, prepare data, build model, train, log. TODO."""
    raise NotImplementedError("TODO")


if __name__ == "__main__":
    # TODO: parse --config and call train().
    raise NotImplementedError("TODO")
