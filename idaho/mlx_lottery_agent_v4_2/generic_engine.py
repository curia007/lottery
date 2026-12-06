"""Reusable numeric-CSV MLX training and inference engine.

Supports regression (one or multiple numeric targets) and single-target
classification. Designed for Apple Silicon with the `mlx` Python package.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pandas as pd


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden: list[int]):
        super().__init__()
        dims = [input_dim, *hidden, output_dim]
        self.layers = [nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = nn.relu(layer(x))
        return self.layers[-1](x)


def read_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    required = ["data", "features", "targets", "task", "model_dir"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Config is missing: {', '.join(missing)}")
    if cfg["task"] not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'")
    if not cfg["features"] or not cfg["targets"]:
        raise ValueError("features and targets must be non-empty lists")
    if cfg["task"] == "classification" and len(cfg["targets"]) != 1:
        raise ValueError("Classification currently supports exactly one target")
    return cfg


def load_frame(cfg: dict[str, Any], csv_path: str | None = None) -> pd.DataFrame:
    path = csv_path or cfg["data"]
    df = pd.read_csv(path)
    if cfg.get("sort_by"):
        col = cfg["sort_by"]
        if col not in df:
            raise ValueError(f"sort_by column '{col}' not found")
        if cfg.get("sort_datetime", True):
            df[col] = pd.to_datetime(df[col], errors="coerce")
        df = df.sort_values(col).reset_index(drop=True)
    needed = list(dict.fromkeys(cfg["features"] + cfg["targets"]))
    absent = [c for c in needed if c not in df.columns]
    if absent:
        raise ValueError(f"CSV is missing configured columns: {absent}")
    for col in needed:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[needed] = df[needed].replace([np.inf, -np.inf], np.nan)
    # A row needs all target values, but feature gaps are imputed from train data.
    df = df.dropna(subset=cfg["targets"]).reset_index(drop=True)
    if len(df) < 20:
        raise ValueError(f"Only {len(df)} usable rows; provide at least 20")
    return df


def split_indices(n: int, cfg: dict[str, Any]):
    train_frac = float(cfg.get("train_fraction", 0.70))
    val_frac = float(cfg.get("validation_fraction", 0.15))
    if not (0.5 <= train_frac < 1 and 0 < val_frac < 0.5 and train_frac + val_frac < 1):
        raise ValueError("Use train_fraction >= .5, validation_fraction > 0, and sum < 1")
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    if min(a, b - a, n - b) < 1:
        raise ValueError("Dataset is too small for the requested split")
    return np.arange(a), np.arange(a, b), np.arange(b, n)


def fit_preprocessor(x_train: pd.DataFrame):
    medians = x_train.median().fillna(0.0)
    filled = x_train.fillna(medians)
    means = filled.mean()
    scales = filled.std(ddof=0).replace(0, 1.0).fillna(1.0)
    return {
        "medians": medians.to_dict(),
        "means": means.to_dict(),
        "scales": scales.to_dict(),
    }


def transform_x(frame: pd.DataFrame, features: list[str], prep: dict[str, Any]):
    x = frame[features].copy()
    for col in features:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.fillna(pd.Series(prep["medians"]))
    x = (x - pd.Series(prep["means"])) / pd.Series(prep["scales"])
    return np.asarray(x, dtype=np.float32)


def regression_metrics(pred: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    err = pred - actual
    return {
        "mae_by_target": np.mean(np.abs(err), axis=0).tolist(),
        "rmse_by_target": np.sqrt(np.mean(err ** 2, axis=0)).tolist(),
        "mae_overall": float(np.mean(np.abs(err))),
        "rmse_overall": float(np.sqrt(np.mean(err ** 2))),
    }


def train(config_path: str, csv_path: str | None = None):
    cfg = read_config(config_path)
    Path(cfg["model_dir"]).mkdir(parents=True, exist_ok=True)
    df = load_frame(cfg, csv_path)
    features, targets = cfg["features"], cfg["targets"]
    train_i, val_i, test_i = split_indices(len(df), cfg)

    prep = fit_preprocessor(df.iloc[train_i][features])
    X = transform_x(df, features, prep)
    rng_seed = int(cfg.get("seed", 42))
    np.random.seed(rng_seed)
    mx.random.seed(rng_seed)

    task = cfg["task"]
    raw_y = df[targets].to_numpy(dtype=np.float32)
    if task == "regression":
        y_mean = raw_y[train_i].mean(axis=0)
        y_scale = raw_y[train_i].std(axis=0)
        y_scale[y_scale == 0] = 1.0
        Y = (raw_y - y_mean) / y_scale
        output_dim = len(targets)
        class_values = None
    else:
        # Numeric class labels are mapped to contiguous indices for cross-entropy.
        class_values = sorted(np.unique(raw_y[:, 0]).tolist())
        if len(class_values) < 2:
            raise ValueError("Classification target must contain at least two classes")
        mapping = {v: i for i, v in enumerate(class_values)}
        Y = np.asarray([mapping[v] for v in raw_y[:, 0]], dtype=np.int32)
        output_dim = len(class_values)
        y_mean = y_scale = None
        if len(np.unique(Y[train_i])) != output_dim:
            raise ValueError("Training split does not contain every class; adjust split or data")

    model = MLP(X.shape[1], output_dim, cfg.get("hidden_layers", [128, 64]))
    mx.eval(model.parameters())
    optimizer = optim.Adam(learning_rate=float(cfg.get("learning_rate", 0.001)))
    batch_size = int(cfg.get("batch_size", 64))
    epochs = int(cfg.get("epochs", 150))
    patience = int(cfg.get("early_stopping_patience", 20))
    loss_name = "mse" if task == "regression" else "cross_entropy"

    def loss_fn(model, xb, yb):
        logits = model(xb)
        if task == "regression":
            return mx.mean((logits - yb) ** 2)
        return nn.losses.cross_entropy(logits, yb, reduction="mean")

    loss_grad = nn.value_and_grad(model, loss_fn)
    X_mx = mx.array(X)
    if task == "regression":
        Y_mx = mx.array(Y, dtype=mx.float32)
    else:
        Y_mx = mx.array(Y, dtype=mx.int32)

    best_val = math.inf
    best_weights = None
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        order = np.random.permutation(train_i)
        batch_losses = []
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            loss, grads = loss_grad(model, X_mx[ids], Y_mx[ids])
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            batch_losses.append(float(loss.item()))
        val_loss = loss_fn(model, X_mx[val_i], Y_mx[val_i])
        mx.eval(val_loss)
        val_value = float(val_loss.item())
        history.append({"epoch": epoch, "train_loss": float(np.mean(batch_losses)), "validation_loss": val_value})
        print(f"Epoch {epoch:03d}/{epochs} train={np.mean(batch_losses):.6f} val={val_value:.6f}")
        if val_value < best_val - float(cfg.get("min_delta", 1e-6)):
            best_val, stale = val_value, 0
            # Save a true best checkpoint immediately; restore it after early stopping.
            model.save_weights(str(Path(cfg["model_dir"]) / "best_checkpoint.npz"))
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping after epoch {epoch}")
                break

    model.load_weights(str(Path(cfg["model_dir"]) / "best_checkpoint.npz"))
    mx.eval(model.parameters())
    test_logits = model(X_mx[test_i])
    mx.eval(test_logits)
    raw_pred = np.asarray(test_logits)
    if task == "regression":
        pred = raw_pred * y_scale + y_mean
        actual = raw_y[test_i]
        metrics = regression_metrics(pred, actual)
    else:
        pred_idx = np.argmax(raw_pred, axis=1)
        pred = np.asarray(class_values)[pred_idx]
        actual = raw_y[test_i, 0]
        metrics = {
            "accuracy": float(np.mean(pred == actual)),
            "class_values": class_values,
        }

    model_dir = Path(cfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(model_dir / "model.npz"))
    metadata = {
        "format_version": 2,
        "task": task,
        "features": features,
        "targets": targets,
        "hidden_layers": cfg.get("hidden_layers", [128, 64]),
        "input_dim": len(features),
        "output_dim": output_dim,
        "preprocessor": prep,
        "target_mean": None if y_mean is None else y_mean.tolist(),
        "target_scale": None if y_scale is None else y_scale.tolist(),
        "class_values": class_values,
        "metrics": metrics,
        "best_validation_loss": best_val,
        "training_rows": len(train_i),
        "validation_rows": len(val_i),
        "test_rows": len(test_i),
    }
    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    pd.DataFrame(history).to_csv(model_dir / "training_history.csv", index=False)
    if task == "regression":
        result = pd.DataFrame(actual, columns=[f"actual_{t}" for t in targets])
        for j, target in enumerate(targets):
            result[f"predicted_{target}"] = pred[:, j]
    else:
        result = pd.DataFrame({f"actual_{targets[0]}": actual, f"predicted_{targets[0]}": pred})
    result.to_csv(model_dir / "test_predictions.csv", index=False)
    (model_dir / "best_checkpoint.npz").unlink(missing_ok=True)
    print("\nTest metrics:")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved reusable model to: {model_dir.resolve()}")


def predict(config_path: str, input_csv: str, output_csv: str):
    cfg = read_config(config_path)
    model_dir = Path(cfg["model_dir"])
    with open(model_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format_version") != 2:
        raise ValueError("Unsupported model metadata version")
    df = pd.read_csv(input_csv)
    absent = [c for c in meta["features"] if c not in df.columns]
    if absent:
        raise ValueError(f"Prediction CSV is missing feature columns: {absent}")
    X = transform_x(df, meta["features"], meta["preprocessor"])
    model = MLP(meta["input_dim"], meta["output_dim"], meta["hidden_layers"])
    model.load_weights(str(model_dir / "model.npz"))
    model.eval()
    logits = model(mx.array(X))
    mx.eval(logits)
    values = np.asarray(logits)
    result = df.copy()
    if meta["task"] == "regression":
        values = values * np.asarray(meta["target_scale"]) + np.asarray(meta["target_mean"])
        for j, target in enumerate(meta["targets"]):
            result[f"predicted_{target}"] = values[:, j]
    else:
        indices = np.argmax(values, axis=1)
        classes = np.asarray(meta["class_values"])
        result[f"predicted_{meta['targets'][0]}"] = classes[indices]
        # Softmax confidence for the selected class.
        shifted = values - values.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        result["prediction_confidence"] = probs.max(axis=1)
    result.to_csv(output_csv, index=False)
    print(f"Wrote {len(result)} predictions to {Path(output_csv).resolve()}")
