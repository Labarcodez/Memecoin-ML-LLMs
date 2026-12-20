"""LightGBM models with a tiny, dependency-light bundle format (text booster + JSON metadata)."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

BINARY = dict(objective="binary", learning_rate=0.04, num_leaves=31, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_estimators=1500, verbose=-1, n_jobs=2)
REGRESSION = dict(objective="regression", learning_rate=0.04, num_leaves=31, min_child_samples=200, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_estimators=1500, verbose=-1, n_jobs=2)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(task: str, features: list[str], tr: pd.DataFrame, va: pd.DataFrame, target: str, clip=None, params=None):
    base = dict(BINARY if task == "binary" else REGRESSION)
    base.update(params or {})
    y = lambda d: (d[target].clip(*clip) if clip else d[target]).astype(float if task == "regression" else int)
    cls = lgb.LGBMClassifier if task == "binary" else lgb.LGBMRegressor
    m = cls(**base)
    m.fit(tr[features], y(tr), eval_set=[(va[features], y(va))], eval_metric="auc" if task == "binary" else "l2",
          callbacks=[lgb.early_stopping(60, verbose=False)])
    return m


def refit(task: str, features, df: pd.DataFrame, target: str, n_iter: int, clip=None, params=None):
    base = dict(BINARY if task == "binary" else REGRESSION)
    base.update(params or {})
    base["n_estimators"] = n_iter
    y = (df[target].clip(*clip) if clip else df[target]).astype(float if task == "regression" else int)
    cls = lgb.LGBMClassifier if task == "binary" else lgb.LGBMRegressor
    m = cls(**base)
    m.fit(df[features], y)
    return m


def predict(m, X, task: str) -> np.ndarray:
    return m.predict_proba(X)[:, 1] if task == "binary" else m.predict(X)


def fit_calibrator(p_raw, y) -> dict:
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(_logit(np.asarray(p_raw)).reshape(-1, 1), np.asarray(y).astype(int))
    return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}


def apply_calibrator(p_raw, cal: dict) -> np.ndarray:
    z = cal["a"] * _logit(np.asarray(p_raw)) + cal["b"]
    return 1 / (1 + np.exp(-z))


def save_bundle(out_dir: Path, m, task: str, features: list[str], meta: dict, calibrator: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    m.booster_.save_model(str(out_dir / "model.txt"))
    (out_dir / "bundle.json").write_text(json.dumps(
        {"task": task, "features": features, "calibrator": calibrator, **meta}, indent=2, default=float))


class Bundle:
    """Load a saved model and score a DataFrame that has the feature columns."""

    def __init__(self, out_dir: Path):
        out_dir = Path(out_dir)
        self.meta = json.loads((out_dir / "bundle.json").read_text())
        self.booster = lgb.Booster(model_file=str(out_dir / "model.txt"))
        res = self.meta.get("residual_model")  # optional live-adaptation trees added on top of the base model
        self.residual = lgb.Booster(model_file=str(out_dir / res)) if res and (out_dir / res).exists() else None
        self.features = self.meta["features"]
        self.task = self.meta["task"]

    def raw_score(self, df: pd.DataFrame) -> np.ndarray:
        z = self.booster.predict(df[self.features], raw_score=True)
        return z + self.residual.predict(df[self.features], raw_score=True) if self.residual is not None else z

    def predict(self, df: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        if self.task != "binary":
            return self.booster.predict(df[self.features])
        raw = 1 / (1 + np.exp(-self.raw_score(df)))
        if calibrated and self.meta.get("calibrator"):
            return apply_calibrator(raw, self.meta["calibrator"])
        return raw
