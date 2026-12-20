"""Evaluation helpers. The point of this module is to make over-claiming hard:
every return statistic comes with a bootstrap interval and is computed on a strictly later time block."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def binary_report(y, p, lifts=(0.01, 0.02, 0.05)) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    out = {
        "n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if y.sum() > 0 else float("nan"),
    }
    order = np.argsort(-p)
    for q in lifts:
        k = max(int(len(y) * q), 1)
        prec = float(y[order[:k]].mean())
        out[f"precision@{int(q * 100)}%"] = prec
        out[f"lift@{int(q * 100)}%"] = prec / max(out["base_rate"], 1e-12)
    return out


def bootstrap_mean(x, n_boot: int = 2000, seed: int = 7, alpha: float = 0.05, groups=None):
    """Mean with a percentile bootstrap interval. With ``groups`` (e.g. token creator) whole groups are resampled, which
    keeps repeat launchers from making the interval look tighter than it is."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    x = x[ok]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    if groups is None:
        means = np.empty(n_boot)
        step = max(int(2e7 // len(x)), 1)
        for a in range(0, n_boot, step):
            b = min(a + step, n_boot)
            means[a:b] = x[rng.integers(0, len(x), size=(b - a, len(x)))].mean(axis=1)
    else:
        g = pd.factorize(np.asarray(groups)[ok])[0]
        sums, cnts = np.bincount(g, weights=x), np.bincount(g).astype(float)
        G = len(sums)
        means = np.empty(n_boot)
        step = max(int(2e7 // G), 1)
        for a in range(0, n_boot, step):
            b = min(a + step, n_boot)
            idx = rng.integers(0, G, size=(b - a, G))
            means[a:b] = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def ev_table(pred, ret, fractions=(0.005, 0.01, 0.02, 0.05, 0.10), groups=None) -> list[dict]:
    """Descriptive table of mean net return by score bucket. These are several looks at one test block: treat the
    pre-registered gate (``ev_at_threshold``) as the only headline number."""
    pred, ret = np.asarray(pred, float), np.asarray(ret, float)
    groups = None if groups is None else np.asarray(groups)
    order = np.argsort(-pred)
    rows = [{"selection": "all eligible", "n": int(len(ret)), **_ret_stats(ret, groups)}]
    for q in fractions:
        k = max(int(len(ret) * q), 1)
        rows.append({"selection": f"top {q * 100:g}% by score", "n": int(k),
                     **_ret_stats(ret[order[:k]], None if groups is None else groups[order[:k]])})
    return rows


def _ret_stats(r, groups=None) -> dict:
    m, lo, hi = bootstrap_mean(r, groups=groups)
    r = np.asarray(r, float)
    return {"mean_net_ret": m, "ci95_lo": lo, "ci95_hi": hi, "median_net_ret": float(np.nanmedian(r)),
            "win_rate": float(np.nanmean(r > 0)), "mean_net_ret_winsor99": float(np.nanmean(np.clip(r, None, np.nanquantile(r, 0.99))))}


def choose_threshold(pred_val, ret_val, min_trades: int = 150, clip=(-1.0, 3.0)):
    """Pick the score threshold with the best mean return on validation, keeping at least ``min_trades`` trades.
    Returns are clipped so that one extreme winner cannot decide the threshold."""
    pred_val, ret_val = np.asarray(pred_val, float), np.clip(np.asarray(ret_val, float), *clip)
    order = np.argsort(-pred_val)
    cs = np.cumsum(ret_val[order])
    ks = np.arange(1, len(ret_val) + 1)
    mean_k = cs / ks
    valid = ks >= min_trades
    if not valid.any():
        return float("inf")
    kbest = int(ks[valid][np.argmax(mean_k[valid])])
    return float(pred_val[order[kbest - 1]])


def ev_at_threshold(pred, ret, thr, groups=None) -> dict:
    sel = np.asarray(pred, float) >= thr
    if sel.sum() == 0:
        return {"n": 0}
    return {"n": int(sel.sum()), **_ret_stats(np.asarray(ret, float)[sel], None if groups is None else np.asarray(groups)[sel])}


def per_day(df: pd.DataFrame, pred_col: str, ret_col: str, thr: float, day_col: str = "detected_at") -> pd.DataFrame:
    d = df.assign(day=df[day_col].dt.strftime("%m-%d"))
    d = d[d[pred_col] >= thr]
    return d.groupby("day")[ret_col].agg(n="count", mean="mean", win=lambda s: (s > 0).mean()).reset_index()
