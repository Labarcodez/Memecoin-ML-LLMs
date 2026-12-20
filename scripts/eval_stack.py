"""Does the language model / TapeGPT add anything on top of the market-data GBDT?

For each decision time T and feature set, stack [GBDT logit, name-LM logit, TapeGPT logit] with a logistic regression
fit on the VAL block only, and compare held-out TEST AUC against the GBDT alone with a paired bootstrap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.eval import ev_table  # noqa: E402


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def paired_auc_diff(y, a, b, n=500, seed=7):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    diffs = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        if y[s].sum() in (0, len(s)):
            continue
        diffs.append(roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]))
    return float(np.mean(diffs)), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def cv_val_auc(X, y, folds=5, seed=3):
    """Cross-validated AUC on the validation block, used to pick the stack without looking at the test block."""
    from sklearn.model_selection import StratifiedKFold
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        oof[b] = LogisticRegression(C=1.0, max_iter=1000).fit(X[a], y[a]).decision_function(X[b])
    return float(roc_auc_score(y, oof))


def main():
    names = pd.read_parquet(C.WORK_DIR / "name_scores.parquet")[["mint", "name_logit"]]
    tape = pd.read_parquet(C.WORK_DIR / "tape_scores.parquet")
    out = {}
    for T in C.DECISION_SECONDS:
        pop = pd.read_parquet(C.WORK_DIR / f"launch_T{T}.parquet", columns=["mint", "split", "grad", "ret_net", "std_curve", "creator_id"])
        pop = pop[pop.split.isin(["val", "test"])].merge(names, on="mint", how="left").merge(
            tape[tape["T"] == T][["mint", "tape_logit"]], on="mint", how="left")
        for fs in ("live", "lite", "full"):
            g = pd.read_parquet(C.WORK_DIR / f"preds_launch_T{T}_{fs}_grad.parquet")[["mint", "p_cal"]].rename(columns={"p_cal": "gbdt_p"})
            d = pop.merge(g, on="mint").dropna(subset=["name_logit", "tape_logit", "gbdt_p"])
            d["gbdt_logit"] = logit(d["gbdt_p"].to_numpy())
            va, te = d[d.split == "val"], d[d.split == "test"]
            y_te = te["grad"].astype(int).to_numpy()
            combos = {"gbdt": ["gbdt_logit"], "gbdt+name": ["gbdt_logit", "name_logit"],
                      "gbdt+tape": ["gbdt_logit", "tape_logit"], "gbdt+name+tape": ["gbdt_logit", "name_logit", "tape_logit"],
                      "name only": ["name_logit"], "tape only": ["tape_logit"]}
            res, scores = {}, {}
            for k, cols in combos.items():
                lr = LogisticRegression(C=1.0, max_iter=1000).fit(va[cols], va["grad"].astype(int))
                s = lr.decision_function(te[cols])
                scores[k] = s
                res[k] = {"test_auc": float(roc_auc_score(y_te, s)), "test_pr_auc": float(average_precision_score(y_te, s)),
                          "coef": dict(zip(cols, [float(c) for c in lr.coef_[0]]))}
            for k in ("gbdt+name", "gbdt+tape", "gbdt+name+tape"):
                m, lo, hi = paired_auc_diff(y_te, scores[k], scores["gbdt"])
                res[k]["auc_gain_vs_gbdt"] = {"mean": m, "ci95_lo": lo, "ci95_hi": hi}
            y_va = va["grad"].astype(int).to_numpy()
            for k in ("gbdt", "gbdt+name", "gbdt+tape", "gbdt+name+tape"):
                res[k]["val_cv_auc"] = cv_val_auc(va[combos[k]].to_numpy(), y_va)
            # The stack is chosen on VALIDATION (cross-validated), never on the test block; ties go to the simpler model.
            best = "gbdt"
            for k in ("gbdt+name", "gbdt+tape", "gbdt+name+tape"):
                if res[k]["val_cv_auc"] > res[best]["val_cv_auc"] + 0.001:
                    best = k
            std = te["std_curve"].to_numpy() & te["ret_net"].notna().to_numpy()
            ev = ev_table(scores[best][std], te["ret_net"].to_numpy()[std], groups=te["creator_id"].to_numpy()[std])
            out[f"T{T}_{fs}"] = {"n_test": int(len(te)), "positives": int(y_te.sum()), "results": res, "best_stack": best,
                                 "ev_table_best_stack": ev}
            print(f"T={T} {fs:5s} n={len(te)} " + " | ".join(f"{k} {res[k]['test_auc']:.3f}" for k in combos), flush=True)
            for k in ("gbdt+name", "gbdt+tape", "gbdt+name+tape"):
                g_ = res[k]["auc_gain_vs_gbdt"]
                print(f"      {k:15s} gain {g_['mean']:+.4f} CI[{g_['ci95_lo']:+.4f},{g_['ci95_hi']:+.4f}]", flush=True)
    (C.REPORTS_DIR / "stack_metrics.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
