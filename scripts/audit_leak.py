"""Feature-group ablation that exposed (and documents) the label leak in the holder-concentration fields.

Run on the T=120 launch population. A feature group that adds ~0.10 AUC on top of the causal baseline is not
information available at decision time; here the holder fields (graduates sit at a 20-holder cap) were measured
after the fact. They are listed in mememl.data.launch.LEAKY_EXCLUDED and never used by any shipped model.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.data.launch import FULL_FEATURES, LEAKY_EXCLUDED, LITE_FEATURES  # noqa: E402

warnings.filterwarnings("ignore")

GROUPS = {
    "creator": ["creator_past_tokens", "creator_past_rugs"],
    "dev": ["initial_buy_sol", "dev_buy_pct", "launch_snipe_delta_sol"],
    "flow": ["buy_ratio_count", "buy_pressure_vol", "net_flow_sol", "largest_buy_sol", "largest_sell_sol", "wallets_max", "wallets_sum"],
    "meta": ["is_mayhem", "is_cashback"],
    "HOLDER (leaky, excluded)": list(LEAKY_EXCLUDED),
}


def main():
    df = pd.read_parquet(C.WORK_DIR / "launch_T120.parquet")
    tr, va = df[df.split == "train"], df[df.split == "val"]

    def run(F):
        F = [f for f in dict.fromkeys(F) if f in df.columns]
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=2)
        m.fit(tr[F], tr.grad.astype(int))
        return float(roc_auc_score(va.grad, m.predict_proba(va[F])[:, 1]))

    out = {"split": "val, T=120", "lite_baseline": run(LITE_FEATURES)}
    for name, cols in GROUPS.items():
        out[f"lite + {name}"] = run(LITE_FEATURES + cols)
    out["shipped full features (leaky fields removed)"] = run(FULL_FEATURES)
    out["full + leaky fields (do not use)"] = run(FULL_FEATURES + list(LEAKY_EXCLUDED))
    import duckdb
    t = duckdb.connect().execute(f"""SELECT (graduated_at IS NOT NULL) AS grad, median(initial_holder_count) AS med_holders,
                  quantile_cont(initial_holder_count, 0.9) AS p90_holders FROM read_parquet('{C.HF_DIR / "tokens.parquet"}')
                  WHERE detected_at >= TIMESTAMPTZ '{C.DATA_START}' GROUP BY 1 ORDER BY 1""").fetchdf()
    out["initial_holder_count_by_outcome"] = {("graduates" if r.grad else "non_graduates"): {"median": float(r.med_holders), "p90": float(r.p90_holders)}
                                              for r in t.itertuples()}
    (C.REPORTS_DIR / "leak_audit.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(f"{k:50s} {v}")


if __name__ == "__main__":
    main()
