"""Fine-tune the name/symbol language model and save scores for stacking.

Usage: python scripts/train_name_lm.py [--neg-ratio 20] [--epochs 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.data import launch as L  # noqa: E402
from mememl.models.name_lm import (  # noqa: E402
    load_name_model, make_text, predict_logits, save_name_model, train_name_model,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-ratio", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--budget-s", type=int, default=1500)
    args = ap.parse_args()

    con = L.connect()
    tok = con.execute("SELECT mint, name, symbol, grad, split FROM tok").fetchdf()
    tok["text"] = [make_text(n, s) for n, s in zip(tok["name"], tok["symbol"])]
    tok["y"] = tok["grad"].fillna(False).astype(bool).astype(int)
    rng = np.random.default_rng(C.SEED)

    tr = tok[tok.split == "train"]
    pos, neg = tr[tr.y == 1], tr[tr.y == 0]
    neg = neg.sample(n=min(len(neg), len(pos) * args.neg_ratio), random_state=C.SEED)
    sub = pd.concat([pos, neg]).sample(frac=1.0, random_state=C.SEED)
    print(f"train subset: {len(sub)} rows, {len(pos)} positives", flush=True)

    t0 = time.time()
    model, tokenizer = train_name_model(
        sub.text.tolist(), sub.y.to_numpy(), epochs=args.epochs, log=lambda s: print(s, flush=True),
        time_budget_s=args.budget_s,
    )
    print(f"trained in {time.time() - t0:.0f}s", flush=True)

    out = {}
    scored = []
    for split in ("val", "test"):
        d = tok[tok.split == split]
        # Score every token that appears in a launch dataset plus a random sample of the rest for the global AUC.
        logits = predict_logits(model, tokenizer, d.text.tolist())
        d = d.assign(name_logit=logits)
        scored.append(d[["mint", "split", "name_logit"]])
        out[split] = {
            "n": int(len(d)), "positives": int(d.y.sum()),
            "auc": float(roc_auc_score(d.y, logits)), "pr_auc": float(average_precision_score(d.y, logits)),
            "base_rate": float(d.y.mean()),
        }
        print(split, out[split], flush=True)
    pd.concat(scored).to_parquet(C.WORK_DIR / "name_scores.parquet")

    meta = {
        "base_model": "sentence-transformers/all-MiniLM-L6-v2", "train_rows": int(len(sub)),
        "train_positives": int(len(pos)), "epochs": args.epochs, "metrics": out,
        "task": "P(graduate | name, symbol); trained on launches from the post-outage window (see mememl/config.py), train block only",
    }
    save_name_model(model, tokenizer, C.MODELS_DIR / "name_lm", meta)
    (C.REPORTS_DIR / "name_lm_metrics.json").write_text(json.dumps(meta, indent=2))
    # round-trip check of the saved artifact
    m2, t2 = load_name_model(C.MODELS_DIR / "name_lm")
    chk = predict_logits(m2, t2, tok[tok.split == "test"].text.head(512).tolist())
    ref = predict_logits(model, tokenizer, tok[tok.split == "test"].text.head(512).tolist())
    print("fp16 round-trip max abs logit diff:", float(np.abs(chk - ref).max()), flush=True)


if __name__ == "__main__":
    main()
