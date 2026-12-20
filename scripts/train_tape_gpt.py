"""Train TapeGPT (small GPT over minute-by-minute launch tape) and score the launch populations.

    python scripts/train_tape_gpt.py [--epochs 6]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.data import launch as L  # noqa: E402
from mememl.eval import binary_report  # noqa: E402
from mememl.models import tape_gpt as TG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--budget-s", type=int, default=1500)
    args = ap.parse_args()
    con = L.connect()
    tok = con.execute("SELECT mint, grad, s2g, split FROM tok WHERE split IN ('train','val','test')").fetchdf()
    mints = tok["mint"].tolist()
    bars = con.execute(f"""SELECT mint, off, trade_count, buy_volume_sol, sell_volume_sol, price_open, price_close, curve
                           FROM bars WHERE off < {TG.N_MIN * 60}""").fetchdf()
    x, cum = TG.build_sequences(bars, mints)
    y = tok["grad"].fillna(False).to_numpy().astype(bool).astype(int)
    s2g = tok["s2g"].fillna(1e9).to_numpy()
    p_idx = np.arange(x.shape[1])[None, :]
    already_grad = (y[:, None] == 1) & (s2g[:, None] <= p_idx * 60)
    elig = (cum >= 5) & ~already_grad & (p_idx >= 1)
    elig[:, -1] = False
    split = tok["split"].to_numpy()
    tr_rows = np.where((split == "train") & elig.any(axis=1))[0]
    print(f"train sequences {len(tr_rows)} (positives {y[tr_rows].sum()}), vocab {TG.VOCAB}", flush=True)

    t0 = time.time()
    model = TG.train_tape_gpt(x[tr_rows], y[tr_rows], elig[tr_rows], epochs=args.epochs,
                              log=lambda s: print(s, flush=True), time_budget_s=args.budget_s)
    print(f"trained in {time.time() - t0:.0f}s, params {sum(p.numel() for p in model.parameters()):,}", flush=True)

    out, scores = {}, []
    rows = np.where(np.isin(split, ["val", "test"]))[0]
    logits, nll = TG.predict_positions(model, x[rows])
    for T in C.DECISION_SECONDS:
        p = T // 60
        pop = pd.read_parquet(C.WORK_DIR / f"launch_T{T}.parquet", columns=["mint", "split", "grad"])
        sc = pd.DataFrame({"mint": np.array(mints)[rows], "tape_logit": logits[:, p], "tape_nll_last": nll[:, p - 1]})
        sc = pop.merge(sc, on="mint")
        scores.append(sc.assign(T=T))
        for s in ("val", "test"):
            d = sc[sc.split == s]
            out[f"T{T}_{s}"] = binary_report(d.grad, d.tape_logit)
            print(f"T={T} {s}: AUC {out[f'T{T}_{s}']['auc']:.3f} PR {out[f'T{T}_{s}']['pr_auc']:.3f} (n={len(d)})", flush=True)
    pd.concat(scores).to_parquet(C.WORK_DIR / "tape_scores.parquet")
    n_par = sum(p.numel() for p in model.parameters())
    TG.save_tape_gpt(model, C.MODELS_DIR / "tape_gpt", {"params": n_par, "epochs": args.epochs, "metrics": out,
                                                       "trained_on": "launches from the post-outage window (see mememl/config.py), train block only"})
    (C.REPORTS_DIR / "tape_gpt_metrics.json").write_text(json.dumps(out, indent=2, default=float))
    # artifact round trip
    m2 = TG.load_tape_gpt(C.MODELS_DIR / "tape_gpt")
    l2, _ = TG.predict_positions(m2, x[rows[:256]])
    print("round-trip max abs diff:", float(np.abs(l2 - logits[:256]).max()), flush=True)


if __name__ == "__main__":
    main()
