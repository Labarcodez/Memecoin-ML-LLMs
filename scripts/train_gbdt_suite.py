"""Train and honestly evaluate all LightGBM models (launch graduation, launch trade-EV, post-graduation rug / dump).

Protocol for every model:
  1. fit on the TRAIN block with early stopping on the VAL block (later in time),
  2. choose thresholds / calibration on VAL only,
  3. report metrics on the TEST block (latest in time) with bootstrap intervals,
  4. ship exactly the model that was evaluated (trained on TRAIN, calibrated on VAL) so every reported number describes the
     shipped artifact; live adaptation (scripts/adapt_live.py) is what keeps it current afterwards.
Trade returns are evaluated on standard-curve (non-Mayhem) launches only, with creator-clustered bootstrap intervals.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.data import launch as L  # noqa: E402
from mememl.data import postgrad as P  # noqa: E402
from mememl.eval import binary_report, choose_threshold, ev_at_threshold, ev_table, per_day, bootstrap_mean  # noqa: E402
from mememl.models import gbdt as G  # noqa: E402

REPORT = {}
POST_GRAD_ROUNDTRIP_COST = 0.035  # 2x0.35% DEX fee + 2x tip on a ~0.25 SOL position (assumption)


def log(*a):
    print(*a, flush=True)


def load_or_build_launch(con, T: int) -> pd.DataFrame:
    p = C.WORK_DIR / f"launch_T{T}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = L.build_launch_dataset(con, T)
    df.to_parquet(p)
    return df


def train_launch(df: pd.DataFrame, T: int):
    tr, va, te = (df[df.split == s].copy() for s in ("train", "val", "test"))
    for fs in ("live", "lite", "full"):
        F = L.feature_columns(fs)
        key = f"launch_T{T}_{fs}"
        # ---- graduation classifier (all launches) ----------------------------------------------
        t0 = time.time()
        m = G.fit("binary", F, tr, va, "grad")
        pv_raw, pt_raw = G.predict(m, va[F], "binary"), G.predict(m, te[F], "binary")
        cal_val = G.fit_calibrator(pv_raw, va.grad)  # calibration fitted on VAL only
        va["p_grad"], te["p_grad"] = G.apply_calibrator(pv_raw, cal_val), G.apply_calibrator(pt_raw, cal_val)
        rep = {"val": binary_report(va.grad, pv_raw), "test": binary_report(te.grad, pt_raw),
               "test_brier_calibrated_on_val": float(np.mean((te["p_grad"] - te.grad.astype(float)) ** 2)),
               "best_iteration": int(m.best_iteration_), "n_features": len(F), "seconds": round(time.time() - t0, 1),
               "train_rows": int(len(tr)), "train_positives": int(tr.grad.sum())}
        sm = te["std_curve"].to_numpy()
        rep["test_by_mode"] = {"standard_curve": binary_report(te.grad[sm], pt_raw[sm]), "mayhem": binary_report(te.grad[~sm], pt_raw[~sm])}
        # ---- trading the signal: standard-curve launches only, gate threshold chosen on VAL ------
        vs, ts = va[va.std_curve], te[te.std_curve]
        thr = choose_threshold(vs["p_grad"], vs["ret_net"], min_trades=100)
        gts = ts["creator_id"].to_numpy()
        rep["trade_population"] = {"val_rows": int(len(vs)), "test_rows": int(len(ts)), "rule": "non-Mayhem launches"}
        rep["exit_reason_share_test"] = {k: float(v) for k, v in ts["exit_reason"].value_counts(normalize=True).items()}
        rep["gate_threshold_p_grad"] = thr
        rep["gate_test_ev"] = ev_at_threshold(ts["p_grad"], ts["ret_net"], thr, groups=gts)
        rep["gate_val_ev"] = ev_at_threshold(vs["p_grad"], vs["ret_net"], thr, groups=vs["creator_id"].to_numpy())
        rep["ev_table_test_by_p_grad"] = ev_table(ts["p_grad"], ts["ret_net"], groups=gts)
        # A gate is only recommended if the validation-optimal threshold has a positive mean net return. Otherwise the
        # "optimum" is just the least-bad choice (usually: trade everything) and shipping it as a gate would be misleading.
        gate_ok = bool(rep["gate_val_ev"].get("n", 0) >= 100 and rep["gate_val_ev"].get("mean_net_ret", -1) > 0)
        rep["gate_recommended"] = gate_ok
        meta = {"name": f"{key}_grad", "T_seconds": T, "feature_set": fs, "trained_on": f"{C.DATA_START[:10]}..{C.TRAIN_END[:10]} (train block only)",
                "calibrated_on": "validation block", "dev_metrics_test": rep["test"], "gate_threshold_p_grad": thr if gate_ok else None,
                "gate_note": None if gate_ok else "no score threshold had a positive mean net return on the validation block; no gate is recommended",
                "version": "corpus-1", "target": f"graduates within {C.GRAD_WINDOW_S // 60} minutes of launch"}
        if fs == "live":  # reference distribution for drift monitoring (PSI) in the live loop
            meta["ref_bins"] = {f: ref_bins(tr[f].to_numpy(float)) for f in F}
            meta["ref_base_rate"] = float(tr["grad"].mean())
        G.save_bundle(C.MODELS_DIR / f"{key}_grad", m, "binary", F, meta, cal_val)
        REPORT[f"{key}_grad"] = rep
        pd.concat([va[["mint", "split"]].assign(p_raw=pv_raw, p_cal=va["p_grad"]),
                   te[["mint", "split"]].assign(p_raw=pt_raw, p_cal=te["p_grad"])]).to_parquet(
            C.WORK_DIR / f"preds_{key}_grad.parquet")
        log(f"[{key}_grad] val AUC {rep['val']['auc']:.3f} test AUC {rep['test']['auc']:.3f} PR {rep['test']['pr_auc']:.3f} "
            f"base {rep['test']['base_rate']:.3f} gate n={rep['gate_test_ev'].get('n')} "
            f"mean={rep['gate_test_ev'].get('mean_net_ret', float('nan')):+.3f} "
            f"CI[{rep['gate_test_ev'].get('ci95_lo', float('nan')):+.3f},{rep['gate_test_ev'].get('ci95_hi', float('nan')):+.3f}]")
        # ---- net-return regressor (standard-curve launches) -----------------------------------------
        t0 = time.time()
        clip = (-0.6, 2.0)
        trk, vak = tr[tr.std_curve].dropna(subset=["ret_net"]), va[va.std_curve].dropna(subset=["ret_net"])
        tek = te[te.std_curve].dropna(subset=["ret_net"])
        r = G.fit("regression", F, trk, vak, "ret_net", clip=clip)
        pv, pt2 = G.predict(r, vak[F], "regression"), G.predict(r, tek[F], "regression")
        thr_e = choose_threshold(pv, vak["ret_net"], min_trades=100)
        rep2 = {"best_iteration": int(r.best_iteration_), "threshold_pred_ret": thr_e,
                "test_ev_at_threshold": ev_at_threshold(pt2, tek["ret_net"], thr_e, groups=tek["creator_id"].to_numpy()),
                "val_ev_at_threshold": ev_at_threshold(pv, vak["ret_net"], thr_e, groups=vak["creator_id"].to_numpy()),
                "ev_table_test": ev_table(pt2, tek["ret_net"], groups=tek["creator_id"].to_numpy()), "seconds": round(time.time() - t0, 1)}
        tek = tek.assign(pred=pt2)
        rep2["per_day_test_at_threshold"] = per_day(tek, "pred", "ret_net", thr_e).to_dict("records")
        G.save_bundle(C.MODELS_DIR / f"{key}_ev", r, "regression", F,
                      {"name": f"{key}_ev", "T_seconds": T, "feature_set": fs,
                       "threshold_pred_ret": thr_e if rep2["val_ev_at_threshold"].get("mean_net_ret", -1) > 0 else None,
                       "target": "net return of simulated bonding-curve trade, clipped to [-0.6, 2.0]",
                       "trained_on": f"{C.DATA_START[:10]}..{C.TRAIN_END[:10]} (train block only)"})
        REPORT[f"{key}_ev"] = rep2
        e = rep2["test_ev_at_threshold"]
        log(f"[{key}_ev] test @thr n={e.get('n')} mean={e.get('mean_net_ret', float('nan')):+.3f} "
            f"CI[{e.get('ci95_lo', float('nan')):+.3f},{e.get('ci95_hi', float('nan')):+.3f}] "
            f"(all eligible mean {rep2['ev_table_test'][0]['mean_net_ret']:+.3f})")
    return None


def policy_return(g: pd.DataFrame, p_col: str, thr: float) -> float:
    """Entry at the first checkpoint (5 min), hold until model says exit or 55 min; net of costs."""
    g = g.sort_values("checkpoint_s")
    p0 = g["price_now"].iloc[0]
    for _, r in g.iterrows():
        if r[p_col] >= thr:
            return r["price_now"] / p0 - 1 - POST_GRAD_ROUNDTRIP_COST
    return g["price_now"].iloc[-1] / p0 - 1 - POST_GRAD_ROUNDTRIP_COST


def train_postgrad(con):
    df = P.build_postgrad_dataset(con)
    df.to_parquet(C.WORK_DIR / "postgrad.parquet")
    F = P.POSTGRAD_FEATURES
    log(f"postgrad rows {len(df)}, tokens {df.mint.nunique()}")
    tr, va, te = (df[df.split == s].copy() for s in ("train", "val", "test"))
    # ---- rug / failure risk at the 5-minute checkpoint ----------------------------------------
    cp = lambda d: d[d.checkpoint_s == 300].dropna(subset=["fail"])
    for target in ("fail", "rug"):
        a, b, c = cp(tr), cp(va), cp(te)
        a, b, c = a.dropna(subset=[target]), b.dropna(subset=[target]), c.dropna(subset=[target])
        params = {"min_child_samples": 30, "num_leaves": 15, "learning_rate": 0.03}
        m = G.fit("binary", F, a, b, target, params=params)
        pv, pt = G.predict(m, b[F], "binary"), G.predict(m, c[F], "binary")
        rep = {"val": binary_report(b[target], pv), "test": binary_report(c[target], pt), "best_iteration": int(m.best_iteration_),
               "definition": {"fail": "price at +60 min is >=50% below the checkpoint price", "rug": "price or liquidity falls >=80% below the checkpoint level at some point in the next 60 min"}[target] + " (forward-only labels)"}
        G.save_bundle(C.MODELS_DIR / f"postgrad_{target}", m, "binary", F,
                      {"name": f"postgrad_{target}", "checkpoint_s": 300, "dev_metrics_test": rep["test"], "version": "corpus-1",
                       "target": rep["definition"], "calibrated_on": "validation block"},
                      G.fit_calibrator(pv, b[target]) if b[target].nunique() > 1 else None)
        REPORT[f"postgrad_{target}"] = rep
        log(f"[postgrad_{target}] val AUC {rep['val']['auc']:.3f} test AUC {rep['test']['auc']:.3f} (test n={rep['test']['n']}, pos={rep['test']['positives']})")
    # ---- dump-ahead / exit timing ------------------------------------------------------------
    params = {"min_child_samples": 60, "num_leaves": 15, "learning_rate": 0.03}
    m = G.fit("binary", F, tr, va, "dump60", params=params)
    pv, pt = G.predict(m, va[F], "binary"), G.predict(m, te[F], "binary")
    rep = {"val": binary_report(va.dump60, pv), "test": binary_report(te.dump60, pt), "best_iteration": int(m.best_iteration_),
           "definition": "price falls >=20% below the current price at some point in the next 60 minutes"}
    va = va.assign(p=pv)
    te = te.assign(p=pt)
    # exit policy: enter every graduate at the 5-minute checkpoint, compare fixed hold vs model-assisted exit
    best_thr, best_val = None, -9
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        rv = va.groupby("mint").apply(lambda g: policy_return(g, "p", thr), include_groups=False)
        if rv.mean() > best_val:
            best_thr, best_val = thr, rv.mean()
    hold_v = va.groupby("mint").apply(lambda g: policy_return(g, "p", 9.9), include_groups=False)
    hold_t = te.groupby("mint").apply(lambda g: policy_return(g, "p", 9.9), include_groups=False)
    pol_t = te.groupby("mint").apply(lambda g: policy_return(g, "p", best_thr), include_groups=False)
    rep["exit_policy"] = {
        "entry": "every graduated token at its 5-minute checkpoint (no selection)", "hold_until": "55 minutes",
        "dump_threshold_chosen_on_val": best_thr,
        "test_hold_only": dict(zip(("mean", "ci_lo", "ci_hi"), bootstrap_mean(hold_t))),
        "test_model_exit": dict(zip(("mean", "ci_lo", "ci_hi"), bootstrap_mean(pol_t))),
        "test_n_tokens": int(len(hold_t)), "val_hold_only_mean": float(hold_v.mean()), "val_model_exit_mean": float(best_val),
        "test_worst_5pct_hold": float(np.quantile(hold_t, 0.05)), "test_worst_5pct_model_exit": float(np.quantile(pol_t, 0.05)),
    }
    G.save_bundle(C.MODELS_DIR / "postgrad_dump60", m, "binary", F,
                  {"name": "postgrad_dump60", "dump_threshold": best_thr, "dev_metrics_test": rep["test"], "version": "corpus-1",
                   "calibrated_on": "validation block"},
                  G.fit_calibrator(pv, va.dump60))
    REPORT["postgrad_dump60"] = rep
    x = rep["exit_policy"]
    log(f"[postgrad_dump60] test AUC {rep['test']['auc']:.3f}; exit policy hold mean {x['test_hold_only']['mean']:+.3f} "
        f"vs model-exit {x['test_model_exit']['mean']:+.3f} (thr {best_thr})")


def ref_bins(x: np.ndarray, n: int = 10) -> dict:
    """Reference distribution for PSI: unique decile edges plus the fraction of reference rows in each bin (handles ties)."""
    x = x[np.isfinite(x)]
    edges = np.unique(np.nanquantile(x, np.linspace(0, 1, n + 1)[1:-1]))
    props = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / max(len(x), 1)
    return {"edges": [float(e) for e in edges], "props": [float(p) for p in props]}


def main():
    con = L.connect()
    L.prepare_tables(con)
    (C.MODELS_DIR).mkdir(exist_ok=True)
    (C.MODELS_DIR / "curve_map.json").write_text(json.dumps(L.fit_curve_map(con)))
    for T in C.DECISION_SECONDS:
        df = load_or_build_launch(con, T)
        log(f"== launch T={T}: {len(df)} rows")
        train_launch(df, T)
    train_postgrad(con)
    C.REPORTS_DIR.mkdir(exist_ok=True)
    (C.REPORTS_DIR / "gbdt_metrics.json").write_text(json.dumps(REPORT, indent=2, default=float))
    log("done")


if __name__ == "__main__":
    main()
