"""Continuous adaptation: champion/challenger retraining on live, forward-labelled data, with drift monitoring.

What "24/7 learning" means here (and what it does not):
  * Every cycle the collector adds fresh labelled launches. The adapter fits a CHALLENGER (the champion's trees plus
    a few new trees fit on recent live data, with recent examples weighted up, then re-calibrated).
  * Examples are split in time order into FIT / CAL / HOLDOUT slices. The challenger's new trees are fit on FIT with the
    champion's full raw score (base + any earlier residual trees) as init_score.
  * BOTH models get the same recalibration procedure: a Platt calibrator fit on the CAL slice. The challenger replaces
    the champion ONLY if the recalibrated challenger beats the recalibrated champion on HOLDOUT (log-loss must improve
    and AUC must not drop). Comparing a freshly calibrated challenger with a champion that still carries the old corpus
    calibrator would credit "recalibration" as "learning", so that comparison is logged ("as shipped") but not used.
  * Residual trees accumulate: a promotion text-merges the earlier residual trees and the new ones into one
    ``residual.txt``, so earlier adaptations are never dropped.
  * It cannot create an edge that is not in the data. It keeps the model calibrated and tracks regime change; the
    rolling live paper-trading report is what tells you whether the gate is making money after costs.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from mememl import config as C
from mememl.eval import bootstrap_mean
from mememl.models import gbdt as G

MIN_EXAMPLES = 1500
MIN_POSITIVES = 40
NEW_TREES = 60
FIT_FRAC, CAL_FRAC = 0.5, 0.2  # remaining 0.3 is the holdout
MIN_POS_FIT, MIN_POS_CAL, MIN_POS_HO = 20, 10, 10
MIN_LOGLOSS_GAIN, MAX_AUC_DROP = 0.002, 0.005


def psi(ref: dict, x: np.ndarray, eps: float = 1e-4) -> float:
    """Population stability index of ``x`` against a stored reference ({"edges", "props"}, see train_gbdt_suite.ref_bins)."""
    x = x[np.isfinite(x)]
    if len(x) < 50 or not ref or not ref.get("edges"):
        return float("nan")
    edges = np.asarray(ref["edges"], dtype=float)
    exp = np.clip(np.asarray(ref["props"], dtype=float), eps, None)
    cur = np.clip(np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x), eps, None)
    return float(np.sum((cur - exp) * np.log(cur / exp)))


def drift_report(bundle: G.Bundle, live: pd.DataFrame) -> dict:
    """PSI per feature against the stored reference bins. Bundles trained before ``ref_bins`` existed carry the older
    ``ref_quantiles`` (uniform-decile) key; that reference is not comparable under ties, so PSI is reported as NaN."""
    rq = bundle.meta.get("ref_bins")
    legacy = rq is None and "ref_quantiles" in bundle.meta
    rq = rq or {}
    out = {f: psi(rq[f], live[f].to_numpy(float)) for f in bundle.features if f in rq and f in live}
    vals = [v for v in out.values() if np.isfinite(v)]
    return {"psi": out, "max_psi": float(max(vals)) if vals else float("nan"), "legacy_reference": legacy,
            "base_rate_live": float(live["grad"].mean()), "base_rate_reference": bundle.meta.get("ref_base_rate"),
            "n": int(len(live))}


def _sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def _ll(y, p) -> float:
    return float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))


def should_promote(ll_champ: float, ll_ch: float, auc_champ: float, auc_ch: float) -> bool:
    """Promotion rule on the holdout: log-loss must improve by MIN_LOGLOSS_GAIN and AUC may not drop by more than MAX_AUC_DROP."""
    return bool((ll_ch < ll_champ - MIN_LOGLOSS_GAIN) and (auc_ch >= auc_champ - MAX_AUC_DROP))


def merge_boosters(text_a: str, text_b: str) -> str:
    """Concatenate the trees of two LightGBM text models that share features and objective into one model.

    Raw score of the result = raw score of A + raw score of B (verified in the tests to 1e-12). ``tree_sizes`` is rebuilt
    because LightGBM uses it to slice the tree blocks when loading."""
    def blocks(txt):
        start = txt.index("\nTree=0\n") + 1
        end = txt.index("end of trees")
        return [p for p in re.split(r"(?=^Tree=\d+\n)", txt[start:end], flags=re.M) if p], start, end

    ba, start_a, end_a = blocks(text_a)
    bb, _, _ = blocks(text_b)
    allb = [re.sub(r"^Tree=\d+\n", f"Tree={i}\n", p, count=1) for i, p in enumerate(ba + bb)]
    sizes = " ".join(str(len(p.encode())) for p in allb)
    head = re.sub(r"tree_sizes=[\d ]+\n", f"tree_sizes={sizes}\n", text_a[:start_a], count=1)
    return head + "".join(allb) + text_a[end_a:]


def adapt_one(T: int, log_path: Path) -> dict:
    """Try to improve ``launch_T{T}_live_grad`` from live examples. Returns the decision record."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec = {"time": now, "T": T, "action": "none"}
    ex_path = C.LIVE_DIR / f"examples_T{T}.parquet"
    mdir = C.MODELS_DIR / f"launch_T{T}_live_grad"
    if not ex_path.exists() or not (mdir / "bundle.json").exists():
        rec["reason"] = "no live examples or no champion yet"
        return _log(rec, log_path)
    ex = pd.read_parquet(ex_path)
    rec["n_examples_raw"] = int(len(ex))
    if "eligible" in ex:  # candle-proxy of the training rule (trades_total >= 5); legacy examples have no flag
        ex = ex[ex["eligible"].fillna(False).astype(bool)]
    ex = ex.sort_values("created_ts").reset_index(drop=True)
    champ = G.Bundle(mdir)
    rec.update(n_examples=int(len(ex)), n_positives=int(ex["grad"].sum()), champion=champ.meta.get("version"))
    rec["drift"] = drift_report(champ, ex.tail(2000))
    if len(ex) < MIN_EXAMPLES or ex["grad"].sum() < MIN_POSITIVES:
        rec["reason"] = f"waiting for data (need >= {MIN_EXAMPLES} examples and >= {MIN_POSITIVES} positives)"
        return _log(rec, log_path)
    i1, i2 = int(len(ex) * FIT_FRAC), int(len(ex) * (FIT_FRAC + CAL_FRAC))
    fit, cal, ho = ex.iloc[:i1], ex.iloc[i1:i2], ex.iloc[i2:]
    if fit["grad"].sum() < MIN_POS_FIT or cal["grad"].sum() < MIN_POS_CAL or ho["grad"].sum() < MIN_POS_HO:
        rec["reason"] = (f"too few positives in a time block (fit/cal/holdout = {int(fit['grad'].sum())}/"
                         f"{int(cal['grad'].sum())}/{int(ho['grad'].sum())}, need {MIN_POS_FIT}/{MIN_POS_CAL}/{MIN_POS_HO})")
        return _log(rec, log_path)
    F = champ.features
    # --- new trees on the FIT slice, on top of the champion's FULL raw score (base + earlier residual trees).
    # Newest examples count most (half-life 3 days).
    age = (fit["created_ts"].max() - fit["created_ts"]).to_numpy() / 86400
    ds = lgb.Dataset(fit[F], fit["grad"].astype(int), weight=0.5 ** (age / 3.0), init_score=champ.raw_score(fit))
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2, seed=7)
    new = lgb.train(params, ds, num_boost_round=NEW_TREES)
    champ_raw = lambda d: champ.raw_score(d)
    ch_raw = lambda d: champ.raw_score(d) + new.predict(d[F], raw_score=True)
    # --- identical recalibration for both, on the CAL slice
    cal_champ = G.fit_calibrator(_sig(champ_raw(cal)), cal["grad"])
    cal_ch = G.fit_calibrator(_sig(ch_raw(cal)), cal["grad"])
    y = ho["grad"].astype(int).to_numpy()
    p_champ_ho = G.apply_calibrator(_sig(champ_raw(ho)), cal_champ)
    p_ch_ho = G.apply_calibrator(_sig(ch_raw(ho)), cal_ch)
    p_shipped_ho = champ.predict(ho)  # champion exactly as deployed (corpus calibrator) - reference only
    ll_champ, ll_ch = _ll(y, p_champ_ho), _ll(y, p_ch_ho)
    auc_champ, auc_ch = float(roc_auc_score(y, p_champ_ho)), float(roc_auc_score(y, p_ch_ho))
    rec.update(slices={"fit": int(len(fit)), "cal": int(len(cal)), "holdout": int(len(ho))},
               champion_logloss_as_shipped=_ll(y, p_shipped_ho), champion_auc_as_shipped=float(roc_auc_score(y, p_shipped_ho)),
               champion_logloss=ll_champ, challenger_logloss=ll_ch, champion_auc=auc_champ, challenger_auc=auc_ch,
               champion_calibrator_refit=cal_champ, holdout_n=int(len(ho)))
    if not should_promote(ll_champ, ll_ch, auc_champ, auc_ch):
        rec["action"] = "kept_champion"
        return _log(rec, log_path)
    # --- promote. Archive the old champion (one generation) first.
    arch = C.MODELS_DIR / "archive" / f"launch_T{T}_live_grad_prev"
    if arch.exists():
        shutil.rmtree(arch)
    arch.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(mdir, arch)
    # Residual = earlier residual trees + new trees (text-merged), never just the new ones.
    old_res = mdir / champ.meta["residual_model"] if champ.meta.get("residual_model") else None
    res_text = new.model_to_string()
    if old_res is not None and old_res.exists():
        res_text = merge_boosters(old_res.read_text(), res_text)
    (mdir / "residual.txt").write_text(res_text)
    meta = json.loads((mdir / "bundle.json").read_text())
    # Keep the gate's selectivity: the threshold lives in calibrated-probability space, which just changed. Match the share
    # of FIT+CAL launches the champion-as-shipped passed with the old threshold.
    thr_old = meta.get("gate_threshold_p_grad")
    if thr_old is not None:
        fc = pd.concat([fit, cal])
        share = float((champ.predict(fc) >= thr_old).mean())
        p_new_fc = G.apply_calibrator(_sig(ch_raw(fc)), cal_ch)
        thr_new = float(np.quantile(p_new_fc, 1 - share)) if 0 < share < 1 else thr_old
        meta["gate_threshold_p_grad"] = thr_new
        meta["gate_threshold_p_grad_prev"] = thr_old
        rec.update(gate_threshold_before=thr_old, gate_threshold_after=thr_new, gate_share=share)
    n_prom = int(meta.get("n_promotions", 0)) + 1  # also keeps versions unique if two promotions share a timestamp
    meta.update({"calibrator": cal_ch, "version": f"live-{now}-p{n_prom}", "residual_model": "residual.txt",
                 "promoted_at": now, "promoted_on_n": int(len(ex)), "n_promotions": n_prom})
    (mdir / "bundle.json").write_text(json.dumps(meta, indent=2))
    rec["action"] = "promoted_challenger"
    rec["new_version"] = meta["version"]
    rec["residual_trees"] = int(lgb.Booster(model_str=res_text).num_trees())
    return _log(rec, log_path)


def live_paper_report(T: int) -> dict:
    """Out-of-time live performance of the gate as it would have traded (uses the champion's own recorded predictions)."""
    p = C.LIVE_DIR / f"examples_T{T}.parquet"
    if not p.exists():
        return {"T": T, "n": 0}
    ex = pd.read_parquet(p)
    if "eligible" in ex:
        ex = ex[ex["eligible"].fillna(False).astype(bool)]
    ex = ex[ex["p_grad_champion"].notna() & ex["ret_net"].notna()] if "p_grad_champion" in ex else ex.iloc[0:0]
    if ex.empty:
        return {"T": T, "n": 0}
    out = {"T": T, "n": int(len(ex)), "auc_live": float(roc_auc_score(ex["grad"], ex["p_grad_champion"])) if 0 < ex["grad"].sum() < len(ex) else None}
    thr = G.Bundle(C.MODELS_DIR / f"launch_T{T}_live_grad").meta.get("gate_threshold_p_grad")
    if thr is not None:
        sel = ex[ex["p_grad_champion"] >= thr]
        m, lo, hi = bootstrap_mean(sel["ret_net"])
        out["gate"] = {"threshold": thr, "n_trades": int(len(sel)), "mean_net_ret": m, "ci95": [lo, hi],
                       "all_eligible_mean": float(ex["ret_net"].mean())}
    return out


def _log(rec: dict, log_path: Path) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
    return rec
