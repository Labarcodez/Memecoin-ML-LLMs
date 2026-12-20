"""Champion/challenger adaptation: fair comparison, no promotion without a real gain, residual trees accumulate."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.live import adapt as A  # noqa: E402
from mememl.models import gbdt as G  # noqa: E402

F = ["f0", "f1", "f2", "f3"]
T = 120


def _ref_bins(x, n=10):
    edges = np.unique(np.nanquantile(x, np.linspace(0, 1, n + 1)[1:-1]))
    props = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x)
    return {"edges": [float(e) for e in edges], "props": [float(p) for p in props]}


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _frame(rng, n, label_fn, t_start=1.8e9, eligible=True):
    X = pd.DataFrame(rng.normal(size=(n, len(F))), columns=F)
    p = label_fn(X)
    X["grad"] = (rng.random(n) < p).astype(int)
    X["created_ts"] = t_start + 120.0 * np.arange(n)  # time order == row order
    X["eligible"] = eligible
    return X


def corpus_rule(X):  # what the champion was trained on: f0 drives graduation
    return _sig(2.5 * X["f0"] - 1.8)


def shift_f1(X):  # regime change 1: now f1 drives graduation
    return _sig(2.5 * X["f1"] - 1.8)


def shift_f2(X):  # regime change 2: now f2 drives graduation
    return _sig(2.5 * X["f2"] - 1.8)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(C, "LIVE_DIR", tmp_path / "live")
    (tmp_path / "live").mkdir()
    rng = np.random.default_rng(0)
    tr, va = _frame(rng, 8000, corpus_rule), _frame(rng, 3000, corpus_rule)
    m = G.fit("binary", F, tr, va, "grad", params=dict(n_estimators=80, learning_rate=0.1, num_leaves=7, min_child_samples=50))
    pv = m.predict_proba(va[F])[:, 1]
    cal = G.fit_calibrator(pv, va["grad"])
    thr = float(np.quantile(G.apply_calibrator(pv, cal), 0.9))
    meta = {"version": "corpus", "gate_threshold_p_grad": thr, "ref_base_rate": float(tr["grad"].mean()),
            "ref_bins": {f: _ref_bins(tr[f].to_numpy()) for f in F}}
    mdir = C.MODELS_DIR / f"launch_T{T}_live_grad"
    G.save_bundle(mdir, m, "binary", F, meta, cal)
    return SimpleNamespace(mdir=mdir, log=tmp_path / "live" / "adapt_log.jsonl", rng=rng,
                           write=lambda df: df.to_parquet(C.LIVE_DIR / f"examples_T{T}.parquet"))


# ------------------------------------------------------------------ promotion rule
def test_should_promote_needs_a_real_logloss_gain_and_no_auc_collapse():
    assert not A.should_promote(0.50, 0.50, 0.80, 0.80)  # challenger identical to champion
    assert not A.should_promote(0.50, 0.499, 0.80, 0.80)  # gain below the 0.002 bar
    assert A.should_promote(0.50, 0.40, 0.80, 0.80)
    assert not A.should_promote(0.50, 0.40, 0.80, 0.70)  # better log-loss but ranking collapsed
    assert A.should_promote(0.50, 0.40, 0.80, 0.797)  # within the allowed 0.005 AUC drop


# ------------------------------------------------------------------ booster merge
def test_merge_boosters_scores_add_and_reload_cleanly():
    import lightgbm as lgb
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1500, 4))
    y = (X[:, 0] + X[:, 1] + 0.5 * rng.normal(size=1500) > 0).astype(int)
    p = dict(objective="binary", verbose=-1, num_threads=1)
    a = lgb.train(p, lgb.Dataset(X, y), 25)
    b = lgb.train(p, lgb.Dataset(X, y, init_score=a.predict(X, raw_score=True)), 17)
    c = lgb.train(p, lgb.Dataset(X, y, init_score=a.predict(X, raw_score=True) + b.predict(X, raw_score=True)), 9)
    ab = A.merge_boosters(a.model_to_string(), b.model_to_string())
    abc = A.merge_boosters(ab, c.model_to_string())  # chaining a merged model again
    m = lgb.Booster(model_str=abc)
    assert m.num_trees() == 25 + 17 + 9
    want = sum(x.predict(X, raw_score=True) for x in (a, b, c))
    assert np.abs(m.predict(X, raw_score=True) - want).max() < 1e-10
    assert np.abs(lgb.Booster(model_str=ab).predict(X, raw_score=True) - (a.predict(X, raw_score=True) + b.predict(X, raw_score=True))).max() < 1e-10


# ------------------------------------------------------------------ end to end
def test_waits_for_data_and_filters_ineligible_examples(env):
    ex = _frame(env.rng, 3000, corpus_rule)
    ex["eligible"] = np.arange(3000) < 1300  # only 1300 eligible examples < MIN_EXAMPLES
    env.write(ex)
    rec = A.adapt_one(T, env.log)
    assert rec["n_examples_raw"] == 3000 and rec["n_examples"] == 1300
    assert rec["action"] == "none" and "waiting for data" in rec["reason"]


def test_no_promotion_when_live_data_holds_nothing_new(env):
    # champion rule still holds in live data: recalibrated champion is already about as good as it gets
    ex = _frame(env.rng, 4000, corpus_rule)
    env.write(ex)
    before = (env.mdir / "bundle.json").read_text()
    rec = A.adapt_one(T, env.log)
    assert rec["action"] == "kept_champion", rec
    assert not (env.mdir / "residual.txt").exists()
    assert (env.mdir / "bundle.json").read_text() == before  # nothing was written to the champion
    assert rec["slices"] == {"fit": 2000, "cal": 800, "holdout": 1200}
    # fair comparison is logged next to the as-shipped reference
    assert {"champion_logloss", "champion_logloss_as_shipped", "challenger_logloss"} <= set(rec)


def test_no_promotion_on_pure_noise_labels(env):
    ex = _frame(env.rng, 4000, lambda X: pd.Series(0.2, index=X.index))
    env.write(ex)
    assert A.adapt_one(T, env.log)["action"] == "kept_champion"


def test_two_promotions_keep_both_sets_of_residual_trees(env):
    import lightgbm as lgb
    # --- regime 1: f1 drives graduation
    ex1 = _frame(env.rng, 4000, shift_f1)
    env.write(ex1)
    r1 = A.adapt_one(T, env.log)
    assert r1["action"] == "promoted_challenger", r1
    assert r1["challenger_logloss"] < r1["champion_logloss"] - A.MIN_LOGLOSS_GAIN
    assert r1["residual_trees"] == A.NEW_TREES
    b1 = G.Bundle(env.mdir)
    assert b1.residual is not None and b1.residual.num_trees() == A.NEW_TREES
    assert b1.meta["gate_threshold_p_grad_prev"] != b1.meta["gate_threshold_p_grad"] or r1["gate_share"] in (0, 1)
    X = ex1[F].iloc[:500]
    res1_raw = b1.residual.predict(X, raw_score=True)
    assert np.abs(res1_raw).max() > 0.1  # the first residual does something

    # --- regime 2: f2 drives graduation (the champion is now base + residual 1)
    ex2 = _frame(env.rng, 4000, shift_f2, t_start=1.9e9)
    env.write(ex2)
    r2 = A.adapt_one(T, env.log)
    assert r2["action"] == "promoted_challenger", r2
    assert r2["residual_trees"] == 2 * A.NEW_TREES  # 60 + 60, the first 60 were NOT dropped
    b2 = G.Bundle(env.mdir)
    assert b2.residual.num_trees() == 2 * A.NEW_TREES
    # the first 60 trees of the merged residual are exactly residual 1
    first = b2.residual.predict(X, num_iteration=A.NEW_TREES, raw_score=True)
    assert np.abs(first - res1_raw).max() < 1e-10
    # base trees untouched; the archived generation is the state after promotion 1
    prev = G.Bundle(C.MODELS_DIR / "archive" / f"launch_T{T}_live_grad_prev")
    assert prev.residual.num_trees() == A.NEW_TREES
    assert np.abs(prev.raw_score(X) - (b1.booster.predict(X, raw_score=True) + res1_raw)).max() < 1e-10
    assert b2.meta["version"] != b1.meta["version"]
    # the promoted champion reproduces the regime-2 labels clearly better than the one it replaced
    y = ex2["grad"].to_numpy()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, b2.predict(ex2)) > roc_auc_score(y, prev.predict(ex2)) + 0.1
    # both promotions are in the decision log
    lines = [json.loads(l) for l in env.log.read_text().splitlines()]
    assert [r["action"] for r in lines] == ["promoted_challenger", "promoted_challenger"]


def test_gate_threshold_keeps_its_selectivity_after_recalibration(env):
    ex = _frame(env.rng, 4000, shift_f1)
    env.write(ex)
    rec = A.adapt_one(T, env.log)
    assert rec["action"] == "promoted_challenger"
    b = G.Bundle(env.mdir)
    fc = ex.iloc[: int(len(ex) * (A.FIT_FRAC + A.CAL_FRAC))]
    passed_now = float((b.predict(fc) >= b.meta["gate_threshold_p_grad"]).mean())
    assert passed_now == pytest.approx(rec["gate_share"], abs=0.02)


# ------------------------------------------------------------------ drift report
def test_drift_report_handles_legacy_reference_and_new_bins(env):
    champ = G.Bundle(env.mdir)
    live = _frame(env.rng, 2000, corpus_rule)
    d = A.drift_report(champ, live)
    assert d["legacy_reference"] is False and d["max_psi"] < 0.05 and d["n"] == 2000
    legacy = SimpleNamespace(meta={"ref_quantiles": {"f0": [0.0, 1.0]}}, features=F)
    d = A.drift_report(legacy, live)
    assert d["legacy_reference"] is True and np.isnan(d["max_psi"]) and d["psi"] == {}
