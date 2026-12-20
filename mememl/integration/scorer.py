"""Advisory scoring API over the saved model bundles (graduation, post-graduation rug/fail/dump, name text).

ADVISORY ONLY. The outputs are model probabilities and flags for F.R.I.D.A.Y / A.P.O.L.L.O / M.E.R.C.U.R.Y /
V.E.R.O.N.I.C.A to weigh. Nothing here places an order, calls the network, or reads a key, and V.E.R.O.N.I.C.A's
veto is never overridden. See docs/INTEGRATION.md for scope, inputs and the honest performance caveats.

Heavy imports (lightgbm, pandas, torch, transformers) happen lazily inside methods, so importing this module
(e.g. for ``ml_score_from_p``) is cheap.

    python -m mememl.integration.scorer --demo
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path

from mememl import config as C

# --------------------------------------------------------------------------------------------------------------
# ml_score: a fixed, monotone, piecewise-linear readability map from calibrated P(graduate) to 0-100.
# The knots are chosen for readability, NOT fitted, and this score is NOT the Grok scanner's own 0-100 score:
# do not compare it with the bots' "score >= 75" gate. ``passes_gate`` is only set when a score threshold had a positive
# mean net return on the validation block; the shipped launch bundles have none (``None``), so use the raw probability
# as a ranking signal and read reports/EVALUATION.md before using it to trade.
ML_SCORE_KNOTS: list[tuple[float, float]] = [
    (0.00, 0.0), (0.005, 10.0), (0.02, 25.0), (0.05, 40.0), (0.10, 55.0),
    (0.20, 70.0), (0.35, 80.0), (0.60, 92.0), (1.00, 100.0),
]
_KX = [k[0] for k in ML_SCORE_KNOTS]


def ml_score_from_p(p: float) -> float:
    """Monotone non-decreasing map [0, 1] -> [0, 100] by linear interpolation between ML_SCORE_KNOTS."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        raise ValueError("p is NaN")
    p = min(max(float(p), 0.0), 1.0)
    i = min(max(bisect.bisect_right(_KX, p) - 1, 0), len(ML_SCORE_KNOTS) - 2)
    (x0, y0), (x1, y1) = ML_SCORE_KNOTS[i], ML_SCORE_KNOTS[i + 1]
    return y0 + (y1 - y0) * (p - x0) / (x1 - x0)


# Heuristic flag cut-offs for rug_veto_advice. They are NOT tuned or backtested; they only decide which advisory
# label is attached. The probabilities themselves are Platt-calibrated on a validation block.
RUG_ELEVATED_P = 0.20
RUG_HIGH_P = 0.50
DUMP_WARN_P = 0.70   # the exit threshold chosen on validation and stored in the postgrad_dump60 bundle
LAUNCH_AGE_TOLERANCE_S = 90


class ModelNotFound(FileNotFoundError):
    """A required model bundle is missing from models/."""


class Scorer:
    def __init__(self, models_dir: Path | str | None = None):
        self.models_dir = Path(models_dir) if models_dir else C.MODELS_DIR
        self._cache: dict = {}
        self._name = None

    # ---- loading ------------------------------------------------------------------------------------------
    def available(self) -> list[str]:
        """Names of bundles present on disk."""
        if not self.models_dir.exists():
            return []
        return sorted(p.name for p in self.models_dir.iterdir() if (p / "bundle.json").exists())

    def _bundle(self, name: str):
        if name not in self._cache:
            d = self.models_dir / name
            if not (d / "bundle.json").exists() or not (d / "model.txt").exists():
                raise ModelNotFound(
                    f"model bundle '{name}' not found in {self.models_dir}. Available: {self.available() or 'none'}. "
                    "Train it with scripts/train_gbdt_suite.py or point Scorer(models_dir=...) at a models/ folder.")
            from mememl.models.gbdt import Bundle  # lazy: pulls in lightgbm + sklearn

            self._cache[name] = Bundle(d)
        return self._cache[name]

    @staticmethod
    def _frame(features, bundle, strict: bool):
        import pandas as pd

        df = pd.DataFrame([features]) if isinstance(features, dict) else features.copy()
        missing = [f for f in bundle.features if f not in df.columns]
        if missing and strict:
            raise ValueError(f"missing required features: {missing}")
        for f in missing:  # LightGBM treats NaN as missing; reported back so callers can see it
            df[f] = float("nan")
        return df, missing

    # ---- A.P.O.L.L.O / F.R.I.D.A.Y: fresh pump.fun launch ------------------------------------------------
    def score_launch(self, features, T_seconds: int = 300, feature_set: str = "live", *, age_seconds: float | None = None,
                     strict: bool = False) -> dict:
        """P(the token graduates the bonding curve) from its first T_seconds of minute bars.

        features: dict (one token) or DataFrame (one row per token) holding the columns of
        ``mememl.data.launch.feature_columns(feature_set)``. ``age_seconds``: the token's age when the features were
        taken; if it is not within ~90s of T_seconds a warning is returned (the model was trained at exactly T).
        Single token (dict) -> a result dict; DataFrame -> a dict of lists with the same keys.
        """
        if T_seconds not in C.DECISION_SECONDS:
            raise ValueError(f"T_seconds must be one of {list(C.DECISION_SECONDS)}")
        if feature_set not in ("live", "lite", "full"):
            raise ValueError("feature_set must be 'live', 'lite' or 'full'")
        b = self._bundle(f"launch_T{T_seconds}_{feature_set}_grad")
        df, missing = self._frame(features, b, strict)
        p = [float(x) for x in b.predict(df)]
        thr = b.meta.get("gate_threshold_p_grad")
        warnings = []
        if age_seconds is not None and abs(age_seconds - T_seconds) > LAUNCH_AGE_TOLERANCE_S:
            warnings.append(f"token age {age_seconds:.0f}s is far from the model's decision time {T_seconds}s; "
                            "the score is not meaningful outside that window")
        if missing:
            warnings.append(f"{len(missing)} feature(s) missing (treated as NaN): {missing}")
        if thr is None:
            warnings.append("no gate threshold is recommended for this model (no threshold had a positive net return on validation); "
                            "p_grad is a ranking signal, not a buy signal")
        out = {"p_grad": p, "ml_score": [ml_score_from_p(x) for x in p],
               "passes_gate": [None if thr is None else x >= thr for x in p], "gate_threshold_p_grad": thr,
               "model": b.meta.get("name"), "model_version": b.meta.get("version"), "warnings": warnings,
               "missing_features": missing, "advisory_only": True}
        if isinstance(features, dict):
            for k in ("p_grad", "ml_score", "passes_gate"):
                out[k] = out[k][0]
        return out

    # ---- M.E.R.C.U.R.Y / F.R.I.D.A.Y: graduated token (DEX pool) -----------------------------------------
    def score_postgrad(self, features, *, strict: bool = False) -> dict:
        """P(fail), P(rug), P(>=20% dump within 60 min) for a token already trading on its DEX pool.

        features: ``mememl.data.postgrad.POSTGRAD_FEATURES`` (snapshot features at 5-55 minutes after graduation plus
        s2g, dev_buy_pct, creator_past_tokens, creator_past_rugs, initial_buy_sol, is_mayhem, is_cashback).
        Note the 'fail' label (dead / pump_dump / slow_bleed within 24-48h) is the common outcome in the corpus, so
        p_fail is informative only as a ranking, not as an absolute alarm.
        """
        res: dict = {"advisory_only": True, "warnings": [], "missing_features": []}
        for key, name in (("p_fail", "postgrad_fail"), ("p_rug", "postgrad_rug"), ("p_dump60", "postgrad_dump60")):
            b = self._bundle(name)
            df, missing = self._frame(features, b, strict)
            vals = [float(x) for x in b.predict(df)]
            res[key] = vals[0] if isinstance(features, dict) else vals
            for m in missing:
                if m not in res["missing_features"]:
                    res["missing_features"].append(m)
        if res["missing_features"]:
            res["warnings"].append(f"missing features treated as NaN: {res['missing_features']}")
        res["dump60_exit_threshold"] = self._bundle("postgrad_dump60").meta.get("dump_threshold", DUMP_WARN_P)
        return res

    def rug_veto_advice(self, features, *, strict: bool = False) -> dict:
        """Advisory flags for V.E.R.O.N.I.C.A. Never approves anything; ``recommend_veto`` is a recommendation only.

        Combines the post-graduation rug / dump probabilities with a few plain rule flags drawn from the same inputs.
        Cut-offs are heuristics (see RUG_ELEVATED_P, RUG_HIGH_P) and are not tuned or backtested.
        """
        if not isinstance(features, dict):
            raise TypeError("rug_veto_advice takes one token as a dict")
        s = self.score_postgrad(features, strict=strict)
        flags: list[str] = []
        if s["p_rug"] >= RUG_HIGH_P:
            flags.append(f"model: high rug probability ({s['p_rug']:.2f})")
        elif s["p_rug"] >= RUG_ELEVATED_P:
            flags.append(f"model: elevated rug probability ({s['p_rug']:.2f})")
        if s["p_dump60"] >= s["dump60_exit_threshold"]:
            flags.append(f"model: >=20% dump within 60 min likely (p={s['p_dump60']:.2f})")
        if (features.get("creator_past_rugs") or 0) >= 1:
            flags.append(f"rule: creator has {int(features['creator_past_rugs'])} past rug(s)")
        if (features.get("dev_buy_pct") or 0) >= 20:
            flags.append(f"rule: dev bought {features['dev_buy_pct']:.0f}% of supply at launch")
        return {"flags": flags, "recommend_veto": s["p_rug"] >= RUG_HIGH_P or (features.get("creator_past_rugs") or 0) >= 1,
                "p_rug": s["p_rug"], "p_fail": s["p_fail"], "p_dump60": s["p_dump60"], "warnings": s["warnings"],
                "advisory_only": True, "note": "flags only; V.E.R.O.N.I.C.A decides"}

    # ---- H.O.M.E.R: optional name / symbol text model -----------------------------------------------------
    def score_name(self, name: str, symbol: str) -> dict:
        """Logit from the fine-tuned MiniLM name model. A weak signal on its own (see reports/name_lm_metrics.json);
        the logit is for ranking / stacking only: the training set was subsampled, so sigmoid(logit) is NOT a
        probability of graduating."""
        d = self.models_dir / "name_lm"
        if not (d / "meta.json").exists():
            raise ModelNotFound(f"name model not found in {d}; train it with scripts/train_name_lm.py")
        if self._name is None:
            from mememl.models.name_lm import load_name_model  # lazy: pulls in torch + transformers

            self._name = load_name_model(d)
        from mememl.models.name_lm import make_text, predict_logits

        model, tok = self._name
        return {"name_logit": float(predict_logits(model, tok, [make_text(name, symbol)])[0]), "advisory_only": True}


def _demo(models_dir: str | None) -> int:
    sc = Scorer(models_dir)
    have = sc.available()
    if not have:
        print(f"no model bundles in {sc.models_dir}; nothing to demo")
        return 1
    from mememl.data.launch import LIVE_FEATURES

    row = {"n_bars": 4, "minutes_since_last_bar": 0, "vol_total": 12.0, "vol_last": 4.0, "vol_prev": 3.0, "vol_accel": 1.3,
           "ret_total": 0.8, "ret_last": 0.1, "ret_max_up": 0.9, "drawdown_from_high": 0.05, "range_mean": 0.12,
           "mcap_last": 55.0, "mcap_growth": 0.8, "curve_last": 20.0, "curve_first": 8.0, "curve_slope": 4.0,
           "curve_over100": 0}
    print("SYNTHETIC row (not a real token), live features:", [f for f in LIVE_FEATURES if f not in row] or "all present")
    try:
        r = sc.score_launch(row, 120, "live", age_seconds=120)
    except ModelNotFound as e:
        print(e)
        return 1
    print(json.dumps({k: r[k] for k in ("p_grad", "ml_score", "passes_gate", "gate_threshold_p_grad", "model", "warnings")}, indent=2))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true", help="score one synthetic row with the T=120 live model")
    ap.add_argument("--models-dir", default=None)
    a = ap.parse_args()
    raise SystemExit(_demo(a.models_dir) if a.demo else ap.print_help())
