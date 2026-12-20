"""Turn live GeckoTerminal minute candles into the same bar format / features the corpus models were trained on.

Train/serve skew is the classic way adaptive trading models quietly break, so live features are computed by
the SAME SQL (``mememl.data.launch._features_sql``) and the SAME simulator (``mememl.sim``) as training.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from mememl import config as C
from mememl.data import launch as L
from mememl.sim import simulate_one

SUPPLY = 1e9  # pump.fun tokens have 1B supply
# Standard pump.fun curve: virtual SOL reserve v starts at 30 and mcap_sol = v^2 / K with K = 30 * 1.073e9 / 1e9 = 32.19
# (launch mcap = 900 / 32.19 = 27.96 SOL, graduation at v = 115 SOL ~ 411 SOL). Used only to give the simulator a
# virtual-reserve estimate for price impact, because candles carry no reserves (training uses the recorded reserve).
CURVE_K = 32.19
V_SOL_MIN, V_SOL_MAX = 30.0, 120.0
CURVE_MAX = 110.0  # the corpus clips curve progress to [0, 110]
MIN_ACTIVE_MINUTES = 1  # eligibility proxy, see eligibility()
MIN_VOLUME_SOL = 0.5


def load_curve_map(path: Path | None = None) -> dict:
    return json.loads((path or C.MODELS_DIR / "curve_map.json").read_text())


def curve_from_mcap(mcap_sol, curve_map: dict) -> np.ndarray:
    """Monotone map market cap (SOL) -> curve progress (%), clipped to the corpus' [0, 110].

    Inside the fitted range: linear interpolation in log-mcap. Outside it: extrapolate along the slope of the nearest
    non-flat segment (never clamp at the end knot, which would mislabel a quarter of the rows), so the curve keeps
    rising with mcap and ``curve_over100`` can fire the way it does in training.
    """
    xs = np.asarray(curve_map["log_mcap_sol"], dtype=float)
    ys = np.maximum.accumulate(np.asarray(curve_map["curve_pct"], dtype=float))
    x = np.log(np.maximum(np.asarray(mcap_sol, dtype=float), 1e-9))
    out = np.interp(x, xs, ys)
    dx, dy = np.diff(xs), np.diff(ys)
    ok = (dx > 1e-9) & (dy > 1e-9)
    if ok.any():
        idx = np.flatnonzero(ok)
        lo_slope = dy[idx[0]] / dx[idx[0]]
        hi_slope = dy[idx[-1]] / dx[idx[-1]]
        out = np.where(x < xs[0], ys[0] + lo_slope * (x - xs[0]), out)
        out = np.where(x > xs[-1], ys[-1] + hi_slope * (x - xs[-1]), out)
    return np.clip(out, 0.0, CURVE_MAX)


def v_sol_from_mcap(mcap_sol) -> np.ndarray:
    return np.clip(np.sqrt(CURVE_K * np.maximum(np.asarray(mcap_sol, dtype=float), 0.0)), V_SOL_MIN, V_SOL_MAX)


def candles_to_bars(pool: str, candles: list[list[float]], created_ts: float, sol_usd: float, curve_map: dict,
                    horizon_s: float | None = None) -> pd.DataFrame:
    """Candles are [ts, o, h, l, c, volume_usd]; returns DENSE 60-second bars like the corpus' phase-1 bars.

    * Offsets are ``candle_ts - floor(created_ts to the minute)``. Training bars are anchored on the exact launch time
      (bar k = [detected_at + 60k, +60(k+1))), live candles sit on wall-clock minutes, so live bar 0 only covers the
      post-creation seconds of the creation minute: at decision time T the live window is T - f seconds, with
      f = created_ts - floor(created_ts) in [0, 60) (mean 30 s shorter than in training). This cannot be fixed at minute resolution.
    * Missing minutes (no trades) are filled like the corpus does: price carried forward from the previous close,
      zero volume. Leading minutes before the first trade carry the first candle's open back to offset 0. With
      ``horizon_s`` the series is extended to that offset (the pool is known to have been observed that long).
    * Curve progress comes from ``curve_from_mcap`` (monotone, extrapolating); ``v_sol`` is the analytic estimate.
    """
    if not candles or not sol_usd:
        return pd.DataFrame()
    c = np.asarray(candles, dtype=float)
    t0 = int(created_ts // 60 * 60)
    off = (c[:, 0] - t0).astype(int)
    keep = (off >= 0) & (c[:, 1] > 0) & (c[:, 4] > 0)
    c, off = c[keep], off[keep]
    if len(c) == 0:
        return pd.DataFrame()
    # de-duplicate minutes (keep the last) and densify
    first = pd.DataFrame({"off": off // 60 * 60, "o": c[:, 1], "h": c[:, 2], "l": c[:, 3], "c": c[:, 4], "v": c[:, 5]})
    first = first.drop_duplicates("off", keep="last").set_index("off").sort_index()
    last_off = int(first.index.max())
    if horizon_s is not None:
        last_off = max(last_off, int(horizon_s // 60 * 60) - 60)
    grid = np.arange(0, last_off + 1, 60)
    d = first.reindex(grid)
    active = d["c"].notna()
    d["c"] = d["c"].ffill()
    d["c"] = d["c"].fillna(first["o"].iloc[0])  # leading minutes: the price before the first trade
    for col in ("o", "h", "l"):
        d[col] = d[col].where(active, d["c"])
    d["v"] = d["v"].where(active, 0.0)
    mcap_sol = d["c"].to_numpy() / sol_usd * SUPPLY
    vol_sol = d["v"].to_numpy() / sol_usd
    return pd.DataFrame({
        "mint": pool, "off": grid.astype(int), "trade_count": np.nan, "buy_count": np.nan, "sell_count": np.nan,
        "buy_volume_sol": vol_sol, "sell_volume_sol": 0.0, "largest_buy_sol": np.nan, "largest_sell_sol": np.nan,
        "unique_wallets": np.nan, "price_open": d["o"].to_numpy(), "price_high": d["h"].to_numpy(),
        "price_low": d["l"].to_numpy(), "price_close": d["c"].to_numpy(), "curve": curve_from_mcap(mcap_sol, curve_map),
        "mcap": mcap_sol, "v_sol": v_sol_from_mcap(mcap_sol), "active": active.to_numpy(),
    })


def eligibility(bars: pd.DataFrame, T: int) -> dict:
    """Candle-based proxy for training's eligibility rule (trades_total >= 5 by T; trade counts do not exist in candles).

    Proxy: at least ``MIN_ACTIVE_MINUTES`` minute with volume and ``MIN_VOLUME_SOL`` of volume among the bars that closed by T.
    Calibrated on 15k sampled corpus tokens (phase-1 bars): of tokens with trades_total >= 5 at T, 100% have an active
    minute and ~87% have >= 0.5 SOL volume; ~16% of tokens below the rule pass the same volume test (T=120 and 300 alike).
    The raw statistics are stored with every example so the threshold can be revisited without recollecting data.
    """
    b = bars[bars["off"] + 60 <= T]
    vol = float((b["buy_volume_sol"] + b["sell_volume_sol"]).sum()) if len(b) else 0.0
    act = int(b["active"].sum()) if "active" in b else int(((b["buy_volume_sol"] + b["sell_volume_sol"]) > 0).sum())
    return {"active_min_by_T": act, "vol_total_sol_by_T": vol,
            "eligible": bool(act >= MIN_ACTIVE_MINUTES and vol >= MIN_VOLUME_SOL)}


def live_features(bars: pd.DataFrame, T: int) -> pd.DataFrame:
    """Compute LIVE_FEATURES at decision time T for every pool in ``bars`` (one row per pool with data)."""
    if bars.empty:
        return pd.DataFrame(columns=["mint"] + L.LIVE_FEATURES)
    con = duckdb.connect()
    con.register("bars", bars)
    df = con.execute(L._features_sql(T)).fetchdf()
    return df[["mint"] + L.LIVE_FEATURES]


def simulate_live(bars: pd.DataFrame, T: int, grad: bool, s2g: float) -> tuple[float, str, float]:
    """Net return of the standard simulated trade on one pool's bars (same rules as training)."""
    b = bars[bars["off"] <= T + 60 * (C.EXIT.max_hold_min + 2)].sort_values("off")
    if b.empty:
        return float("nan"), "no_path", 0.0
    return simulate_one(b["off"].to_numpy(float), b["price_close"].to_numpy(float), b["curve"].to_numpy(float),
                        b["v_sol"].to_numpy(float), s2g if grad else float("inf"), grad, T)
