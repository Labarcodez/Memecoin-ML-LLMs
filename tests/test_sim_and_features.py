import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.data import launch as L  # noqa: E402
from mememl.models import tape_gpt as TG  # noqa: E402
from mememl.sim import simulate_one  # noqa: E402


def _bars(n=12, seed=0):
    rng = np.random.default_rng(seed)
    px = 3e-8 * np.exp(np.cumsum(rng.normal(0.02, 0.05, n)))
    return pd.DataFrame({
        "mint": "m1", "off": np.arange(n) * 60, "trade_count": rng.integers(3, 30, n), "buy_count": 5, "sell_count": 3,
        "buy_volume_sol": rng.uniform(0.5, 5, n), "sell_volume_sol": rng.uniform(0.2, 3, n), "largest_buy_sol": 1.0,
        "largest_sell_sol": 1.0, "unique_wallets": 5, "price_open": px * 0.99, "price_high": px * 1.03,
        "price_low": px * 0.97, "price_close": px, "curve": np.linspace(30, 70, n), "mcap": px * 1e9, "v_sol": 40.0,
    })


def test_flat_trade_loses_costs_only():
    offs = np.arange(0, 3000, 60.0)
    closes = np.full(len(offs), 3e-8)
    curves = np.full(len(offs), 40.0)
    vsol = np.full(len(offs), 40.0)
    ret, why, _ = simulate_one(offs, closes, curves, vsol, np.inf, False, 120)
    assert -0.12 < ret < -0.03, ret  # fees + tips + impact, nothing else


def test_curve_exit_wins_on_a_pump():
    offs = np.arange(0, 1200, 60.0)
    closes = 3e-8 * np.where(offs < 200, 1.0, 2.5)
    curves = np.where(offs < 200, 40.0, 95.0)
    ret, why, _ = simulate_one(offs, closes, curves, np.full(len(offs), 40.0), np.inf, False, 120)
    assert why == "curve_exit" and ret > 1.0


def test_features_are_causal():
    """Appending bars from the future must not change the features computed at decision time T."""
    full = _bars()
    T = 300
    con = duckdb.connect()
    con.register("bars", full)
    a = con.execute(L._features_sql(T)).fetchdf()
    con.register("bars", full[full["off"] + 60 <= T])
    b = con.execute(L._features_sql(T)).fetchdf()
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_leaky_columns_never_used_as_features():
    assert not set(L.LEAKY_EXCLUDED) & set(L.FULL_FEATURES + L.LITE_FEATURES + L.LIVE_FEATURES)


def test_tokenizer_range():
    t = TG.tokenize_minute(np.array([-0.5, 0.0, 0.5, np.nan]), np.array([1.0, 3.0, 20.0, 5.0]), np.array([10.0, 50.0, 95.0, 50.0]))
    assert t.min() >= TG.SILENT and t.max() < TG.VOCAB and t[3] == TG.SILENT
