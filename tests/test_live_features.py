"""Live feature path: dense bars, curve extrapolation, offsets, eligibility proxy, PSI under ties."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl.data import launch as L  # noqa: E402
from mememl.live import adapt as A  # noqa: E402
from mememl.live import features as LF  # noqa: E402

SOL_USD = 100.0
# Synthetic curve map so the tests do not depend on whatever models/curve_map.json currently holds.
CMAP = {"log_mcap_sol": list(np.log([28.0, 100.0, 400.0])), "curve_pct": [0.0, 40.0, 99.0]}
CMAP_FLAT_TAIL = {"log_mcap_sol": list(np.log([28.0, 100.0, 300.0, 400.0])), "curve_pct": [0.0, 40.0, 99.0, 99.0]}
CREATED = 1_800_000_000.0 + 37.0  # 37 s into a minute
T0 = int(CREATED // 60 * 60)


def candle(minute: int, price_usd: float, vol_usd: float = 500.0):
    """[ts, o, h, l, c, volume_usd] on wall-clock minute ``minute`` after the creation minute."""
    return [T0 + 60 * minute, price_usd, price_usd * 1.1, price_usd * 0.9, price_usd, vol_usd]


def test_dense_bars_forward_fill_missing_minutes():
    # sparse candles on minutes 0, 3 and 5; the pool was observed for 600 s
    cs = [candle(0, 2.8e-8), candle(3, 4.0e-8), candle(5, 5.0e-8)]
    b = LF.candles_to_bars("pool", cs, CREATED, SOL_USD, CMAP, horizon_s=600)
    assert b["off"].tolist() == list(range(0, 600, 60))
    assert b["active"].tolist() == [True, False, False, True, False, True, False, False, False, False]
    # idle minutes: price carried from the previous close, zero volume, O=H=L=C
    for k in (1, 2):
        assert b.loc[k, "price_close"] == pytest.approx(2.8e-8)
        assert b.loc[k, "buy_volume_sol"] == 0.0
        assert b.loc[k, ["price_open", "price_high", "price_low"]].tolist() == pytest.approx([2.8e-8] * 3)
    assert b.loc[4, "price_close"] == pytest.approx(4.0e-8)
    assert b.loc[9, "price_close"] == pytest.approx(5.0e-8)  # extended to the horizon with the last price


def test_leading_minutes_before_first_trade_carry_the_first_open():
    b = LF.candles_to_bars("pool", [candle(2, 3.0e-8)], CREATED, SOL_USD, CMAP)
    assert b["off"].tolist() == [0, 60, 120]
    assert b["price_close"].iloc[:2].tolist() == pytest.approx([3.0e-8, 3.0e-8])
    assert b["active"].tolist() == [False, False, True]


def test_offsets_are_relative_to_the_floored_creation_minute_and_pre_creation_candles_are_dropped():
    cs = [[T0 - 60, 1e-8, 1e-8, 1e-8, 1e-8, 10.0], candle(0, 2.8e-8), candle(2, 3.0e-8)]
    b = LF.candles_to_bars("pool", cs, CREATED, SOL_USD, CMAP)
    assert b["off"].tolist() == [0, 60, 120]
    assert b["price_close"].iloc[0] == pytest.approx(2.8e-8)
    assert (b["off"] % 60 == 0).all()
    # volume: USD -> SOL
    assert b["buy_volume_sol"].iloc[0] == pytest.approx(500.0 / SOL_USD)


def test_empty_or_unpriceable_input_gives_empty_frame():
    assert LF.candles_to_bars("p", [], CREATED, SOL_USD, CMAP).empty
    assert LF.candles_to_bars("p", [candle(0, 2.8e-8)], CREATED, 0.0, CMAP).empty
    assert LF.candles_to_bars("p", [candle(0, 0.0)], CREATED, SOL_USD, CMAP).empty


@pytest.mark.parametrize("cmap", [CMAP, CMAP_FLAT_TAIL])
def test_curve_from_mcap_is_monotone_bounded_and_keeps_rising_past_the_last_knot(cmap):
    grid = np.geomspace(1.0, 20000.0, 400)
    c = LF.curve_from_mcap(grid, cmap)
    assert (np.diff(c) >= -1e-9).all()
    assert c.min() >= 0.0 and c.max() <= LF.CURVE_MAX
    # knots reproduced
    assert LF.curve_from_mcap([28.0, 100.0], cmap) == pytest.approx([0.0, 40.0], abs=1e-6)
    # beyond the last knot the curve is NOT clamped there: it crosses 100 (curve_over100 can fire) and saturates at 110
    assert LF.curve_from_mcap([2000.0], cmap)[0] > 100.0
    assert LF.curve_from_mcap([1e6], cmap)[0] == LF.CURVE_MAX
    # below the first knot it extrapolates down to 0, never negative
    assert LF.curve_from_mcap([2.0], cmap)[0] == 0.0


def test_v_sol_estimate_follows_the_curve_and_is_clipped():
    assert LF.v_sol_from_mcap([27.96])[0] == pytest.approx(30.0, abs=0.05)  # launch mcap -> 30 SOL virtual reserve
    assert LF.v_sol_from_mcap([411.0])[0] == pytest.approx(115.0, abs=1.0)  # graduation -> ~115 SOL
    assert LF.v_sol_from_mcap([1.0])[0] == 30.0 and LF.v_sol_from_mcap([1e6])[0] == 120.0


def test_eligibility_proxy_counts_only_bars_closed_by_T_and_requires_volume():
    quiet = LF.candles_to_bars("p", [candle(0, 2.8e-8, vol_usd=10.0)], CREATED, SOL_USD, CMAP, horizon_s=300)
    e = LF.eligibility(quiet, 120)  # 0.1 SOL
    assert e["active_min_by_T"] == 1 and e["vol_total_sol_by_T"] == pytest.approx(0.1) and e["eligible"] is False
    busy = LF.candles_to_bars("p", [candle(0, 2.8e-8, vol_usd=200.0)], CREATED, SOL_USD, CMAP, horizon_s=300)
    assert LF.eligibility(busy, 120)["eligible"] is True  # 2 SOL
    # all volume after T does not count
    late = LF.candles_to_bars("p", [candle(0, 2.8e-8, vol_usd=0.0001), candle(3, 3e-8, vol_usd=5000.0)], CREATED, SOL_USD,
                              CMAP, horizon_s=600)
    assert LF.eligibility(late, 120)["eligible"] is False
    assert LF.eligibility(late, 300)["eligible"] is True


def test_live_features_run_on_dense_bars_with_the_training_sql():
    cs = [candle(0, 2.8e-8), candle(1, 3.2e-8), candle(3, 4.0e-8)]
    b = LF.candles_to_bars("pool", cs, CREATED, SOL_USD, CMAP, horizon_s=300)
    f = LF.live_features(b, 300)
    assert len(f) == 1 and f["mint"].iloc[0] == "pool"
    assert set(L.LIVE_FEATURES) <= set(f.columns)
    # the pool is still on the curve: it must not read as graduated or beyond 100%
    assert f["curve_over100"].iloc[0] == 0


# ---------------------------------------------------------------- PSI under ties
def _ref_bins(x, n=10):
    """Same construction as scripts/train_gbdt_suite.ref_bins (unique decile edges + the mass actually in each bin)."""
    x = x[np.isfinite(x)]
    edges = np.unique(np.nanquantile(x, np.linspace(0, 1, n + 1)[1:-1]))
    props = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x)
    return {"edges": [float(e) for e in edges], "props": [float(p) for p in props]}


def test_psi_is_near_zero_in_distribution_even_with_heavy_ties_and_large_when_shifted():
    rng = np.random.default_rng(0)
    # 60% exact zeros (like zero-volume bars) plus a skewed positive tail: deciles collapse onto 0
    mk = lambda n: np.where(rng.random(n) < 0.6, 0.0, rng.lognormal(0.0, 1.0, n))
    ref = _ref_bins(mk(50_000))
    assert len(ref["edges"]) < 9  # ties merged the decile edges, which is exactly where "uniform 10%" breaks
    assert abs(sum(ref["props"]) - 1.0) < 1e-9
    assert A.psi(ref, mk(5_000)) < 0.02
    shifted = np.where(rng.random(5_000) < 0.2, 0.0, rng.lognormal(1.0, 1.0, 5_000))
    assert A.psi(ref, shifted) > 0.25


def test_psi_degenerate_inputs_are_nan_not_errors():
    ref = _ref_bins(np.random.default_rng(1).normal(size=1000))
    assert np.isnan(A.psi(ref, np.arange(10.0)))  # too few rows
    assert np.isnan(A.psi({}, np.arange(100.0)))  # no reference (legacy bundles)
    assert np.isnan(A.psi(ref, np.full(100, np.nan)))
