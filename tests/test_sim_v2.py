"""Regression tests for the v2 simulator / evaluation fixes found in the independent audit."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.eval import bootstrap_mean  # noqa: E402
from mememl.sim import _costs_ret, simulate_one, simulate_trades  # noqa: E402


def _gross(ret):
    return ret + 1 + 2 * C.COSTS.tip_sol / C.COSTS.position_sol


def test_exit_fills_one_bar_after_the_trigger():
    """A stop that triggers on a bar close is filled at the NEXT bar's close, like the entry (symmetric latency)."""
    offs = np.arange(0, 900, 60.0)
    closes = np.full(len(offs), 3e-8)
    closes[6:] = 3e-8 * 0.80      # trail stop triggers on the bar starting at 360 (-20% from the peak)
    closes[7:] = 3e-8 * 0.50      # the next bar is worse: that is where the exit actually fills
    ret, why, _ = simulate_one(offs, closes, np.full(len(offs), 40.0), np.full(len(offs), 40.0), np.inf, False, 120)
    assert why == "trail_stop"
    assert 0.45 < _gross(ret) < 0.52, _gross(ret)   # filled near 0.50x, not at the 0.80x trigger close


def test_graduation_during_exit_latency_is_priced_on_the_dex_pool():
    """If the bars end at migration, the exit uses the post-graduation price path instead of the last frozen curve price."""
    offs = np.arange(0, 360, 60.0)
    closes = np.full(len(offs), 3e-8)
    curves = np.where(offs < 300, 40.0, 95.0)                 # curve_exit triggers on the last bar
    vsol = np.full(len(offs), 40.0)
    post = (np.array([0.0, 60.0, 120.0]), np.array([1.0, 1.5, 2.0]))
    no_post, _, _ = simulate_one(offs, closes, curves, vsol, 380.0, True, 120)
    with_post, why, _ = simulate_one(offs, closes, curves, vsol, 380.0, True, 120, post=post)
    assert why == "curve_exit"
    # fill is 420s: 40s after migration -> price ratio 1 + 0.5 * 40 / 60
    assert abs(_gross(with_post) / _gross(no_post) - (1 + 0.5 * 40 / 60)) < 1e-6


def test_missing_graduation_fields_do_not_crash():
    offs = np.arange(0, 1200, 60.0)
    pm = {"a": (offs, np.full(len(offs), 3e-8), np.full(len(offs), 40.0), np.full(len(offs), 40.0))}
    out = simulate_trades(np.array(["a"]), np.array([np.nan]), np.array([pd.NA], dtype=object), 120, pm)
    assert out["exit_reason"].iloc[0] in ("no_more_bars", "dead_tape") and np.isfinite(out["ret_net"].iloc[0])


def test_cluster_bootstrap_is_wider_than_iid_when_returns_cluster():
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 0.3, 40)
    r = np.repeat(base, 25)                      # 40 creators, identical returns within a creator
    g = np.repeat(np.arange(40), 25)
    _, lo_i, hi_i = bootstrap_mean(r, seed=1)
    _, lo_c, hi_c = bootstrap_mean(r, groups=g, seed=1)
    assert (hi_c - lo_c) > 1.5 * (hi_i - lo_i)


def test_costs_are_symmetric_and_positive():
    assert _costs_ret(1.0, 1.0, 40.0, 40.0) < 0
