import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl.integration import policy as P  # noqa: E402
from mememl.integration.scorer import ML_SCORE_KNOTS, ml_score_from_p  # noqa: E402


def pos(n, notional=10.0, risk=2.0):
    return [{"notional": notional, "risk": risk} for _ in range(n)]


def test_empty_sleeve_hits_the_per_trade_caps():
    r = P.size_new_position(200, [], 0.25)
    assert r["allowed"] and r["notional"] == pytest.approx(16.0) and r["risk"] == pytest.approx(4.0)


def test_tight_stop_is_capped_by_notional_wide_stop_by_risk():
    assert P.size_new_position(200, [], 0.05)["notional"] == pytest.approx(16.0)  # 8% notional cap binds
    r = P.size_new_position(200, [], 0.50)  # 2% risk -> $8 notional at a 50% stop
    assert r["notional"] == pytest.approx(8.0) and r["risk"] == pytest.approx(4.0) and r["binding"] == "per_trade_risk"


def test_size_scales_down_at_seven_and_blocks_at_eight():
    full = P.size_new_position(200, pos(6, 5, 1), 0.25)["notional"]
    seven = P.size_new_position(200, pos(7, 5, 1), 0.25)
    assert full == pytest.approx(16.0)
    assert seven["allowed"] and seven["notional"] == pytest.approx(8.0) and seven["scale"] == 0.5
    eight = P.size_new_position(200, pos(8, 5, 1), 0.25)
    assert not eight["allowed"] and eight["notional"] == 0 and eight["binding"] == "max_positions"


def test_combined_caps_bind():
    r = P.size_new_position(200, pos(4, 22.0, 1.0), 0.25)  # $88 open notional -> $12 left
    assert r["allowed"] and r["notional"] == pytest.approx(12.0) and r["binding"] == "open_notional"
    r = P.size_new_position(200, pos(3, 5.0, 7.0), 0.25)  # $21 open risk of $24 -> $3 risk left -> $12 notional
    assert r["notional"] == pytest.approx(12.0) and r["binding"] == "open_risk"
    assert not P.size_new_position(200, pos(4, 25.0, 1.0), 0.25)["allowed"]  # notional budget exhausted


def test_score_gate_and_hard_veto_and_bad_input():
    assert not P.size_new_position(200, [], 0.25, score=74.9)["allowed"]
    assert P.size_new_position(200, [], 0.25, score=75)["allowed"]
    assert not P.size_new_position(200, [], 0.25, score=99, hard_rug_flag=True)["allowed"]
    with pytest.raises(P.PolicyInputError):
        P.size_new_position(200, [{"notional": 5}], 0.25)
    with pytest.raises(P.PolicyInputError):
        P.size_new_position(200, [], 0)


BASE = {"entry_price": 1.0, "current_price": 1.1, "peak_price": 1.1, "stop_price": 0.8, "opened_at": 0.0}


def test_hold_when_nothing_fires():
    r = P.exit_advice(BASE, 600)
    assert r["action"] == "hold" and r["reasons"] == [] and r["r_multiple"] == pytest.approx(0.5)


def test_time_stop_fires_only_below_half_r():
    below = P.exit_advice({**BASE, "current_price": 1.05, "peak_price": 1.05, "last_activity_at": 4 * 3600 - 60}, 4 * 3600)
    assert below["triggers"]["time_stop"] and below["hard"] and below["action"] == "exit"
    above = P.exit_advice({**BASE, "current_price": 1.1, "last_activity_at": 4 * 3600 - 60}, 4 * 3600)  # +0.5R exactly
    assert not above["triggers"]["time_stop"]
    assert not P.exit_advice({**BASE, "current_price": 1.05, "peak_price": 1.05, "last_activity_at": 3 * 3600}, 4 * 3600 - 1)["triggers"]["time_stop"]


def test_dead_tape_at_45_minutes():
    assert not P.exit_advice({**BASE, "last_activity_at": 600}, 600 + 44 * 60)["triggers"]["dead_tape"]
    r = P.exit_advice({**BASE, "last_activity_at": 600}, 600 + 45 * 60)
    assert r["triggers"]["dead_tape"] and r["hard"] and r["action"] == "exit"


def test_curve_exit_zone_and_pullback_are_preferred_not_hard():
    c = P.exit_advice({**BASE, "curve_pct": 91}, 600)
    assert c["triggers"]["curve_exit"] and c["action"] == "exit" and not c["hard"]
    assert not P.exit_advice({**BASE, "curve_pct": 89.9}, 600)["triggers"]["curve_exit"]
    pb = P.exit_advice({**BASE, "peak_price": 1.5, "current_price": 1.27}, 600)  # 15.3% off the peak, still above entry
    assert pb["triggers"]["pullback"] and pb["action"] == "exit" and not pb["hard"]
    assert not P.exit_advice({**BASE, "peak_price": 1.5, "current_price": 1.30}, 600)["triggers"]["pullback"]


def test_stop_hit_and_datetime_inputs():
    from datetime import datetime, timedelta, timezone

    t0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    r = P.exit_advice({**BASE, "current_price": 0.79, "peak_price": 1.0, "opened_at": t0}, t0 + timedelta(minutes=5))
    assert r["triggers"]["stop_hit"] and r["hard"]
    with pytest.raises(P.PolicyInputError):
        P.exit_advice({"entry_price": 1.0}, 0)


def test_ml_score_map_is_monotone_bounded_and_hits_the_knots():
    xs = [i / 1000 for i in range(1001)]
    ys = [ml_score_from_p(x) for x in xs]
    assert all(b >= a for a, b in zip(ys, ys[1:]))
    assert ys[0] == 0.0 and ys[-1] == 100.0
    for p, s in ML_SCORE_KNOTS:
        assert ml_score_from_p(p) == pytest.approx(s)
    assert ml_score_from_p(-1) == 0.0 and ml_score_from_p(2) == 100.0
    with pytest.raises(ValueError):
        ml_score_from_p(float("nan"))
