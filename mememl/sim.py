"""Bonding-curve trade simulator with an explicit, conservative cost model.

Decision at T seconds after launch -> fill at the close of the first full 60s bar after T (60s latency).
The position is managed with the README's risk policy (see ``config.ExitRule``). Returns are NET of
protocol fees, tips and a constant-product price-impact approximation (position / virtual SOL reserves).

Which rules actually fire on this corpus: 60 s bars cover only a token's first 30 minutes and are contiguous, so the time stop and
dead-tape rule never trigger, and the hard stop is shadowed by the trailing stop. Exits are the curve rule, the trailing pullback, or
the end of the token's bars. See reports/EVALUATION.md.

Known simplifications (all of them make real fills *harder* or *different* than simulated, so treat results
as an optimistic upper bound on bar-level execution rather than a promise):
  * bar closes are used as fill prices, there is no intra-bar adverse selection and no failed transactions;
  * no MEV / sniper competition, no sandwiching;
  * a token that graduates inside the latency window is booked as flat price minus costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mememl import config as C


def _costs_ret(p_in: float, p_out: float, vsol_in: float, vsol_out: float) -> float:
    pos = C.COSTS.position_sol
    fee = C.COSTS.fee_bps / 1e4
    vsol_in = vsol_in if np.isfinite(vsol_in) and vsol_in > 1.0 else 30.0  # fall back to the launch reserve
    vsol_out = vsol_out if np.isfinite(vsol_out) and vsol_out > 1.0 else 30.0
    imp_in = pos / vsol_in
    imp_out = pos / vsol_out
    gross = (p_out / p_in) * (1 - imp_out - fee) / (1 + imp_in + fee)
    return gross - 1 - 2 * C.COSTS.tip_sol / pos


def _post_ratio(post, dt: float) -> float:
    """Price on the DEX pool ``dt`` seconds after graduation relative to the first post-graduation snapshot."""
    sg, px = post
    return float(np.interp(dt, sg, px) / px[0])


def simulate_one(offs, closes, curves, vsols, s2g, grad, T: int, post=None) -> tuple[float, str, float]:
    """Return (net_return, exit_reason, hold_minutes). ``offs`` are bar start offsets in seconds.

    Latency is symmetric: the entry fills at the close of the bar ``LATENCY_BARS`` after the decision, and an exit that is
    triggered by the bar ending at time t fills at the close of the bar ending at t + 60 * LATENCY_BARS (a stop that
    triggers on a bar close cannot be filled at that same close). If the bars stop at graduation, the fill continues on the
    DEX pool: the last curve price is scaled by the post-graduation price path (``post`` = (seconds_since_graduation,
    price) arrays), so a pump that migrates inside a bar is booked at the first realistic post-migration price, not at the
    last frozen curve price."""
    rule = C.EXIT
    lat = 60 * C.LATENCY_BARS
    entry_t = T + lat
    offs = np.asarray(offs)
    closes = np.asarray(closes, dtype=float)
    vsols = np.asarray(vsols, dtype=float)
    ends = offs + 60
    # reference (last bar that ended at or before the fill time)
    ref = np.where(ends <= entry_t)[0]
    if len(ref) == 0:
        return np.nan, "no_ref", 0.0
    r = ref[-1]
    p_in, v_in = closes[r], vsols[r]
    if grad and s2g <= entry_t:
        # graduated inside the latency window: flat price, pay costs
        return _costs_ret(p_in, p_in, v_in, v_in), "grad_in_latency", 0.0

    def fill(t_end: float):
        """(price, v_sol) obtainable when filling at the close of the bar ending at ``t_end``."""
        k = max(int(np.searchsorted(ends, t_end, side="right")) - 1, 0)
        p, v = closes[k], vsols[k]
        if grad and post is not None and t_end > max(ends[k], s2g):
            p = p * _post_ratio(post, t_end - s2g)
        return p, v

    peak = p_in
    last_end = max(ends[r], entry_t)
    after = np.where(ends > entry_t)[0]
    for i in after:
        end = ends[i]
        if offs[i] - last_end >= rule.dead_tape_min * 60:  # dead tape: exit at the last known price
            return _costs_ret(p_in, closes[i - 1], v_in, vsols[i - 1]), "dead_tape", (last_end - entry_t) / 60
        p = closes[i]
        peak = max(peak, p)
        reason = None
        if curves[i] >= rule.curve_exit_pct:
            reason = "curve_exit"
        elif p <= peak * (1 - rule.trail_pullback):
            reason = "trail_stop"
        elif p <= p_in * (1 - rule.hard_stop):
            reason = "hard_stop"
        elif end - entry_t >= rule.max_hold_min * 60:
            reason = "time_stop"
        if reason:
            t_fill = end + lat
            p_out, v_out = fill(t_fill)
            return _costs_ret(p_in, p_out, v_in, v_out), reason, (t_fill - entry_t) / 60
        last_end = end
    t_fill = (ends[after[-1]] if len(after) else ends[r]) + lat
    p_out, v_out = fill(t_fill)
    return _costs_ret(p_in, p_out, v_in, v_out), "no_more_bars", (t_fill - entry_t) / 60


def simulate_trades(mints, s2g, grad, T: int, path_map: dict, post_map: dict | None = None) -> pd.DataFrame:
    out = []
    post_map = post_map or {}
    for m, g_s, g in zip(mints, s2g, grad):
        pm = path_map.get(m)
        if pm is None:
            out.append((m, np.nan, "no_path", np.nan))
            continue
        offs, closes, curves, vsols = (np.asarray(x, dtype=float) for x in pm)
        g_ok = (g is not None) and (g is not pd.NA) and bool(g == g) and bool(g)
        g_sec = np.inf if (g_s is None or g_s is pd.NA or pd.isna(g_s)) else float(g_s)
        ret, why, hold = simulate_one(offs, closes, curves, vsols, g_sec, g_ok, T, post=post_map.get(m))
        out.append((m, ret, why, hold))
    return pd.DataFrame(out, columns=["mint", "ret_net", "exit_reason", "hold_min"])
