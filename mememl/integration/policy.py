"""SOL_MEME_PAPER risk policy v0.4.5 as pure, dependency-free helpers (stdlib only).

Source of the numbers: the Grok-Memecoin-Trader README (policy v0.4.5, "last updated 20 December 2026").

ADVISORY AND PAPER-ONLY
    * V.E.R.O.N.I.C.A owns the policy and keeps veto power. Everything here is a calculator the bots MAY consult;
      a result of ``allowed=True`` or ``action="hold"`` never overrides a veto, a hard rug flag, or the bots' own rules.
    * No orders, no network calls, no keys, no files. Pure functions of their arguments.

Where the README is ambiguous this module picks a documented interpretation (see the constants below). If the
live policy differs, change the constants, not the call sites.

Units: money in USD, ``stop_distance_pct`` and ``pullback`` as fractions (0.25 = 25%), curve progress in percent
(0-100), times in seconds (epoch seconds, or ``datetime`` objects).
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterable, Mapping

POLICY_VERSION = "v0.4.5"

# ---- numbers stated in the README --------------------------------------------------------------------------
SLEEVE_START_USD = 200.0
ENTRY_SCORE_MIN = 75.0              # scanner score >= 75 and no hard rug flags
MAX_POSITIONS = 8
PER_TRADE_RISK_FRAC = 0.02          # <= 2% of sleeve (~$4 on $200)
PER_TRADE_NOTIONAL_FRAC = 0.08      # <= 8% of sleeve (~$16 on $200)
OPEN_RISK_FRAC = 0.12               # combined open risk ~12% (~$24)
OPEN_NOTIONAL_FRAC = 0.50           # combined open notional ~50% (~$100)
TIME_STOP_S = 4 * 3600              # exit after 4h if below +0.5R
TIME_STOP_MIN_R = 0.5
DEAD_TAPE_S = 45 * 60               # 45 minutes without live tape
CURVE_EXIT_LOW_PCT = 90.0           # prefer exits near 90-95% pump.fun curve progress
CURVE_EXIT_HIGH_PCT = 95.0
PULLBACK_EXIT = 0.15                # ... or on ~15% pullbacks

# ---- interpretations (the README does not give exact formulas) -------------------------------------------
# "Per-trade size scales down proportionally when holding 7-8 positions." Modelled as a linear ramp that is 1.0 up
# to SCALE_FULL_UNTIL open positions and reaches 0 at MAX_POSITIONS: 6 open -> 100%, 7 open -> 50%, 8 open -> blocked.
SCALE_FULL_UNTIL = 6
# Dust floor so a nearly exhausted budget does not produce a meaningless order. NOT in the README.
MIN_NOTIONAL_USD = 1.0


class PolicyInputError(ValueError):
    """Raised for malformed inputs (so a bug never silently turns into a permissive size)."""


def position_scale(n_open: int) -> float:
    """Proportional size factor for a new entry given the number of currently open positions."""
    if n_open >= MAX_POSITIONS:
        return 0.0
    if n_open <= SCALE_FULL_UNTIL:
        return 1.0
    return (MAX_POSITIONS - n_open) / float(MAX_POSITIONS - SCALE_FULL_UNTIL)


def size_new_position(
    sleeve_equity: float,
    open_positions: Iterable[Mapping[str, float]],
    stop_distance_pct: float,
    *,
    score: float | None = None,
    hard_rug_flag: bool = False,
    min_notional: float = MIN_NOTIONAL_USD,
) -> dict:
    """Largest paper position the v0.4.5 caps allow for one new entry.

    open_positions: dicts with ``notional`` and ``risk`` (USD at risk to the stop) for every open position.
    stop_distance_pct: distance from entry to the stop as a fraction (0.25 = a 25% stop). Risk = notional * stop.
    score: optional scanner score; below ENTRY_SCORE_MIN the entry is not allowed.
    hard_rug_flag: pass True if any hard veto condition is present; the entry is then not allowed.

    Returns {allowed, notional, risk, reason, scale, binding}. ``binding`` names the cap that set the size.
    """
    if not (sleeve_equity > 0):
        raise PolicyInputError("sleeve_equity must be > 0")
    if not (0 < stop_distance_pct <= 1):
        raise PolicyInputError("stop_distance_pct must be a fraction in (0, 1]")
    positions = list(open_positions)
    open_notional = open_risk = 0.0
    for p in positions:
        if "notional" not in p or "risk" not in p:
            raise PolicyInputError("every open position needs 'notional' and 'risk' (USD)")
        open_notional += float(p["notional"])
        open_risk += float(p["risk"])
    n_open = len(positions)

    def refuse(reason: str, binding: str) -> dict:
        return {"allowed": False, "notional": 0.0, "risk": 0.0, "reason": reason, "scale": position_scale(n_open),
                "binding": binding}

    if hard_rug_flag:
        return refuse("hard rug flag present (absolute veto)", "hard_veto")
    if score is not None and score < ENTRY_SCORE_MIN:
        return refuse(f"score {score:.1f} < {ENTRY_SCORE_MIN:.0f}", "score_gate")
    scale = position_scale(n_open)
    if scale <= 0:
        return refuse(f"{n_open} open positions (max {MAX_POSITIONS})", "max_positions")

    caps = {
        "per_trade_notional": PER_TRADE_NOTIONAL_FRAC * sleeve_equity,
        "per_trade_risk": PER_TRADE_RISK_FRAC * sleeve_equity / stop_distance_pct,
        "open_notional": OPEN_NOTIONAL_FRAC * sleeve_equity - open_notional,
        "open_risk": (OPEN_RISK_FRAC * sleeve_equity - open_risk) / stop_distance_pct,
    }
    binding = min(caps, key=caps.get)
    notional = min(caps.values())
    if scale < 1.0:  # proportional scale-down at 7-8 open positions
        notional *= scale
        binding = f"{binding}+position_scale"
    if notional < min_notional:
        return refuse(f"remaining budget ${max(notional, 0.0):.2f} below the ${min_notional:.2f} floor ({binding})",
                      binding)
    return {"allowed": True, "notional": round(notional, 4), "risk": round(notional * stop_distance_pct, 4),
            "reason": f"sized by {binding}", "scale": scale, "binding": binding}


def _seconds(t) -> float:
    if isinstance(t, datetime):
        return t.timestamp()
    return float(t)


def exit_advice(position: Mapping, now) -> dict:
    """Which v0.4.5 exit rules are firing for one open position. Advisory: M.E.R.C.U.R.Y / A.P.O.L.L.O decide.

    position keys (times in epoch seconds or datetime):
      entry_price, current_price, opened_at                              required
      stop_price        the stop (defines 1R = entry - stop; without it R-based rules cannot fire)
      peak_price        highest price since entry (default: max(entry, current))
      last_activity_at  last time the tape was live, e.g. last trade (default: opened_at)
      curve_pct         pump.fun bonding-curve progress, 0-100 (optional)

    Triggers: stop_hit and time_stop and dead_tape are HARD (the policy requires the exit);
    curve_exit and pullback are PREFERRED (the README says "prefer" these exits).
    Returns {action: "exit"|"hold", hard: bool, reasons: [..], triggers: {..}, r_multiple, age_s, idle_s}.
    """
    for k in ("entry_price", "current_price", "opened_at"):
        if k not in position:
            raise PolicyInputError(f"position is missing '{k}'")
    entry, cur = float(position["entry_price"]), float(position["current_price"])
    if entry <= 0 or cur <= 0:
        raise PolicyInputError("prices must be > 0")
    now_s = _seconds(now)
    age = now_s - _seconds(position["opened_at"])
    idle = now_s - _seconds(position.get("last_activity_at", position["opened_at"]))
    peak = max(float(position.get("peak_price", cur)), entry, cur)
    stop = position.get("stop_price")
    r_mult = None
    stop_hit = False
    if stop is not None and float(stop) < entry:
        r_mult = (cur - entry) / (entry - float(stop))
        stop_hit = cur <= float(stop)
    pullback = (peak - cur) / peak
    curve = position.get("curve_pct")
    triggers = {
        "stop_hit": stop_hit,
        "time_stop": age >= TIME_STOP_S and r_mult is not None and r_mult < TIME_STOP_MIN_R,
        "dead_tape": idle >= DEAD_TAPE_S,
        "curve_exit": curve is not None and float(curve) >= CURVE_EXIT_LOW_PCT,
        # a pullback only makes sense as a profit-protecting exit once the position has been above entry
        "pullback": peak > entry and pullback >= PULLBACK_EXIT,
    }
    text = {
        "stop_hit": "price at or below the stop",
        "time_stop": f"4h time-stop with R={r_mult if r_mult is None else round(r_mult, 2)} < +{TIME_STOP_MIN_R}R",
        "dead_tape": f"no tape activity for {idle / 60:.0f} min (>= 45 min)",
        "curve_exit": f"curve progress {curve}% is in the 90-95% exit zone",
        "pullback": f"{pullback:.0%} pullback from the peak (>= 15%)",
    }
    reasons = [text[k] for k, v in triggers.items() if v]
    hard = triggers["stop_hit"] or triggers["time_stop"] or triggers["dead_tape"]
    return {"action": "exit" if reasons else "hold", "hard": bool(hard), "reasons": reasons, "triggers": triggers,
            "r_multiple": r_mult, "age_s": age, "idle_s": idle, "advisory_only": True}
