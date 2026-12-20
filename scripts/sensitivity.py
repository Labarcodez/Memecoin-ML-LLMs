"""How fragile are the simulated gate returns to the assumptions that differ between this simulator and a real desk?

Re-simulates held-out TEST selections (top 1% / top 5% by score) (and all eligible standard-curve launches) under different entry latency, cost and
dead-tape settings. Latency matters most for a sniper: a Grok-Memecoin-Trader style 10-minute evaluation cadence means
many eventual graduates have already migrated by the time the bot can act; those are *removed* (they can no longer be
bought on the bonding curve) rather than booked flat, and the removed share is reported.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.data import launch as L  # noqa: E402
from mememl.eval import bootstrap_mean  # noqa: E402
from mememl.sim import simulate_trades  # noqa: E402

SCENARIOS = [
    # name, latency bars (minutes), fee_bps, tip_sol, dead_tape_min
    ("baseline (60s latency, fees+tip, 4m dead tape)", 1, None, None, 4),
    ("no fees / no tip (paper-style fills)", 1, 0, 0.0, 4),
    ("latency 3 min", 3, None, None, 4),
    ("latency 5 min (avg of a 10-min cadence)", 5, None, None, 4),
    ("latency 10 min (worst case of a 10-min cadence)", 10, None, None, 4),
    ("latency 5 min + no fees / no tip", 5, 0, 0.0, 4),
    ("45-min dead tape (policy v0.4.5) + 60s latency", 1, None, None, 45),
]


def main():
    con = L.connect()
    L.prepare_tables(con)
    out = {}
    base_costs, base_exit, base_lat = C.COSTS, C.EXIT, C.LATENCY_BARS
    for T in C.DECISION_SECONDS:
        pop = pd.read_parquet(C.WORK_DIR / f"launch_T{T}.parquet", columns=["mint", "split", "grad", "s2g", "std_curve", "creator_id"])
        pr = pd.read_parquet(C.WORK_DIR / f"preds_launch_T{T}_live_grad.parquet")
        te = pop[(pop.split == "test") & pop.std_curve].merge(pr[pr.split == "test"][["mint", "p_cal"]], on="mint")
        # selections are rank-based (no tuned threshold): the validation block never produced a gate with a positive mean return
        sets = {"all eligible": te, "top 5% by score": te[te.p_cal >= te.p_cal.quantile(0.95)],
                "top 1% by score": te[te.p_cal >= te.p_cal.quantile(0.99)]}
        paths = con.execute(f"""SELECT mint, list(off ORDER BY off) AS off, list(price_close ORDER BY off) AS close,
                  list(curve ORDER BY off) AS curve, list(v_sol ORDER BY off) AS vsol FROM bars
                  WHERE off <= {T + 60 * 12} + 60 * {base_exit.max_hold_min + 2} GROUP BY mint""").fetchall()
        path_map = {m: (o, c, cu, v) for m, o, c, cu, v in paths}
        post_map = L.post_paths(con, te.loc[te["grad"].astype(bool), "mint"].tolist())
        for name, lat, fee, tip, dead in SCENARIOS:
            C.LATENCY_BARS = lat
            C.COSTS = dataclasses.replace(base_costs, **({"fee_bps": fee} if fee is not None else {}), **({"tip_sol": tip} if tip is not None else {}))
            C.EXIT = dataclasses.replace(base_exit, dead_tape_min=dead)
            entry_t = T + 60 * lat
            for sel_name, d in sets.items():
                # tokens that already migrated before the entry can no longer be bought on the curve
                gone = d["grad"].astype(bool) & (d["s2g"] <= entry_t)
                dd = d[~gone]
                sim = simulate_trades(dd["mint"].to_numpy(), dd["s2g"].to_numpy(), dd["grad"].to_numpy(), T, path_map, post_map).merge(dd[["mint", "creator_id"]], on="mint")
                sim = sim.dropna(subset=["ret_net"])
                r = sim["ret_net"]
                m, lo, hi = bootstrap_mean(r, groups=sim["creator_id"].to_numpy())
                n_grad_total = int(d["grad"].sum())
                rec = {"T": T, "scenario": name, "selection": sel_name, "n_selected": int(len(d)), "n_tradable": int(len(r)),
                       "graduates_missed_share": float(gone.sum() / max(n_grad_total, 1)), "mean_net_ret": m, "ci95_lo": lo, "ci95_hi": hi,
                       "median_net_ret": float(r.median()), "win_rate": float((r > 0).mean())}
                out.setdefault(f"T{T}", []).append(rec)
                print(f"T={T} {name[:48]:48s} {sel_name[:22]:22s} n={len(r):6d} missed={rec['graduates_missed_share']:.0%} "
                      f"mean={m:+.3f} [{lo:+.3f},{hi:+.3f}]", flush=True)
    C.COSTS, C.EXIT, C.LATENCY_BARS = base_costs, base_exit, base_lat
    (C.REPORTS_DIR / "sensitivity.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
