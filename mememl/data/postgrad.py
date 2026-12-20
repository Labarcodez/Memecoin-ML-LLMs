"""Post-graduation datasets (graduated pump.fun tokens trading on a DEX pool).

Two tasks, both built from the DexScreener-style snapshots in the corpus (60s cadence for the first 2h):
  * rug / failure risk      (F.R.I.D.A.Y gate, V.E.R.O.N.I.C.A):  forward labels ``fail`` / ``rug`` measured only AFTER the
        checkpoint (the corpus' own token-level outcome labels span the observation window too, which leaks; they are kept as
        ``fail_outcome`` / ``rug_outcome`` for reference but never used as targets)
  * dump-ahead / exit timing (M.E.R.C.U.R.Y):  will the price fall >=20% from *now* within the next 60 minutes?

Every row is a (token, checkpoint) pair; features only use snapshots at or before the checkpoint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mememl import config as C

CHECKPOINTS_S = list(range(300, 3301, 300))  # every 5 minutes after graduation, up to 55 minutes
HORIZON_S = 3600
DUMP_FRAC = 0.20

SNAP_FEATURES = [
    "age_min", "ret_since_grad", "price_change_5m", "price_change_1h", "liquidity_usd", "liq_ratio_first",
    "volume_5m", "volume_1h", "vol5_over_liq", "buys_5m", "sells_5m", "buy_ratio_5m", "buys_1h", "sells_1h",
    "buy_pressure_1h", "market_cap_usd", "liq_over_mcap", "max_dd_so_far", "price_vs_peak",
]
TOKEN_FEATURES = ["s2g", "dev_buy_pct", "creator_past_tokens", "creator_past_rugs", "initial_buy_sol", "is_mayhem",
                  "is_cashback"]
POSTGRAD_FEATURES = SNAP_FEATURES + TOKEN_FEATURES


def load_snapshots(con) -> pd.DataFrame:
    hf = C.HF_DIR
    return con.execute(f"""
        SELECT p.mint, p.seconds_since_graduation AS sg, p.price_usd, p.price_change_5m, p.price_change_1h,
               p.liquidity_usd, p.volume_5m, p.volume_1h, p.buys_5m, p.sells_5m, p.buys_1h, p.sells_1h,
               p.buy_pressure_1h, p.market_cap_usd
        FROM '{hf}/postgard_snapshots.parquet' p
        JOIN tok t USING (mint)
        WHERE p.seconds_since_graduation <= {max(CHECKPOINTS_S) + HORIZON_S + 600} AND p.price_usd > 0
        ORDER BY p.mint, p.seconds_since_graduation
    """).fetchdf()


def build_postgrad_dataset(con) -> pd.DataFrame:
    snaps = load_snapshots(con)
    tok = con.execute("""SELECT mint, detected_at, split, s2g, dev_buy_pct, creator_past_tokens, creator_past_rugs,
                                initial_buy_sol, is_mayhem, is_cashback FROM tok WHERE grad_ever""").fetchdf()
    outc = con.execute(f"""SELECT mint, outcome_label, rug_detected::INT AS rug FROM '{C.HF_DIR}/postgard_outcomes.parquet'""").fetchdf()
    outc["fail_outcome"] = outc.outcome_label.isin(["dead", "pump_dump", "slow_bleed"]).astype(int)
    outc = outc.rename(columns={"rug": "rug_outcome"})
    rows = []
    for mint, g in snaps.groupby("mint", sort=False):
        sg = g["sg"].to_numpy()
        price = g["price_usd"].to_numpy()
        liq = g["liquidity_usd"].to_numpy()
        first_p = price[0]
        first_l = liq[np.isfinite(liq)][0] if np.isfinite(liq).any() else np.nan
        for c in CHECKPOINTS_S:
            i = np.searchsorted(sg, c, side="right") - 1
            if i < 0 or c - sg[i] > 180:  # need a fresh snapshot
                continue
            end = c + HORIZON_S
            if sg[-1] < end - 180:  # not enough forward coverage to label
                continue
            fwd = (sg > sg[i]) & (sg <= end)
            if not fwd.any():
                continue
            p_now = price[i]
            peak = price[: i + 1].max()
            dd = (price[: i + 1] / np.maximum.accumulate(price[: i + 1]) - 1).min()
            r = g.iloc[i]
            j_end = np.searchsorted(sg, end, side="right") - 1
            liq_now = liq[i]
            liq_fwd = liq[fwd]
            liq_fwd = liq_fwd[np.isfinite(liq_fwd)]
            liq_min_ret = (liq_fwd.min() / liq_now - 1) if (np.isfinite(liq_now) and liq_now > 0 and len(liq_fwd)) else np.nan
            rows.append({
                "mint": mint, "checkpoint_s": c, "age_min": sg[i] / 60,
                "ret_since_grad": p_now / first_p - 1, "price_change_5m": r.price_change_5m,
                "price_change_1h": r.price_change_1h, "liquidity_usd": r.liquidity_usd,
                "liq_ratio_first": r.liquidity_usd / first_l if first_l and first_l > 0 else np.nan,
                "volume_5m": r.volume_5m, "volume_1h": r.volume_1h,
                "vol5_over_liq": r.volume_5m / r.liquidity_usd if r.liquidity_usd and r.liquidity_usd > 0 else np.nan,
                "buys_5m": r.buys_5m, "sells_5m": r.sells_5m,
                "buy_ratio_5m": r.buys_5m / max(r.buys_5m + r.sells_5m, 1), "buys_1h": r.buys_1h, "sells_1h": r.sells_1h,
                "buy_pressure_1h": r.buy_pressure_1h, "market_cap_usd": r.market_cap_usd,
                "liq_over_mcap": r.liquidity_usd / r.market_cap_usd if r.market_cap_usd and r.market_cap_usd > 0 else np.nan,
                "max_dd_so_far": dd, "price_vs_peak": p_now / peak - 1,
                "price_now": p_now, "price_end": price[j_end],
                "dump60": int(price[fwd].min() <= p_now * (1 - DUMP_FRAC)),
                "ret60": price[j_end] / p_now - 1,
                "min_ret60": price[fwd].min() / p_now - 1, "liq_min_ret60": liq_min_ret,
            })
    df = pd.DataFrame(rows)
    df = df.merge(tok, on="mint", how="inner").merge(outc[["mint", "outcome_label", "fail_outcome", "rug_outcome"]], on="mint", how="left")
    # forward-only targets: severe loss of value in the 60 minutes AFTER the checkpoint
    df["fail"] = (df["ret60"] <= -0.5).astype(int)
    df["rug"] = ((df["min_ret60"] <= -0.8) | (df["liq_min_ret60"] <= -0.8)).astype(int)
    df["detected_at"] = pd.to_datetime(df["detected_at"], utc=True)
    return df
