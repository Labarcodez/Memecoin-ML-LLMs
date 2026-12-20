"""Build launch-time (pre-graduation) datasets from the PumpFun corpus.

For each decision time T (seconds after launch) we build, for every token that is *knowably* tradable at T:
  * features computed only from 60-second bars that closed at or before T (no look-ahead),
  * label ``grad``: did the token eventually graduate,
  * label ``ret_net``: net return of a simulated bonding-curve trade (see ``mememl.sim``).

Two feature sets are produced:
  * ``lite``  - bar-level price/volume/trade-count features only. These can be rebuilt from live
                GeckoTerminal minute candles, so models on this set can be refreshed with live data.
  * ``full``  - lite + creator history, holder concentration, buy/sell split and wallet counts, which
                need trade-level / on-chain data that public candle APIs do not provide.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from mememl import config as C
from mememl.sim import simulate_trades

BAR_COLS = [
    "mint", "off", "trade_count", "buy_count", "sell_count", "buy_volume_sol", "sell_volume_sol",
    "largest_buy_sol", "largest_sell_sol", "unique_wallets", "price_open", "price_high", "price_low",
    "price_close", "curve", "mcap", "v_sol",
]

LITE_FEATURES = [
    "n_bars", "minutes_since_last_bar", "trades_total", "trades_last", "vol_total", "vol_last", "vol_prev",
    "vol_accel", "ret_total", "ret_last", "ret_max_up", "drawdown_from_high", "range_mean", "mcap_last",
    "mcap_growth", "curve_last", "curve_first", "curve_slope", "curve_over100",
]
FULL_EXTRA = [
    "buy_ratio_count", "buy_pressure_vol", "net_flow_sol", "largest_buy_sol", "largest_sell_sol",
    "wallets_max", "wallets_sum", "creator_past_tokens", "creator_past_rugs", "initial_buy_sol",
    "dev_buy_pct", "is_mayhem", "is_cashback", "launch_snipe_delta_sol",
]
# LEAK FOUND AND EXCLUDED: these corpus columns look like launch-time fields but behave like they were measured
# later in a token's life. Adding them lifts graduation AUC from ~0.91 to ~0.998, graduated tokens almost all sit
# at the 20-holder cap (median 20 vs 6 for non-graduates), and top-1 holder share is the single most important
# split. They are NOT available at decision time, so they are never used as model inputs.
LEAKY_EXCLUDED = ["initial_holder_count", "top1_pct", "top5_pct", "top10_pct", "initial_gini"]
FULL_FEATURES = LITE_FEATURES + FULL_EXTRA
# Features that can be rebuilt from public minute candles (price + USD volume only). Trade COUNTS are not in
# candle data, so the live feature set drops the two trade-count features of the lite set.
LIVE_FEATURES = [f for f in LITE_FEATURES if f not in ("trades_total", "trades_last")]


def connect() -> duckdb.DuckDBPyConnection:
    C.WORK_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(C.WORK_DIR / "work.duckdb"))
    con.execute("SET threads=2; SET memory_limit='5GB'")
    return con


def prepare_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Materialise the token table and phase-1 (60s) bars for tokens inside the valid window."""
    hf = C.HF_DIR
    end_ts = con.execute(f"SELECT max(detected_at) FROM '{hf}/tokens.parquet'").fetchone()[0]
    outage_clause = "".join(
        f"AND NOT (detected_at >= TIMESTAMPTZ '{o}' - INTERVAL {C.OUTAGE_BUFFER_H} HOUR AND detected_at < TIMESTAMPTZ '{o}')\n          "
        for o in C.OUTAGE_STARTS)
    con.execute("DROP TABLE IF EXISTS tok")
    con.execute(f"""
        CREATE TABLE tok AS
        SELECT mint, name, symbol, detected_at,
               graduated_at IS NOT NULL AS grad_ever,
               -- ~25% of graduates have a NULL seconds_to_graduation in the corpus; graduated_at - detected_at is identical
               -- wherever both exist, so derive it rather than silently turning those graduates into negatives.
               COALESCE(graduated_at IS NOT NULL AND COALESCE(seconds_to_graduation, epoch(graduated_at - detected_at)) <= {C.GRAD_WINDOW_S}, FALSE) AS grad,
               COALESCE(seconds_to_graduation, epoch(graduated_at - detected_at)) AS s2g, hash(creator) AS creator_id,
               creator_past_tokens, creator_past_rugs, initial_buy_sol,
               CASE WHEN top10_pct_suspect THEN NULL ELSE dev_buy_pct_corrected END AS dev_buy_pct,
               initial_holder_count,
               CASE WHEN top10_pct_suspect THEN NULL ELSE initial_top1_pct_corrected END AS top1_pct,
               CASE WHEN top10_pct_suspect THEN NULL ELSE initial_top5_pct_corrected END AS top5_pct,
               CASE WHEN top10_pct_suspect THEN NULL ELSE initial_top10_pct_corrected END AS top10_pct,
               initial_gini, is_mayhem_mode::INT AS is_mayhem, is_cashback_enabled::INT AS is_cashback,
               launch_snipe_delta_sol,
               CASE
                 WHEN detected_at < TIMESTAMPTZ '{C.TRAIN_END}' THEN 'train'
                 WHEN detected_at >= TIMESTAMPTZ '{C.VAL_START}' AND detected_at < TIMESTAMPTZ '{C.VAL_END}' THEN 'val'
                 WHEN detected_at >= TIMESTAMPTZ '{C.TEST_START}' THEN 'test'
                 ELSE 'embargo' END AS split
        FROM '{hf}/tokens.parquet'
        WHERE detected_at >= TIMESTAMPTZ '{C.DATA_START}'
          AND detected_at <= TIMESTAMPTZ '{end_ts.isoformat()}' - INTERVAL {C.CORPUS_END_BUFFER_H} HOUR
          {outage_clause}
    """)
    con.execute("DROP TABLE IF EXISTS bars")
    con.execute(f"""
        CREATE TABLE bars AS
        SELECT s.mint, CAST(epoch(s.bucket_start - t.detected_at) AS INTEGER) AS off,
               s.trade_count, s.buy_count, s.sell_count, s.buy_volume_sol, s.sell_volume_sol,
               s.largest_buy_sol, s.largest_sell_sol, s.unique_wallets,
               s.price_open, s.price_high, s.price_low, s.price_close,
               LEAST(GREATEST(s.curve_pct_depleted_eob, 0), 110) AS curve,
               s.market_cap_sol_eob AS mcap, s.v_sol_eob / 1e9 AS v_sol
        FROM '{hf}/snapshots.parquet' s JOIN tok t USING (mint)
        WHERE s.phase = 1 AND s.price_close > 0 AND s.price_open > 0
    """)


def _features_sql(T: int) -> str:
    vol = "(buy_volume_sol + sell_volume_sol)"
    return f"""
    WITH b AS (SELECT * FROM bars WHERE off + 60 <= {T}),
    agg AS (
      SELECT mint,
        count(*) AS n_bars,
        {T} - (max(off) + 60) AS gap_s,
        sum(trade_count) AS trades_total,
        sum(CASE WHEN off + 60 > {T} - 120 THEN trade_count ELSE 0 END) AS trades_last,
        sum({vol}) AS vol_total,
        sum(CASE WHEN off + 60 > {T} - 120 THEN {vol} ELSE 0 END) AS vol_last,
        sum(CASE WHEN off + 60 <= {T} - 120 AND off + 60 > {T} - 240 THEN {vol} ELSE 0 END) AS vol_prev,
        arg_min(price_open, off) AS p_first,
        arg_max(price_close, off) AS p_last,
        arg_max(price_close / price_open - 1, off) AS ret_last,
        max(price_high) AS p_high,
        avg((price_high - price_low) / price_open) AS range_mean,
        arg_max(mcap, off) AS mcap_last, arg_min(mcap, off) AS mcap_first,
        arg_max(curve, off) AS curve_last, arg_min(curve, off) AS curve_first,
        min(off) AS off_first, max(off) AS off_last,
        sum(buy_count) AS buys, sum(sell_count) AS sells,
        sum(buy_volume_sol) AS bvol, sum(sell_volume_sol) AS svol,
        max(largest_buy_sol) AS largest_buy_sol, max(largest_sell_sol) AS largest_sell_sol,
        max(unique_wallets) AS wallets_max, sum(unique_wallets) AS wallets_sum
      FROM b GROUP BY mint
    )
    SELECT mint, n_bars, gap_s / 60.0 AS minutes_since_last_bar, trades_total, trades_last, vol_total, vol_last, vol_prev,
           vol_last / (vol_prev + 0.01) AS vol_accel,
           p_last / p_first - 1 AS ret_total, ret_last, p_high / p_first - 1 AS ret_max_up,
           p_last / p_high - 1 AS drawdown_from_high, range_mean, mcap_last, mcap_last / mcap_first AS mcap_growth,
           LEAST(curve_last, 100) AS curve_last, LEAST(curve_first, 100) AS curve_first,
           (curve_last - curve_first) / greatest((off_last - off_first) / 60.0, 1) AS curve_slope,
           (curve_last > 100)::INT AS curve_over100,
           buys / greatest(buys + sells, 1.0) AS buy_ratio_count, bvol / (bvol + svol + 1e-9) AS buy_pressure_vol,
           bvol - svol AS net_flow_sol, largest_buy_sol, largest_sell_sol, wallets_max, wallets_sum
    FROM agg
    """


def post_paths(con, mints: list) -> dict:
    """Post-graduation DEX price paths (seconds_since_graduation, price_usd) used by the simulator when a position is still
    open at migration."""
    if not mints:
        return {}
    con.register("gm", pd.DataFrame({"mint": mints}))
    ps = con.execute(f"""SELECT p.mint, list(p.seconds_since_graduation ORDER BY p.seconds_since_graduation) AS sg,
                                list(p.price_usd ORDER BY p.seconds_since_graduation) AS px
                         FROM '{C.HF_DIR}/postgard_snapshots.parquet' p JOIN gm USING (mint)
                         WHERE p.seconds_since_graduation <= 2700 AND p.price_usd > 0 GROUP BY p.mint""").fetchall()
    return {m: (np.asarray(a, dtype=float), np.asarray(b, dtype=float)) for m, a, b in ps}


def build_launch_dataset(con: duckdb.DuckDBPyConnection, T: int, min_trades: int = 5) -> pd.DataFrame:
    """Return one row per eligible token for decision time ``T`` with features and labels."""
    feats = con.execute(_features_sql(T)).fetchdf()
    tok = con.execute("SELECT * FROM tok").fetchdf()
    df = tok.merge(feats, on="mint", how="inner")
    # Eligibility known at T: enough trades, and not yet graduated by T.
    df["grad"] = df["grad"].fillna(False).astype(bool)
    df["grad_ever"] = df["grad_ever"].fillna(False).astype(bool)
    df["s2g"] = pd.to_numeric(df["s2g"], errors="coerce").astype(float)
    df = df[(df["trades_total"] >= min_trades) & ~(df["grad"] & (df["s2g"] <= T))].copy()
    df["T"] = T
    # Path after the decision, for the trade simulation.
    paths = con.execute(f"""
        SELECT mint, list(off ORDER BY off) AS off, list(price_close ORDER BY off) AS close,
               list(curve ORDER BY off) AS curve, list(v_sol ORDER BY off) AS vsol
        FROM bars WHERE off <= {T + 60 * (C.EXIT.max_hold_min + 2)}
        GROUP BY mint
    """).fetchall()
    path_map = {m: (o, c, cu, v) for m, o, c, cu, v in paths}
    post_map = post_paths(con, df.loc[df["grad"], "mint"].tolist())
    sim = simulate_trades(df["mint"].to_numpy(), df["s2g"].to_numpy(), df["grad"].to_numpy(), T, path_map, post_map)
    # Mayhem-mode tokens have bar prices / reserves that are inconsistent with a standard bonding curve (63-72% of them have
    # bars below half the launch market cap, ~80% have virtual reserves < 30 SOL), so simulated trades on them are not
    # trustworthy. Trade returns are evaluated on standard-curve (non-Mayhem) launches only; this flag is known at launch.
    df["std_curve"] = df["is_mayhem"].fillna(0).astype(int) == 0
    df = df.merge(sim, on="mint", how="left")
    df["detected_at"] = pd.to_datetime(df["detected_at"], utc=True)
    return df


def feature_columns(feature_set: str) -> list[str]:
    return {"live": LIVE_FEATURES, "lite": LITE_FEATURES, "full": FULL_FEATURES}[feature_set]


def fit_curve_map(con, n_bins: int = 80) -> dict:
    """Monotone map market-cap (SOL) -> curve progress (%), so live candles (which have no curve field) can
    reproduce the corpus' curve features. Median curve per log-mcap bin over the FULL observed range (standard-curve
    launches only), forced monotone."""
    d = con.execute("""SELECT b.mcap, b.curve FROM bars b JOIN tok t USING (mint)
                       WHERE t.is_mayhem = 0 AND b.mcap > 5 AND b.mcap < 3000 AND b.curve IS NOT NULL
                       USING SAMPLE 1500000 ROWS""").fetchdf()
    d["lm"] = np.log(d["mcap"])
    edges = np.quantile(d["lm"], np.linspace(0, 1, n_bins + 1))
    d["bin"] = np.clip(np.searchsorted(edges, d["lm"], side="right") - 1, 0, n_bins - 1)
    g = d.groupby("bin").agg(lm=("lm", "median"), curve=("curve", "median")).reset_index(drop=True)
    g["curve"] = np.maximum.accumulate(g["curve"].clip(upper=100))
    return {"log_mcap_sol": g["lm"].round(5).tolist(), "curve_pct": g["curve"].round(3).tolist()}
