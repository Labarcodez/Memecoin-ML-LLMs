"""Live data engine: discover -> screen -> label, producing forward-labelled training examples with no survivorship bias.

State machine per pump.fun pool (all timestamps are unix seconds):

  discovered --(age >= SCREEN_AGE)--> screened | skip      one batched call per 30 pools
  screened  --(age >= LABEL_AGE)---> labeled              one OHLCV call (+ one token call if no graduation was seen)

A token counts as *graduated* when a PumpSwap pool for the same base token appears. Because every new pool is
registered before anything is known about its outcome, the labelled set contains the dead and rugged launches
too (the thing a "top pools" scrape can never give you).

SELECTION BIAS (read before trusting live metrics): to save API calls the screen keeps only pools with at least
MIN_SCREEN_TX transactions in the first hour *as seen at ~SCREEN_AGE_S (6 min) of age*. The screen therefore conditions
on activity up to about 6 minutes after launch, which is later than the decision times T = 120 s / 300 s, so it can only
admit tokens that were still alive at 6 minutes. Every screening decision (pool, ages, transactions, volume, kept or
skipped) is appended to ``screen_log.parquet`` so the bias can be measured and re-weighted later.

ELIGIBILITY at label time mirrors training. Training keeps tokens with trades_total >= 5 by T that had not yet
graduated by T. Candles carry no trade counts, so the proxy ``features.eligibility`` (>= 1 active minute and >= 0.5 SOL of
volume among bars closed by T) is evaluated per decision time; the statistics and the flag are stored with every example
(``eligible``, ``active_min_by_T``, ``vol_total_sol_by_T``) and consumers filter on ``eligible``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mememl import config as C
from mememl.data import launch as L
from mememl.live import features as LF
from mememl.live.geckoterminal import GeckoTerminal, SOL_MINT

SCREEN_AGE_S = 6 * 60
LABEL_AGE_S = 75 * 60
MIN_SCREEN_TX = 5
REG_COLS = ["pool", "token", "name", "dex", "created_ts", "discovered_ts", "sol_usd", "status", "screen_tx",
            "reserve_usd", "grad_ts", "label_ts", "screen_ts", "screen_vol_usd"]
SCREEN_LOG_COLS = ["pool", "created_ts", "screen_ts", "screen_age_s", "screen_tx", "screen_vol_usd", "reserve_usd", "kept"]


def _ts(iso: str) -> float:
    return pd.Timestamp(iso).timestamp()


def reg_path():
    return C.LIVE_DIR / "registry.parquet"


def load_registry() -> pd.DataFrame:
    if reg_path().exists():
        reg = pd.read_parquet(reg_path())
        for c in REG_COLS:  # registries written by an older collector lack the newer columns (screen_ts, screen_vol_usd)
            if c not in reg:
                reg[c] = np.nan
        return reg
    return pd.DataFrame({c: pd.Series(dtype="float64" if c.endswith(("_ts", "_usd", "tx")) else "object") for c in REG_COLS})


def save_registry(reg: pd.DataFrame, keep_hours: float = 8.0) -> None:
    C.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    old = (now - reg["created_ts"]) > keep_hours * 3600
    reg = reg[~(old & reg["status"].isin(["skip", "labeled"]))]  # keep recent ones so they are not re-discovered
    reg = reg[~((now - reg["created_ts"] > 6 * 3600) & (reg["status"] == "gradpool"))]
    reg.reset_index(drop=True).to_parquet(reg_path(), index=False)


def discover(gt: GeckoTerminal, reg: pd.DataFrame, pages: int = 10) -> tuple[pd.DataFrame, int]:
    known = set(reg["pool"])
    rows, now = [], time.time()
    for page in range(1, pages + 1):
        pools = gt.new_pools(page)
        if not pools:
            break
        fresh = [p for p in pools if p["pool"] not in known]
        for p in fresh:
            if not p["created_at"]:
                continue
            if p["dex"] == "pump-fun" and p["quote"] == SOL_MINT:
                status = "discovered"
            elif p["dex"] == "pumpswap":
                status = "gradpool"
            else:
                continue
            rows.append({"pool": p["pool"], "token": p["token"], "name": p["name"], "dex": p["dex"],
                         "created_ts": _ts(p["created_at"]), "discovered_ts": now, "sol_usd": p["sol_usd"], "status": status,
                         "screen_tx": np.nan, "reserve_usd": p["reserve_usd"], "grad_ts": np.nan, "label_ts": np.nan})
            known.add(p["pool"])
        if not fresh and page > 2:  # reached already-known territory
            break
    if rows:
        reg = pd.concat([reg, pd.DataFrame(rows)], ignore_index=True)
    return reg, len(rows)


def screen(gt: GeckoTerminal, reg: pd.DataFrame, screen_age_s: float = SCREEN_AGE_S) -> tuple[pd.DataFrame, int]:
    now = time.time()
    due = reg[(reg["status"] == "discovered") & (now - reg["created_ts"] >= screen_age_s)]
    if due.empty:
        return reg, 0
    got = {p["pool"]: p for p in gt.pools_multi(due["pool"].tolist())}
    log_rows = []
    for i in due.index:
        p = got.get(reg.at[i, "pool"])
        if p is None:
            reg.at[i, "status"] = "skip"
            log_rows.append({"pool": reg.at[i, "pool"], "created_ts": reg.at[i, "created_ts"], "screen_ts": now,
                             "screen_age_s": now - reg.at[i, "created_ts"], "screen_tx": np.nan, "screen_vol_usd": np.nan,
                             "reserve_usd": np.nan, "kept": False})
            continue
        reg.at[i, "screen_tx"] = p["tx_h1"]
        reg.at[i, "screen_ts"] = now
        reg.at[i, "screen_vol_usd"] = p.get("vol_h1_usd")
        reg.at[i, "reserve_usd"] = p["reserve_usd"]
        reg.at[i, "sol_usd"] = p["sol_usd"] or reg.at[i, "sol_usd"]
        kept = p["tx_h1"] >= MIN_SCREEN_TX
        reg.at[i, "status"] = "screened" if kept else "skip"
        log_rows.append({"pool": reg.at[i, "pool"], "created_ts": reg.at[i, "created_ts"], "screen_ts": now,
                         "screen_age_s": now - reg.at[i, "created_ts"], "screen_tx": p["tx_h1"],
                         "screen_vol_usd": p.get("vol_h1_usd"), "reserve_usd": p["reserve_usd"], "kept": bool(kept)})
    _append_screen_log(log_rows)
    return reg, len(due)


def _append_screen_log(rows: list[dict]) -> None:
    """Append-only record of every screening decision (the registry forgets skipped pools after 8 h)."""
    if not rows:
        return
    C.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    p = C.LIVE_DIR / "screen_log.parquet"
    df = pd.DataFrame(rows, columns=SCREEN_LOG_COLS)
    if p.exists():
        df = pd.concat([pd.read_parquet(p), df], ignore_index=True).drop_duplicates("pool", keep="last")
    df.to_parquet(p, index=False)


def _grad_lookup(reg: pd.DataFrame) -> dict[str, float]:
    gp = reg[reg["status"] == "gradpool"]
    return dict(zip(gp["token"], gp["created_ts"]))


@dataclass
class LabelResult:
    n_labeled: int = 0
    n_examples: int = 0


def _champion(T: int):
    from mememl.models.gbdt import Bundle

    d = C.MODELS_DIR / f"launch_T{T}_live_grad"
    return Bundle(d) if (d / "bundle.json").exists() else None


def label(gt: GeckoTerminal, reg: pd.DataFrame, label_age_s: float = LABEL_AGE_S, max_pools: int = 15,
          seed: int = 0) -> tuple[pd.DataFrame, LabelResult]:
    now = time.time()
    due = reg[(reg["status"] == "screened") & (now - reg["created_ts"] >= label_age_s)]
    res = LabelResult()
    if due.empty:
        return reg, res
    due = due.sample(n=min(max_pools, len(due)), random_state=seed)  # random subsample => unbiased
    curve_map = LF.load_curve_map()
    grads = _grad_lookup(reg)
    champs = {T: _champion(T) for T in C.DECISION_SECONDS}
    new_rows = {T: [] for T in C.DECISION_SECONDS}
    for i in due.index:
        r = reg.loc[i]
        candles = gt.ohlcv_minute(r["pool"], before=int(r["created_ts"] + label_age_s + 600))
        bars = LF.candles_to_bars(r["pool"], candles, r["created_ts"], r["sol_usd"], curve_map, horizon_s=label_age_s)
        grad_ts = grads.get(r["token"])
        if grad_ts is None:  # fall back to asking for the token's pools
            ps = [p for p in gt.token_pools(r["token"]) if p["dex"] == "pumpswap" and p["created_at"]]
            grad_ts = min((_ts(p["created_at"]) for p in ps), default=None)
        grad = grad_ts is not None
        s2g = (grad_ts - r["created_ts"]) if grad else np.nan
        reg.at[i, "status"] = "labeled"
        reg.at[i, "label_ts"] = now
        reg.at[i, "grad_ts"] = grad_ts if grad else np.nan
        res.n_labeled += 1
        if bars.empty:
            continue
        for T in C.DECISION_SECONDS:
            if grad and s2g <= T:
                continue  # already graduated at decision time -> not a tradable decision
            f = LF.live_features(bars, T)
            if f.empty:
                continue
            elig = LF.eligibility(bars, T)  # proxy for training's trades_total >= 5 rule (candles have no trade counts)
            ret, why, hold = LF.simulate_live(bars, T, grad, s2g)
            row = f.iloc[0].to_dict()
            row.update({"pool": r["pool"], "token": r["token"], "name": r["name"], "T": T, "created_ts": r["created_ts"],
                        "grad": int(grad), "s2g": s2g, "ret_net": ret, "exit_reason": why, "hold_min": hold,
                        "screen_tx": r["screen_tx"], "screen_age_s": r.get("screen_ts", np.nan) - r["created_ts"],
                        "label_ts": now, **elig})
            ch = champs[T]
            if ch is not None:  # out-of-time prediction by the model that was champion when this was collected
                row["p_grad_champion"] = float(ch.predict(f)[0])
                row["champion_version"] = ch.meta.get("version", "0")
            new_rows[T].append(row)
            res.n_examples += 1
    C.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    for T, rows in new_rows.items():
        if not rows:
            continue
        p = C.LIVE_DIR / f"examples_T{T}.parquet"
        df = pd.DataFrame(rows)
        if p.exists():
            df = pd.concat([pd.read_parquet(p), df], ignore_index=True).drop_duplicates(["pool", "T"], keep="last")
        df.to_parquet(p, index=False)
    return reg, res
