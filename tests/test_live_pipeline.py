"""Screen / label stages with a fake GeckoTerminal client (no network)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.live import pipeline as P  # noqa: E402

SOL_USD = 100.0
CMAP = {"log_mcap_sol": list(np.log([28.0, 100.0, 400.0])), "curve_pct": [0.0, 40.0, 99.0]}


class FakeGT:
    def __init__(self, pools, candles):
        self.pools, self.candles, self.calls = pools, candles, []

    def pools_multi(self, addrs):
        self.calls.append(("pools_multi", list(addrs)))
        return [self.pools[a] for a in addrs if a in self.pools]

    def ohlcv_minute(self, pool, before=None, limit=1000):
        return self.candles.get(pool, [])

    def token_pools(self, token):
        return []


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LIVE_DIR", tmp_path / "live")
    monkeypatch.setattr(C, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "curve_map.json").write_text(json.dumps(CMAP))
    return tmp_path


def _reg(created_ts, pools):
    rows = [{"pool": p, "token": "tok_" + p, "name": p + "/SOL", "dex": "pump-fun", "created_ts": created_ts,
             "discovered_ts": created_ts + 30, "sol_usd": SOL_USD, "status": "discovered", "screen_tx": np.nan,
             "reserve_usd": np.nan, "grad_ts": np.nan, "label_ts": np.nan} for p in pools]
    return pd.DataFrame(rows)


def test_screen_logs_every_decision_and_records_screen_time_stats(env):
    created = time.time() - 7 * 60
    reg = _reg(created, ["busy", "quiet", "gone"])
    gt = FakeGT({"busy": {"pool": "busy", "tx_h1": 40, "vol_h1_usd": 9000.0, "reserve_usd": 5000.0, "sol_usd": SOL_USD},
                 "quiet": {"pool": "quiet", "tx_h1": 2, "vol_h1_usd": 30.0, "reserve_usd": 4000.0, "sol_usd": SOL_USD}}, {})
    reg, n = P.screen(gt, reg)
    assert n == 3
    st = dict(zip(reg["pool"], reg["status"]))
    assert st == {"busy": "screened", "quiet": "skip", "gone": "skip"}
    busy = reg[reg["pool"] == "busy"].iloc[0]
    assert busy["screen_tx"] == 40 and busy["screen_vol_usd"] == 9000.0
    assert busy["screen_ts"] - busy["created_ts"] == pytest.approx(7 * 60, abs=5)
    log = pd.read_parquet(C.LIVE_DIR / "screen_log.parquet").set_index("pool")
    assert set(log.index) == {"busy", "quiet", "gone"}  # skipped pools are logged too: the selection can be measured later
    assert bool(log.loc["busy", "kept"]) and not bool(log.loc["quiet", "kept"]) and not bool(log.loc["gone", "kept"])
    assert log.loc["busy", "screen_age_s"] == pytest.approx(7 * 60, abs=5)


def test_load_registry_adds_columns_missing_from_an_older_registry(env):
    old = _reg(time.time(), ["a"])
    C.LIVE_DIR.mkdir(parents=True)
    old.to_parquet(P.reg_path(), index=False)
    reg = P.load_registry()
    assert {"screen_ts", "screen_vol_usd"} <= set(reg.columns)


def test_label_stores_eligibility_and_screen_age_per_example(env):
    label_age = 15 * 60
    created = time.time() - label_age - 60
    t0 = int(created // 60 * 60)
    reg = _reg(created, ["busy", "dead"])
    reg["status"] = "screened"
    reg["screen_tx"] = 30.0
    reg["screen_ts"] = created + 6 * 60
    # busy: trades in minutes 0, 1 and 3 (2 SOL+ of volume by T=120/300); dead: one dust candle
    candles = {
        "busy": [[t0 + 60 * m, 2.8e-8, 3.0e-8, 2.7e-8, 2.9e-8 + 1e-9 * m, 400.0] for m in (0, 1, 3)],
        "dead": [[t0, 2.8e-8, 2.8e-8, 2.8e-8, 2.8e-8, 1.0]],
    }
    gt = FakeGT({}, candles)
    reg, res = P.label(gt, reg, label_age_s=label_age, max_pools=10)
    assert res.n_labeled == 2 and res.n_examples == 4  # 2 pools x T in (120, 300)
    for T in C.DECISION_SECONDS:
        ex = pd.read_parquet(C.LIVE_DIR / f"examples_T{T}.parquet").set_index("pool")
        assert {"eligible", "active_min_by_T", "vol_total_sol_by_T", "screen_age_s"} <= set(ex.columns)
        assert bool(ex.loc["busy", "eligible"]) and not bool(ex.loc["dead", "eligible"])
        assert ex.loc["busy", "active_min_by_T"] >= 1
        assert ex.loc["dead", "vol_total_sol_by_T"] == pytest.approx(0.01)
        assert ex.loc["busy", "screen_age_s"] == pytest.approx(6 * 60, abs=1)
    assert set(reg["status"]) == {"labeled"}
