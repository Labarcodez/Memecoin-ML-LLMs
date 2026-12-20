"""Minimal, polite GeckoTerminal (public, keyless) client for Solana pools.

The free tier allows roughly 30 calls/minute, so every call goes through one global rate limiter and
429/5xx responses are retried with backoff. Nothing here needs an API key.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

BASE = "https://api.geckoterminal.com/api/v2"
HEADERS = {"Accept": "application/json;version=20230302", "User-Agent": "memecoin-ml-llms/0.1 (research)"}
SOL_MINT = "So11111111111111111111111111111111111111112"


class GeckoTerminal:
    def __init__(self, min_interval: float = 2.2, timeout: float = 30.0):
        self.min_interval = min_interval
        self.timeout = timeout
        self._last = 0.0
        self.calls = 0

    def _get(self, path: str, retries: int = 5):
        for attempt in range(retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            self.calls += 1
            try:
                req = urllib.request.Request(BASE + path, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(60, 5 * (attempt + 1) ** 1.5))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(3 * (attempt + 1))
        return None

    # ---- parsing -----------------------------------------------------------------------------
    @staticmethod
    def parse_pool(p: dict) -> dict:
        a, rel = p["attributes"], p["relationships"]
        tx = a.get("transactions") or {}
        h1 = tx.get("h1") or {}
        m5 = tx.get("m5") or {}
        f = lambda x: float(x) if x not in (None, "") else None
        quote = rel["quote_token"]["data"]["id"].split("_", 1)[1]
        return {
            "pool": a["address"], "token": rel["base_token"]["data"]["id"].split("_", 1)[1], "quote": quote,
            "name": a.get("name"), "dex": rel["dex"]["data"]["id"], "created_at": a.get("pool_created_at"),
            "sol_usd": f(a.get("quote_token_price_usd")) if quote == SOL_MINT else None,
            "price_usd": f(a.get("base_token_price_usd")), "fdv_usd": f(a.get("fdv_usd")),
            "reserve_usd": f(a.get("reserve_in_usd")),
            "tx_h1": (h1.get("buys") or 0) + (h1.get("sells") or 0), "tx_m5": (m5.get("buys") or 0) + (m5.get("sells") or 0),
            "buyers_h1": h1.get("buyers"), "sellers_h1": h1.get("sellers"),
            "vol_h1_usd": f((a.get("volume_usd") or {}).get("h1")),
        }

    # ---- endpoints ---------------------------------------------------------------------------
    def new_pools(self, page: int = 1) -> list[dict]:
        d = self._get(f"/networks/solana/new_pools?page={page}")
        return [self.parse_pool(p) for p in (d or {}).get("data", [])]

    def pools_multi(self, addrs: list[str]) -> list[dict]:
        out = []
        for i in range(0, len(addrs), 30):
            d = self._get("/networks/solana/pools/multi/" + ",".join(addrs[i : i + 30]))
            out += [self.parse_pool(p) for p in (d or {}).get("data", [])]
        return out

    def ohlcv_minute(self, pool: str, before: int | None = None, limit: int = 1000) -> list[list[float]]:
        # include_empty_intervals=true asks the API for zero-volume minutes too, so live bars are as dense as the corpus
        # bars (92% of corpus phase-1 rows are zero-trade filler). candles_to_bars forward-fills any minute the API still
        # omits, so correctness does not depend on the API honouring the parameter.
        q = f"?aggregate=1&limit={limit}&currency=usd&include_empty_intervals=true" + (f"&before_timestamp={before}" if before else "")
        d = self._get(f"/networks/solana/pools/{pool}/ohlcv/minute{q}")
        lst = ((d or {}).get("data") or {}).get("attributes", {}).get("ohlcv_list", [])
        return sorted(lst, key=lambda r: r[0])  # [ts, o, h, l, c, volume_usd]

    def token_pools(self, token: str) -> list[dict]:
        d = self._get(f"/networks/solana/tokens/{token}/pools?page=1")
        return [self.parse_pool(p) for p in (d or {}).get("data", [])]
