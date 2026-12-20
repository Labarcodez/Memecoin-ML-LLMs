"""Why Mayhem-mode launches are excluded from the trade simulation (and from every EV number in the reports).

Mayhem-mode tokens do not follow the standard curve in this corpus: a large share of their 60 s bars sit far below the launch
market cap and their virtual SOL reserves differ from the standard 30 SOL start. That does not prove the prices were untradable,
but a simulated fill on them gives strongly positive returns that nothing here supports. The graduation classifier still trains on every launch (Mayhem is a feature), but returns are evaluated on standard-curve
launches only. Writes reports/mayhem_audit.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402


LAUNCH_MCAP_SOL = 27.96  # market cap (SOL) of a fresh standard-curve launch


def main():
    db = sys.argv[1] if len(sys.argv) > 1 else str(C.WORK_DIR / "work.duckdb")
    con = duckdb.connect(db, read_only=True)
    rows = con.execute(f"""
    WITH b AS (SELECT mint, bool_or(mcap < 0.5 * {LAUNCH_MCAP_SOL}) AS any_below_half, bool_or(v_sol < 30) AS any_vsol_below_30
               FROM bars WHERE mcap IS NOT NULL GROUP BY mint)
    SELECT CASE WHEN t.is_mayhem = 1 THEN 'mayhem' WHEN t.is_cashback = 1 THEN 'cashback_only' ELSE 'standard' END AS mode,
           count(*) AS tokens, avg(t.grad_ever::INT) AS graduation_rate_ever,
           avg(b.any_below_half::INT) AS share_tokens_with_bar_below_half_launch_mcap,
           avg(b.any_vsol_below_30::INT) AS share_tokens_with_vsol_below_30
    FROM tok t JOIN b USING (mint) GROUP BY 1 ORDER BY 1""").fetchdf()
    out = {r["mode"]: {k: float(v) for k, v in r.items() if k != "mode"} for _, r in rows.iterrows()}
    (C.REPORTS_DIR / "mayhem_audit.json").write_text(json.dumps(out, indent=2))
    print(rows.to_string())
    # Bars are contiguous: the dead-tape exit rule needs a gap of >= dead_tape_min minutes between bars, so it (almost) never fires.
    gap = con.execute(f"""WITH g AS (SELECT mint, off - lag(off) OVER (PARTITION BY mint ORDER BY off) AS gap FROM bars)
        SELECT count(*) AS bars, count(DISTINCT mint) AS tokens,
               count(DISTINCT mint) FILTER (WHERE gap >= {C.EXIT.dead_tape_min * 60}) AS tokens_with_gap_ge_dead_tape FROM g""").fetchone()
    (C.REPORTS_DIR / "bar_density.json").write_text(json.dumps(
        {"bars": int(gap[0]), "tokens": int(gap[1]), "tokens_with_gap_ge_dead_tape_min": int(gap[2]), "dead_tape_min": C.EXIT.dead_tape_min}, indent=2))
    print("bar density:", gap)


if __name__ == "__main__":
    main()
