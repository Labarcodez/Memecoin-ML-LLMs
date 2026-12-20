"""Run the live collector for a fixed wall-clock budget (designed for a scheduled GitHub Actions job).

    python scripts/collect_live.py --minutes 12

Safe to run repeatedly: state lives in data/live/registry.parquet, labelled examples in data/live/examples_T*.parquet.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl.live import pipeline as P  # noqa: E402
from mememl.live.geckoterminal import GeckoTerminal  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--sweep-every-s", type=float, default=180.0)
    ap.add_argument("--discover-until-min", type=float, default=None, help="stop discovering this many minutes into the run (default: 55%)")
    ap.add_argument("--label-age-min", type=float, default=P.LABEL_AGE_S / 60)
    ap.add_argument("--screen-age-min", type=float, default=P.SCREEN_AGE_S / 60)
    ap.add_argument("--max-label", type=int, default=12)
    ap.add_argument("--min-interval", type=float, default=2.2)
    args = ap.parse_args()

    gt = GeckoTerminal(min_interval=args.min_interval)
    reg = P.load_registry()
    start = time.time()
    end = start + args.minutes * 60
    disc_until = start + 60 * (args.discover_until_min if args.discover_until_min is not None else args.minutes * 0.55)
    last_sweep, totals = 0.0, dict(discovered=0, screened=0, labeled=0, examples=0)
    while time.time() < end:
        if time.time() < disc_until and time.time() - last_sweep >= args.sweep_every_s:
            reg, n = P.discover(gt, reg)
            totals["discovered"] += n
            last_sweep = time.time()
        reg, n = P.screen(gt, reg, args.screen_age_min * 60)
        totals["screened"] += n
        reg, res = P.label(gt, reg, args.label_age_min * 60, max_pools=args.max_label if time.time() < end - 60 else 1)
        totals["labeled"] += res.n_labeled
        totals["examples"] += res.n_examples
        P.save_registry(reg)
        print(f"[{(time.time() - start) / 60:5.1f}m] calls={gt.calls} {totals} registry={reg['status'].value_counts().to_dict()}", flush=True)
        time.sleep(5)
    P.save_registry(reg)


if __name__ == "__main__":
    main()
