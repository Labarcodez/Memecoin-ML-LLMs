"""One adaptation cycle: drift check, champion/challenger retrain on live data, promote if better, write status.

    python scripts/adapt_live.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mememl import config as C  # noqa: E402
from mememl.live import adapt as A  # noqa: E402


def main():
    log_path = C.REPORTS_DIR / "live_adaptation_log.jsonl"
    status = {"updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cycles": [], "live_paper": []}
    for T in C.DECISION_SECONDS:
        rec = A.adapt_one(T, log_path)
        status["cycles"].append(rec)
        status["live_paper"].append(A.live_paper_report(T))
        print(json.dumps({k: rec.get(k) for k in ("T", "action", "reason", "n_examples", "n_positives")}), flush=True)
    (C.REPORTS_DIR / "live_status.json").write_text(json.dumps(status, indent=2, default=float))


if __name__ == "__main__":
    main()
