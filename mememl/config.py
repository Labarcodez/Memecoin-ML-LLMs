"""Central configuration: paths, time splits, and trading-cost assumptions.

Everything that changes a result lives here so reports can state exactly what was assumed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
LIVE_DIR = Path(os.environ.get("MEMEML_LIVE_DIR", REPO_ROOT / "data" / "live"))

# Raw research corpus (Slinky21/Pumpfun_Memecoin_Corpus on Hugging Face) is large and is NOT stored in git.
HF_DIR = Path(os.environ.get("MEMEML_HF_DIR", "/home/claude/data/hf"))
WORK_DIR = Path(os.environ.get("MEMEML_WORK_DIR", "/home/claude/data/work"))

# ---- Time handling -------------------------------------------------------------------------
# The corpus has a collection outage 2026-07-02 12:22 -> 07-04 13:12 UTC and the graduation rate jumps from ~0.06% to
# ~2.4% across it (the dataset card notes the platform's graduation rate itself climbed ~900x over the window).
# Before the break the graduation rate is about 0.1-0.2% (about 2% after). An ad-hoc check during development (not kept as a script)
# found that training on post-break launches only gave the same validation/test AUC with 6x fewer rows, so launches before the
# break are not used.
DATA_START = "2026-07-04 13:12:00+00"
# Walk-forward split on launch time (UTC) with a one-day embargo between blocks.
TRAIN_END = "2026-07-07 00:00:00+00"
VAL_START = "2026-07-08 00:00:00+00"
VAL_END = "2026-07-10 00:00:00+00"
TEST_START = "2026-07-11 00:00:00+00"
# A second outage sits inside the test block (07-11 20:04 -> 07-13 10:00); launches in the hours before it have truncated
# follow-up, so they are dropped. The same buffer is applied to the end of the corpus.
OUTAGE_STARTS = ["2026-07-11 20:04:00+00"]
CORPUS_END_BUFFER_H = 2
OUTAGE_BUFFER_H = 2
# Target definition: "graduates within 75 minutes of launch". The live collector can only label that far out, so training uses
# the same definition (about 11% of graduates in the corpus take longer than an hour).
GRAD_WINDOW_S = 4500


@dataclass(frozen=True)
class Costs:
    """Trading-cost model for the pump.fun bonding curve. All values are assumptions, not measurements."""

    position_sol: float = 0.25          # ~ $15 at the SOL price in the corpus era; ~8% of a $200 sleeve
    fee_bps: float = 125.0              # protocol + creator fee per side
    tip_sol: float = 0.003              # priority fee / tip per transaction
    # Price impact is modelled as position / virtual_sol_reserves (constant-product approximation).


COSTS = Costs()


@dataclass(frozen=True)
class ExitRule:
    """Exit rule for the simulated bonding-curve trade, mirroring the README's risk policy:
    exits near 90-95% curve progress or on a 15% pullback, plus a time-stop and dead-tape stop."""

    curve_exit_pct: float = 90.0
    trail_pullback: float = 0.15
    hard_stop: float = 0.30
    max_hold_min: int = 30
    dead_tape_min: int = 4


EXIT = ExitRule()
LATENCY_BARS = 1  # fill at the close of the first full 60s bar after the decision (60s latency)

DECISION_SECONDS = (120, 300)  # decide at 2 min and 5 min after launch
SEED = 7
