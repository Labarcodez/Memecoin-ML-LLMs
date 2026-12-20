# memecoin-ml-llms

Trained models for the [Grok-Memecoin-Trader](https://github.com/Labarcodez/Grok-Memecoin-Trader) paper-trading desk, plus the pipeline that keeps retraining them on live data.
**Paper research only. Nothing here places orders, holds keys or gives financial advice.** The Grok-Memecoin-Trader repository has not been modified; see [docs/INTEGRATION.md](docs/INTEGRATION.md) for how the models could be wired in later.

## Read this first: what the models can and cannot do

* **They rank launches well.** Held-out test AUC for "will this pump.fun launch graduate to PumpSwap within 75 minutes" is 0.90 at 2 minutes of age and 0.96 at 5 minutes, using only features a public candle API provides. The top 1% of scores graduates about 31% (2 min) and 39% (5 min) of the time against base rates of 2.6% and 1.6%.
* **A net trading edge after costs is not demonstrated, and no trading gate is shipped.** On standard-curve launches, buying every eligible launch loses about 8% per trade after fees, tips and price impact. Buying only the model's top 1%, top 5% or its net-return regressor's picks does not beat that: every selection has a negative mean, and no confidence interval is above zero. No score threshold had a positive mean on the validation block, so the launch bundles ship `gate_threshold_p_grad: null`. `p_grad` is a ranking signal, not a buy signal. Details and tables: [reports/EVALUATION.md](reports/EVALUATION.md).
* **Speed is the edge, and a 10-minute loop loses it.** With 5 minutes between the score and the fill, 27% of the 2-minute graduates have already migrated and can no longer be bought on the curve. The Grok desk's A.P.O.L.L.O evaluates every 10 minutes, so the launch models only make sense behind a sub-minute loop; with the current cadence the post-graduation models are the relevant ones.
* **An earlier version of these results was wrong, and was corrected.** An independent audit found that the simulated prices for Mayhem-mode launches do not follow the standard curve and give implausibly positive returns (they are now excluded from every return number), that positions still open at migration were priced at a frozen curve price, and that about 25% of graduates had a missing graduation time and were being labelled as non-graduates. Those are fixed and covered by tests (`tests/test_sim_v2.py`). The earlier, more flattering gate numbers should be disregarded.
* **"24/7 learning" is real but modest.** GitHub Actions collect and label fresh launches around the clock and retrain a challenger model on a schedule; a challenger replaces the champion only if it wins on a time-ordered holdout. That keeps the models calibrated as the market shifts. It cannot create an edge the data does not contain, and the live set starts empty and stays small for days.
* **A data leak was found and removed.** The corpus has holder-concentration fields that look usable at decision time but were measured later (AUC jumps to about 0.997 with them). No shipped model uses them. Audit: `scripts/audit_leak.py`.

## Models

| Model (bot role) | What it predicts | Type | Artifact | Test result |
|---|---|---|---|---|
| Launch graduation, T=120s / 300s (A.P.O.L.L.O entry) | P(launch graduates within 75 min), calibrated on validation. No trading gate. | LightGBM, 3 feature sets (`live`, `lite`, `full`) | `models/launch_T{120,300}_{set}_grad` | AUC 0.902 / 0.959 (`live`) |
| Launch net-return (A.P.O.L.L.O entry) | Simulated net return of a bonding-curve trade | LightGBM regressor | `models/launch_T*_*_ev` | no positive selection, see report |
| Post-graduation fail / rug / dump (F.R.I.D.A.Y rug risk, M.E.R.C.U.R.Y exit timing) | forward-looking only: price down 50% or more in 60 min, price or liquidity down 80% or more, 20% or more drawdown within 60 min | LightGBM | `models/postgrad_{fail,rug,dump60}` | AUC 0.797 / 0.869 / 0.867 |
| TapeGPT (sequence model) | P(graduate) from minute-bar "tape" tokens | 4-layer GPT, d=128, trained from scratch (3.3 MB) | `models/tape_gpt` | AUC 0.889 / 0.953; stacked on the GBDT it adds about +0.002 AUC |
| Name/symbol LM (H.O.M.E.R text prior) | P(graduate) from token name and symbol | MiniLM-L6 fine-tuned on CPU, fp16 (45 MB) | `models/name_lm` | AUC 0.59 over all tokens, near chance among eligible launches, adds nothing measurable on top of market data |
| Live adapter | Champion/challenger retraining, drift (PSI) and a live paper report | LightGBM continuation + Platt recalibration | `scripts/adapt_live.py` | `reports/live_status.json` |

H.O.M.E.R in the desk is an X/social monitor; the name model reads only the token name and symbol, so it is a weak prior, not a social-sentiment model.

## Data and evaluation design

* **Training corpus:** Hugging Face dataset [`Slinky21/Pumpfun_Memecoin_Corpus`](https://huggingface.co/datasets/Slinky21/Pumpfun_Memecoin_Corpus) (pump.fun launches, trades and snapshots, June to mid-July 2026). The dataset metadata says MIT while the card says CC BY 4.0; credit is given here under the stricter reading. Not redistributed in this repo.
* **Used window:** launches from 4 Jul 2026 13:12 UTC, after a corpus outage that changed the graduation rate (training on the post-outage window alone matched training on everything in a check). Splits are by launch time: train before 7 Jul, a one-day gap, validation 8-10 Jul, test from 11 Jul. A second outage inside the test block is excluded with a 2-hour buffer. Thresholds and calibration use validation only; the test block is used for the reported numbers.
* **Shipped models are the evaluated models:** trained on the train block, calibrated on validation, not refit afterwards. Every reported number describes the artifact in `models/`.
* **Followed the corpus' documented issues:** corrected concentration columns, suspect rows nulled, regime breaks, outages, `entry_price_*` proxies excluded, holder fields excluded as leaky.
* **Trade simulator** (`mememl/sim.py`): decision at T seconds, fill at the close of the next 60-second bar, exits at curve >= 90% (the corpus `curve` field, which reaches 90 well before migration), a 15% trailing pullback, a 30% hard stop, a 30-minute time stop or a 4-minute dead tape (the last three never fire on this corpus, see the report), filled with the same 60-second delay as entries; a position still open at migration is priced from the post-graduation snapshots; 0.25 SOL position, 125 bps fee per side, 0.003 SOL tip per transaction, price impact from the virtual reserves. Returns are evaluated on standard-curve (non-Mayhem) launches only, with creator-clustered bootstrap intervals. It is an approximation, not a fill model, and it marks tokens that stop trading at their last bar close, which flatters real results.
* **Deterministic:** re-running the suite reproduces every metric.

## 24/7 learning

```
GitHub Actions  collect.yml (every 20 min)      adapt.yml (every 6 h)
  GeckoTerminal new pools -> screen -> label        examples_T*.parquet -> challenger LightGBM
  (age 6 min / 75 min, graduation detected          promote only if the recalibrated challenger beats the
   by a PumpSwap pool for the same token)           recalibrated champion on a time-ordered holdout; drift report (PSI)
  -> data/live/examples_T{120,300}.parquet          -> models/ + reports/live_status.json
```

The live features use the same DuckDB SQL and the same simulator as training, so training and serving cannot drift apart silently. Live candles have no curve field; progress is derived from market cap with `models/curve_map.json`, and empty minutes are filled so the bars are contiguous like the training bars. Every adaptation decision is appended to `reports/live_adaptation_log.jsonl`. GitHub's free Actions minutes cover this on a public repo; on a private repo reduce the collector cron rate. The collector's pool screen is not random, which introduces a selection bias documented in `mememl/live/pipeline.py`. The live loop starts with no data, so nothing has been adapted yet.

## Quick start

```bash
pip install -r requirements.txt

# score a launch (needs the 17 `live` features, see docs/INTEGRATION.md)
python -m mememl.integration.scorer --demo

# one adaptation cycle on whatever live data exists
python scripts/adapt_live.py

# collect live data for 10 minutes
python scripts/collect_live.py --minutes 10
```

Reproduce training (needs the corpus downloaded from Hugging Face; the first script builds the DuckDB tables):

```bash
python scripts/train_gbdt_suite.py   # launch + post-graduation LightGBM, curve map, drift references
python scripts/train_name_lm.py      # name model
python scripts/train_tape_gpt.py     # TapeGPT
python scripts/eval_stack.py         # does text/sequence add anything on top of the GBDT?
python scripts/sensitivity.py        # latency / fee / dead-tape sensitivity
python scripts/audit_leak.py         # holder-field leak ablation
python scripts/audit_mayhem.py       # why Mayhem-mode launches are excluded from trade returns
python scripts/make_report.py        # writes reports/EVALUATION.md
python -m pytest -q tests
```

Training ran on 2 CPU cores with no GPU: the GBDT suite takes a few minutes, the name model about 11 minutes, TapeGPT about 5 minutes.

## Layout

```
mememl/            data (launch, postgrad), models (gbdt, name_lm, tape_gpt), sim, eval, live (collector, features, adapt), integration (policy, scorer)
scripts/           training, evaluation, audits, collection and adaptation entry points
models/            trained artifacts and curve_map.json
reports/           metrics JSON, EVALUATION.md, live status and adaptation log
data/live/         live registry and labelled examples written by the collector
tests/             simulator, features, evaluation, live pipeline, adaptation, integration
docs/INTEGRATION.md   how the models map to F.R.I.D.A.Y / A.P.O.L.L.O / V.E.R.O.N.I.C.A / M.E.R.C.U.R.Y / H.O.M.E.R / J.A.R.V.I.S
.github/workflows/    collect.yml, adapt.yml
```

## Known limits

pump.fun launches only; the corpus ends in mid-July 2026 and its usable window is about 8 days; the graduation rate moved a lot inside the corpus; costs are assumptions; the simulator cannot model the Grok desk's 4-hour hold (the corpus has 60-second bars for the first 30 minutes only), and three of its five exit rules (30% hard stop, time stop, dead tape) never fire, so in practice a trade exits on the 15% trailing pullback, the corpus `curve >= 90` rule or when the token stops trading; the post-graduation exit rule cut tail loss on the test block but gave up return on the validation block. Not financial advice.

Models and code: MIT. Base model: `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0). Data: see above.
