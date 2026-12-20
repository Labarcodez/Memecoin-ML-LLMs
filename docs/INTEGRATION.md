# Integration guide: models → Grok-Memecoin-Trader bots

Status: **proposal and advisory library only.** Nothing in `Labarcodez/Grok-Memecoin-Trader` has been changed. Everything
here is paper-only, with no orders, no network calls and no keys. **V.E.R.O.N.I.C.A keeps veto power** over every output.

Written against the upstream README (SOL_MEME_PAPER risk policy **v0.4.5**, last updated 20 Dec 2026).

## 1. What is in this repo for the bots

| Piece | Where | Needs |
|---|---|---|
| Risk-policy calculator (sizing, exit rules) | `mememl/integration/policy.py` | stdlib only |
| Scoring API (`Scorer`) | `mememl/integration/scorer.py` | lightgbm, pandas (lazy); torch/transformers only for the name model |
| Models | `models/` (`launch_T{120,300}_{live,lite,full}_{grad,ev}`, `postgrad_{fail,rug,dump60}`, `name_lm`) | – |
| Live status for J.A.R.V.I.S | `reports/live_status.json` (written by `scripts/adapt_live.py`) | – |

```python
from mememl.integration.scorer import Scorer
from mememl.integration import policy

sc = Scorer()                                       # models/ in this repo
r = sc.score_launch(features, T_seconds=300)        # -> p_grad, ml_score (0-100), passes_gate, warnings
v = sc.rug_veto_advice(postgrad_features)           # -> flags + recommend_veto (advisory)
size = policy.size_new_position(equity, open_positions, stop_distance_pct=0.25, score=bot_score)
exit_ = policy.exit_advice(position_state, now)     # -> hold / exit, which rules fired, hard vs preferred
```

`python -m mememl.integration.scorer --demo` scores one synthetic row to prove the models load.

`ml_score` is a fixed piecewise-linear readability map of the calibrated probability (`ML_SCORE_KNOTS`). **It is not the
scanner's own 0-100 score**, so do not compare it with the bots' `score >= 75` gate. `passes_gate` is `null` for the
shipped launch models: no score threshold had a positive mean net return on the validation block, so no gate is recommended
(the bundle stores `gate_threshold_p_grad: null` and says why). Use the raw probability as a **ranking** signal, not a buy signal.

## 2. Mapping to the bots

| Bot (README role) | Model / helper | Use |
|---|---|---|
| **F.R.I.D.A.Y** (market scanner, every 5 min, ~1,000 pairs) | `launch_T*_live_grad`, `postgrad_rug`, `postgrad_fail` | An extra ranking input for **fresh pump.fun launches** (a token ~2 or ~5 minutes old) and a rug/fail probability for **recently graduated** pairs. Not a replacement for the hard rug disqualifiers. |
| **A.P.O.L.L.O** (paper trader, every 10 min) | `launch_T*_*_grad`, `policy.size_new_position` | Entry gate input and a sizing calculator that follows v0.4.5. |
| **M.E.R.C.U.R.Y** (exit monitor) | `postgrad_dump60`, `policy.exit_advice` | `p_dump60` for "will it fall ≥20% in the next hour"; `exit_advice` encodes the 4h time-stop, 45-min dead tape, 90-95% curve and ~15% pullback rules. |
| **V.E.R.O.N.I.C.A** (risk manager, veto) | `Scorer.rug_veto_advice`, `policy` constants | Advisory flags only. `recommend_veto` is a recommendation, never an approval. The caps live in `policy.py` as constants so they can be changed in one place when the policy version changes. |
| **H.O.M.E.R** (X / social monitor) | `name_lm` via `Scorer.score_name` | **Not a social monitor.** The model reads only token name and symbol. Its signal is weak (below). It could act as a small prior; it cannot replace the X digests. |
| **J.A.R.V.I.S** (reporting hub) | `reports/live_status.json`, `reports/live_adaptation_log.jsonl` | Source for "which model version is live, did the last adaptation cycle promote anything, how is the live paper gate doing". |

## 3. Inputs each model needs and where they come from

* **Launch models** (`score_launch`): the columns of `mememl.data.launch.feature_columns("live")`: 17 features built from
  the token's first T seconds of **minute bars** (volume, returns, drawdown, market cap, curve progress). With public data,
  build them from GeckoTerminal minute OHLCV using `mememl.live.features.candles_to_bars` and `live_features`. They use the
  same SQL as training, which avoids train/serve skew. Curve progress is derived from market cap with `models/curve_map.json`.
  The `lite` and `full` sets need trade counts and wallet-level fields that only the pump.fun trade stream gives
  (`full` also needs creator history and dev-buy fields); DexScreener and GeckoTerminal do not provide them. Use `live` unless you have that stream.
* **Post-graduation models** (`score_postgrad`, `rug_veto_advice`): `mememl.data.postgrad.POSTGRAD_FEATURES` (26 columns).
  DexScreener gives price change 5m/1h, liquidity, 5m/1h volume, buys/sells and market cap. The history-dependent ones
  (`ret_since_grad`, `liq_ratio_first`, `max_dd_so_far`, `price_vs_peak`, `age_min`) need the bot to keep its own snapshots from graduation on.
  The token-level fields (`s2g`, `dev_buy_pct`, `creator_past_tokens`, `creator_past_rugs`, `initial_buy_sol`, `is_mayhem`, `is_cashback`)
  are pump.fun-side data. **Missing columns are filled with NaN and reported back in `missing_features`; accuracy with many missing columns was not evaluated.**
* **Name model** (`score_name`): token name and symbol strings.

## 4. What the scoring does NOT cover

* **Anything that is not a fresh pump.fun launch.** Training data is pump.fun launches **4 Jul to 14 Jul 2026** (after the corpus outage) (Hugging Face
  corpus `Slinky21/Pumpfun_Memecoin_Corpus`). Older tokens, Raydium / Meteora / LaunchLab-native pools and other chains are out of
  scope. Launch scores are only meaningful when taken at the model's decision time (about 120 s or 300 s of age; `age_seconds`
  triggers a warning outside ±90 s). A 5-minute scanner cadence will only catch a token in that window by luck of alignment.
* **A different execution model.** The training simulator assumed a 60-second fill latency on entry and exit and these exits: curve ≥ 90%,
  15% trailing stop, 30% hard stop, 30-minute time stop, 4-minute dead tape. **Policy v0.4.5 uses a 4-hour time-stop and a
  45-minute dead tape**, A.P.O.L.L.O evaluates every 10 minutes, and the sleeve is $200. The reported returns were **not**
  measured under v0.4.5 rules. `scripts/sensitivity.py` re-simulates with longer latency (`reports/sensitivity.json`, section 2b of `reports/EVALUATION.md`): the longer the delay between the score and the fill, the larger the share of eventual graduates that have already migrated. **Launch scoring needs a sub-minute loop; behind a 10-minute cadence use the post-graduation models.** The 4-hour time-stop cannot be simulated (the corpus has 60-second bars for the first 30 minutes only).
* **Regime change.** The corpus documents regime breaks; the graduation base rate moves across the period, and the sign of the
  post-graduation "hold" baseline differs between the validation and test blocks (see `reports/gbdt_metrics.json`).

## 5. Honest performance caveats

All figures live in `reports/EVALUATION.md` (generated from `reports/*.json`); they are not copied here so they cannot go stale.

* **Ranking skill: yes.** The graduation classifiers rank held-out launches well at both decision times (section 1 of the report), and the post-graduation models rank fail / rug / dump risk well (section 3).
* **Net trading edge after costs: not demonstrated.** On standard-curve launches, buying every eligible launch loses money after fees, tips and price impact, and so does buying only the model's top slice or using the net-return regressor (section 2). No score threshold had a positive validation mean, so no gate is shipped. **Treat `p_grad` as a ranking input, not a profit signal.**
* **Mayhem-mode launches are not scored for return.** Their bars do not follow the standard curve and give implausibly positive simulated returns (section 5 of the report). The classifier still scores them (Mayhem is a feature), but nothing here says a buyer could have earned the simulated return on one.
* **Exit helper.** The `postgrad_dump60` rule reduced the loss of an always-hold baseline in the test block and gave up return in the validation block (section 3). Treat it as tail-risk protection, not a free improvement.
* **Leak found and excluded.** Holder-concentration columns (`initial_holder_count`, `top1_pct`, `top5_pct`, `top10_pct`, `initial_gini`) lift graduation AUC to about 1.0 because they are measured later in a token's life. They are listed in `LEAKY_EXCLUDED` and are never inputs. If the bots have holder data at decision time, do **not** feed it to these models.
* **Name model: weak.** `sigmoid(logit)` is not a probability because negatives were subsampled in training. **TapeGPT**: see the stack table in section 4; neither is worth the extra dependency unless you are already running torch.
* Paper results from the bots (+$10.03 on the sleeve per the README) are a handful of trades and say nothing statistically about these models.

## 6. Proposal for wiring into the Grok repo (do only after the user approves)

Nothing below has been done. The upstream repo is still untouched.

1. **Decide the hosting.** The bots run as scheduled automations and a static `index.html`. The models need Python, so either
   (a) a small read-only scoring service or scheduled job in this repo that publishes JSON (preferred: no changes to the Grok repo
   beyond reading it), or (b) vendor `mememl/integration` + `models/` into the Grok repo.
2. **Shadow mode first.** Log `p_grad`, `ml_score`, `p_rug`, `p_dump60` next to every candidate F.R.I.D.A.Y queues and every position A.P.O.L.L.O
   opens, **without changing any decision**, for at least a few hundred closed paper trades.
3. **Evaluate in shadow.** Compare outcomes by score bucket under the bots' *own* exit rules and 10-minute cadence, with confidence intervals. Only promote a model to a gate if the lift survives that test.
4. **Then, one gate at a time, with V.E.R.O.N.I.C.A's sign-off:** (i) rug/fail flags as extra *soft* penalties (hard vetoes stay absolute); (ii) `p_dump60` as an additional M.E.R.C.U.R.Y exit trigger; (iii) the launch gate as a fast-track input for very young pools.
5. **Policy sync.** If the sleeve or policy version changes, update the constants in `mememl/integration/policy.py` (`POLICY_VERSION`) and the tests in `tests/test_integration.py`.
6. **Reporting.** Have J.A.R.V.I.S read `reports/live_status.json` and append model version, last promotion and the live gate's paper result to its consolidated updates.

### Open questions for the policy owner

* The README says per-trade size "scales down proportionally when holding 7-8 positions". `policy.py` models this as a linear ramp
  (6 open → 100%, 7 open → 50%, 8 open → blocked). Please confirm or give the exact rule.
* A pullback exit is applied only after the position has traded above its entry (a profit-protecting rule); stops handle losers.
* A $1 minimum order is a dust floor I added; it is not in the README.
