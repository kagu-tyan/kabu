# Stateful trader brain — research replay v7

This is a separate research-only path alongside autonomous strategy generation. It is NOT live trading or a validated profitable system.

## Run

From the project root in PowerShell, first run pytest. Offline plumbing test (no API key required):

```powershell
.\.venv\Scripts\python.exe scripts\run_trader_replay.py --split-manifest data/processed/AUDJPY/research_partitions/manifest.json
```

After reviewing the journal, explicitly opt into a small paid model experiment:

```powershell
.\.venv\Scripts\python.exe scripts\run_trader_replay.py --split-manifest data/processed/AUDJPY/research_partitions/manifest.json --use-llm --max-api-calls 12
```

Uses the existing model/environment configuration. Maximum attempted calls is bounded; monetary cost is not hard-capped. The smoke path is artificial, never evidence of profitability. Output is saved under research/trader_replays or research/trader_replay_smoke. Existing autonomous strategy records are unchanged.

## State and chronology

Only research candles are replayed. At completed M15 bar close, compute causal context; mature prior observations at 4/8/16 bars, using non-overlapping anchors per horizon. Retrieve same-context statistics, same-regime comparison and four feature-similar historical cases per horizon. These are descriptive outcomes, not independent samples or calibrated odds. The model sees recent price history, differences, previous thoughts, original entry thesis, invalidation, extension condition, position progress, and related completed trades/forecasts from the same run. Forecasts are made even when waiting and scored only after their horizon matures. A fixed 5-pip threshold defines up/down/flat. Brier score is multiclass sum of squared probability errors (lower better), not proof of edge.

Flat decisions are spaced; holding decisions happen on each completed candle. HOLD is distinct from WAIT and EXIT. Execution uses next open, bid/ask and configured slippage. Hard stop checks executable OHLC, worsened open fill on gaps; stop cannot loosen. Independent exposure, spread, entry-gap, drawdown, holding time and call limits apply. No new entry without budget for a review. Predetermined replay/holding exits use close proxies; exhausted decision budgets exit at the next open and remaining bars are observed without further calls to mature forecasts; gap/data/invalid-decision exits are conservative proxies, not exact tick execution. M15 cannot resolve all intrabar paths; losses may exceed limits on gaps. No margin, swap, commissions or live execution model. Cash sizing is fixed. No guarantee of safe exits.

The durable journal records explicit decision rationales, predictions, immutable original plan, reviews, outcomes and numerical reflection. This is not private model reasoning or neural weight training. Memory retrieval is online inside one replay; cross-run knowledge promotion and verified research conclusions are not yet implemented. Do not load later-run records into earlier replay windows. Next stage: autonomous market-behavior hypothesis testing with matched baselines, chronological replication and uncertainty; persistent time-indexed verified knowledge; retrospective GPT reflection with evidence; fixed-plan comparison and untouched forward evaluation. Selection/final partitions remain excluded from model prompts.


## Forecast feedback v2

Every decision sees newly matured forecasts in chronological order, the latest resolved forecasts regardless of context similarity, pending forecast progress, recent signed forecast errors grouped by horizon, completed price moves and changes in context since the previous decision. In v3 the program attaches the newest newly matured forecast's index and predicted/actual pips directly, marked forecast_review_source=program. No newly matured result means a null review. Model-supplied copies of these fields are ignored. The model must still supply a nonempty learning_update, with Japanese explanations requested. The journal stores both the factual feedback and the model's explanation separately. This guarantees correct record linkage, not factual accuracy of the model's explanation or evidence of learning. Invalid trading decisions and missing learning_update still fail closed. Do not force a direction or a trade from recent bias. Compare v1 and v2 on identical research windows and model settings before drawing conclusions. Cross-run learning remains unimplemented.


## Forecast benchmarking v4

Use --forecast-horizon 8 for a fixed two-hour forecast experiment. The default remains adaptive horizon selection. A mismatched fixed horizon is rejected, never silently relabeled. Every accepted forecast stores two causal comparators at its own horizon: equal probabilities with zero point movement, and historical frequencies with a median point prediction from the first available context group with at least 20 matured observations (exact context, regime/phase, regime; otherwise uniform fallback). The 20-observation threshold is a heuristic. These are not trade signals. Compare model and baseline scores on identical scored observations, with separate horizon summaries; overall mixed-horizon results should not be used to compare experiments with different horizons. Historical point median targets absolute error, not expected return. No learning or profit claim follows from a small sample. The model remains responsible for forecasts and trade decisions. The journal now includes the historical aggregate evidence at decision time. Cross-run learning remains unimplemented.


## Optional reasoning model experiment

The replay CLI accepts --reasoning-effort low/medium/high, which sets Chat Completions reasoning_effort and omits temperature. Use a model supporting the selected effort and JSON mode. --max-completion-tokens optionally bounds per-call completion tokens including reasoning; it is not a monetary cap. Request settings are recorded without credentials. Existing callers and experiments without these switches retain their previous request format. Example:

```powershell
$env:OPENAI_MODEL = "gpt-5.5"
$env:LLM_TIMEOUT_SECONDS = "180"
.\.venv\Scripts\python.exe scripts\run_trader_replay.py --split-manifest data/processed/AUDJPY/research_partitions/manifest.json --use-llm --max-api-calls 12 --forecast-horizon 8 --reasoning-effort medium --max-completion-tokens 8192
```

This compares the same research window and forecast horizon, but model-specific inference settings differ. No API compatibility or prediction performance is guaranteed until tested. Never reuse this model selection for the autonomous research loop without checking its separate price estimator and API compatibility. The test window has already been inspected repeatedly and is not a holdout.


## Decision coverage v5

A ready mixed regime / uncertain phase is a valid observation, not missing data. The previous flat-position gate skipped it entirely, which could produce zero calls for a full window. V5 removes only the phase exclusion; missing/unready context still skips scheduled flat decisions. The model may abstain or propose a trade under the existing independent execution and risk limits. No classifier thresholds were changed. The result and CLI report scheduled flat decision slots, unready slots, ready regime/phase counts, and bars skipped after the call budget. These counts exclude the terminal bar and are not trade counts. A zero-call run is not a WAIT decision. The old and new policies may observe different timestamps, so compare models on the same policy and matched observations. This is research-only.


## Post-trade self-review v6

Opt in with --max-reflection-calls 2 alongside --use-llm. This is a separate attempted-call budget, in addition to the decision budget; no monetary cap. A completed trade can trigger a second model request that reviews entry, management, exit, forecast errors, a conditional lesson, applicability, uncertainty and a falsifiable hypothesis. The review sees the actual simulated fill, original plan, preceding decisions, reviews, actually applied stop history and up to eight forecasts resolved by the exit candle's open. No exit-bar OHLC or post-exit prices are provided. Its conservative availability timestamp is the exit candle's close. The journal stores the evidence and validated review; subsequent decisions see up to three recent reviews and related trades. Reviews are explicitly unverified hypotheses, not automatic rules. Failure is logged without raw exceptions and does not undo a fill or alter the execution safety rules. The model request settings are shared with decisions; usage entries distinguish purposes. Existing replay records are not automatically loaded, and there is no cross-run memory promotion or model weight training. A separate chronological knowledge validation and persistence stage is still needed. This is not evidence of profit or learning effectiveness.


## V7 optional frozen study memory

See docs/market_study.md. --study-memory rebuilds a causal, pre-start research snapshot and records the recalled associations in each decision journal. It does not read full-period reports or prior trade journals. No model calls are needed to build it. The snapshot is provisional and frozen for the run; no automatic promotion to trading rules. The default does not build a snapshot. Prompt wording changes, so v6 and v7 are not identical model experiments.
