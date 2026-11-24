# WAIT learning (trader replay v11)

Opt in with `--wait-learning`. Each validated WAIT is recorded and reviewed only
when its original forecast horizon has closed, including the final observed bar
and bars after the decision budget is exhausted. The existing wait_review_v1
shadow evaluator is reused. Missing candles and rejected entries are not trades.
The first stop is binding, and the original horizon (or max hold) fixes the exit.
The shadow risk is the configured ceiling, not an optimized or recommended stop.

At each existing decision, recall at most three newly matured reviews and three
older completed examples matching at least two regime/phase/volatility labels.
Selection uses category match and recency, not profit. New records may include
gaps and rejected entries. The packet contains the original context, forecast,
reason, actual midpoint change and compact executable shadows. Full reviews
and summary are stored in the report. A conditional prompt asks the model to
interpret them without hindsight or forced trades. No additional model requests
are made, but extra prompt tokens may increase paid call costs.

This is in-run episodic feedback, not cross-run training or weight updates.
Overlapping shadows are not a portfolio or independent observations. No live
orders, new risk settings, entry gates or decision scheduling changes. The
disabled flag retains the existing system prompt. Both audit scripts accept v11.

Smoke test (no API):
```powershell
.\.venv\Scripts\python.exe scripts\run_trader_replay.py --split-manifest data/processed/AUDJPY/research_partitions/manifest.json --data-role selection --research-memory --post-exit-learning --wait-learning --start-index 4000 --bars 96 --max-api-calls 24 --forecast-horizon 8
```
This known window is a plumbing check, not evidence of profitability. For
subsequent paid comparisons, choose new selection windows in advance and compare
with and without WAIT learning under the same settings. Keep final data out.
