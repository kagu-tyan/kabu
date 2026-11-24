# Dynamic timing (v12)

Opt-in `--dynamic-timing` changes attention, not entry or risk rules. At each
completed M15 bar, a flat trader normally reviews four bars after its last
decision. A ready, contiguous observation can trigger an earlier review:
single-bar move >= max(5 pips, 1.5 previous ATR14), displacement since last
decision >= max(8 pips, 2 previous ATR14), momentum_4 reversal across +/-0.75,
fresh close structure break, or a fresh selected phase change. The ATR excludes
the current candle. All thresholds are provisional, fixed before evaluation,
not optimized or validated signals. Missing continuity disables early alerts.
Holding decisions retain priority and existing risk/budget handling.

Early reviews reset the normal cadence, use the same total decision cap, and
are limited to floor(max_calls/4), six for 24 calls. The final remaining call
cannot be used for an early flat review. This is not a guarantee of coverage
through the entire replay: early and holding reviews may exhaust the total
budget sooner. Budget exhaustion and skipped alerts are reported. No extra
paid calls beyond the existing cap; prompt size may grow. A separate conditional
prompt asks the model to distinguish observed short moves from longer regimes.
The fixed forecast horizon, execution, stop, WAIT and post-exit memory are unchanged.
With the flag off, the original cadence and prompt remain unchanged.

Compare timing policies on prespecified new selection windows, not only the
known smoke window. Forecast metrics on different anchors are not directly
comparable; report common-anchor metrics and coverage separately. No live orders.

Smoke:
```powershell
.\.venv\Scripts\python.exe scripts\run_trader_replay.py --split-manifest data/processed/AUDJPY/research_partitions/manifest.json --data-role selection --research-memory --post-exit-learning --wait-learning --dynamic-timing --start-index 4000 --bars 96 --max-api-calls 24 --forecast-horizon 8
```
