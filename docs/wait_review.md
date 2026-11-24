# WAIT audit (wait_review_v1)

Offline research diagnostic, not a trading policy. Run from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\audit_wait.py --split-manifest data/processed/AUDJPY/research_partitions/manifest.json --report research/trader_replays/20261124T151312493066Z.json
```

The audit checks report data hashes and origin timestamps, reads research/selection only, and limits observations to the original replay's completed candles. It evaluates every WAIT (including pending or rejected observations), without selecting successful cases. Each BUY and SELL shadow enters at the next open, uses the configured risk ceiling (15 pips in the referenced report), spread/gap checks, adverse slippage, first hard stop with adverse opening fill, and exits at the original forecast horizon or max hold, whichever comes first. No result is exposed before the original horizon matures. A discontinuity anywhere in that window is excluded rather than inventing prices. Terminal-without-stop PnL is diagnostic only.

The two sides are independent hypothetical trades; no account-level drawdown, competing positions, decision budget, discretionary stop changes, or transaction charges beyond modeled spread/slippage are simulated. Do not sum hindsight winners into strategy PnL. Overlapping observations are not independent. A profitable shadow is not proof that WAIT was mistaken; it is a candidate for investigation, as are avoided losses. This audit does not change replay behavior or send new memory to the model. A future opt-in causal memory integration should be tested separately.
