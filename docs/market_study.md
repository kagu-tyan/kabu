# Market behavior study v1

Offline, research-only. Run from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\run_market_study.py --split-manifest data/processed/AUDJPY/research_partitions/manifest.json
```

No API calls. The manifest validates all partition hashes, but only research candles are read for analysis. The predeclared study uses three nested comparisons: close below the prior 16-bar low versus no such break in range/mixed states; momentum_4 <= -2 ATR versus weaker momentum among breaks; rebound_atr <= 0.5 versus larger rebound among strong breaks. The last feature is distance from the 96-bar low normalized by ATR, not a direct measure of future rebound. Thresholds are hypotheses chosen before running this study, informed by the already inspected replay, not optimized or validated. The 16-bar low is a proxy for support, not a guaranteed range boundary.

Evaluate 4/8/16 M15-bar midpoint returns, direction frequencies (5-pip threshold), and favorable/adverse path excursions. A fixed index grid with stride horizon+1 reduces overlapping paths but does not make observations independent and can miss events. Require 96 contiguous past candles and complete future path; discard paths crossing the fixed 2024-01-01 decision/outcome availability split. Compare earlier and later research periods separately. Controls are disjoint within each comparison and matched by month, regime, volatility class and six-hour UTC session. Weight control means by matched event counts. Report unmatched events, support and monthly differences; fewer than 20 matched events or four matched months is marked limited. These are heuristic support checks, not significance or causal inference. Even a consistent difference is not an out-of-sample trading edge. Both periods have been designated research data.

A secondary unmatched short proxy uses next-open bid, horizon-close ask, 0.2 pip slippage per side, entry spread <=3 pips and entry gap <=5 pips. It has no stops, commissions, swaps, margin or portfolio constraints; it is not a strategy result. Report its sample count separately. No automatic trade rules or memory promotion, no changes to trader replay. The report is saved under research/market_studies. Next steps: inspect support, predeclare further hypotheses, use a chronological evidence cutoff before any replay retrieval, and independently evaluate trading decisions and unseen data.
