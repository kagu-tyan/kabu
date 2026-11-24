# Context-first AUD/JPY research

This is an offline research system, not an approved trading system.

## Contract

1. Use only completed M15 candles and causal features. Market context is recomputed from candles, joined by exact timestamp, and required for new autonomous strategies. Unknown context or conflicting directions means WAIT.
2. Regime, phase and momentum thresholds are provisional hypotheses, not market truth. Candle pressure is a proxy, not centralized FX order flow. Long windows count observed bars, not calendar time.
3. The AI proposes an explicit context condition, a distinct entry condition and a spread filter. Keep rules simple. Research also records a comparison with explicit context filters removed; generated features may still contain context.
4. Training-only outcome summaries use midpoint changes over eight contiguous M15 bars. They are descriptive frequencies with dependent observations, not executable returns or calibrated probabilities.
5. New research partitions do not contain future labels. ML datasets are separate. Monthly source files are combined before indicators are calculated, independently per partition. This avoids monthly warmup loss and labels spanning split boundaries.
6. Selection is development data; do not repeatedly inspect final results and retune. No period previously used for human or automatic research is an untouched holdout.
7. No live orders. Existing legacy decision/ML tools remain experimental and are not automatically promoted to the context-first path.

## Local workflow (PowerShell, after all monthly downloads are repaired)

```powershell
git pull
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/build_research_partitions.py
.\.venv\Scripts\python.exe scripts/run_autonomous_research_loop.py --split-manifest data/processed/AUDJPY/research_partitions/manifest.json --use-template-proposal
```

The smoke test uses no API and writes to a separate directory. It is not research evidence.
Default dates are 2023–2024 research, Jan–Jun 2025 selection, Jul–Dec 2025 final candidate.
Choose a genuinely unseen final period if earlier experiments used that period. The builder
never modifies downloaded raw data or monthly files, refuses incomplete quality reports,
and refuses to overwrite a partition directory. Weekday gaps require review; UTC weekend
exclusion in the source is a known limitation and is not a full FX market calendar.

After successful checks, run a small, cost-limited experiment:

```powershell
.\.venv\Scripts\python.exe scripts/run_autonomous_research_loop.py --split-manifest data/processed/AUDJPY/research_partitions/manifest.json --iterations 3 --max-api-calls 3 --max-estimated-cost-usd 0.25
```

Cost is an estimate, not a provider-enforced spending limit. Research results are provisional;
evaluate cost stress, trade support, contiguous time windows, drawdown, and unseen periods
before considering paper trading. Historical backtesting does not prove future profitability.


Final evaluation of a new candidate requires a completed non-template record, a passed
selection gate, frozen configuration and unchanged final partition hashes. Previously
evaluated overlapping periods are rejected even for a different strategy ID. Forced
re-evaluation is explicitly recorded and is not an untouched holdout result.

The context baseline uses a horizon-normalized directional movement score and retains
broad direction during a medium-horizon pause; opposite medium and long directions
become a transition candidate. Thresholds require empirical validation.

Invalid LLM proposals are rejected and retried with validator feedback within the existing API, error, runtime and estimated-cost limits. --iterations counts completed evaluations; --max-api-calls counts requests, including rejected proposals. Identical executable rules are rejected even if generated feature names change, but meaningful features can be reused in distinct hypotheses. For a three-evaluation trial, allow up to six calls. Evaluation/infrastructure failures stop for inspection rather than silently retrying.

## Context-indexed research memory

The loop now chooses an eligible research-only regime/phase pair before asking the LLM for a strategy. The automatic scheduler prefers fewer exact-context experiments and then higher descriptive observation support; it does not select contexts by future return or validation PnL. Optional `--research-regime up --research-phase weakening` pins a research topic. Every proposed rule must assert that regime and phase. This is historical research, not a live market feed.

All completed research records are searched using their executable context conditions, with exact matches ranked above broader or analogous contexts. Up to eight relevant results are included, with a related observed loss retained where available, no unrelated filler. Trade count and nonzero PnL months are support proxies only. Older records matching paths and run settings remain available with a legacy identity warning; new ones also store research hashes. Selection, final, errors and template records are excluded from the memory packet. The selected context and memory IDs are printed and saved for audit. The scheduler chooses an unexplored context when possible; it does not yet extract causal market laws or train model weights. A live decision system can later use the same retrieval function with an independently computed causal context.
