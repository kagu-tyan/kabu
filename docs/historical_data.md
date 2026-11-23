# Historical AUD/JPY data (restartable)

The existing pipeline downloads Dukascopy M1 BID/ASK candles and builds M15 Parquet data.
For multi-year preparation use the monthly orchestrator rather than one giant request.
This branch also enables bounded concurrent day downloads (default 4 workers).

From the repository root in PowerShell:

```powershell
python -m pip install -r requirements.txt
python scripts/prepare_historical_audjpy.py --start 2025-01-01 --end 2025-04-01 --dry-run
python scripts/prepare_historical_audjpy.py --start 2025-01-01 --end 2025-04-01 --workers 4
```

After the short trial, extend the interval:

```powershell
python scripts/prepare_historical_audjpy.py --start 2016-01-01 --end 2026-11-01 --workers 4
```

End date is exclusive. Each completed month is skipped on rerun, provided its quality report contains no failed days. Existing daily raw files are reused. Each month's M15 and feature datasets are stored separately. Failed days block the corresponding month's feature dataset and are listed in `data/processed/AUDJPY/reports/historical_preparation_summary.json`.

**Important limitations:** This is a data acquisition tool, not a trading profitability test. A missing holiday or an incomplete candle within a day may require further validation. The research data splitter automatically chooses the latest datasets; do not run final-holdout evaluations until chronological windows and feature warm-up across month boundaries have been verified. Start with a three-month trial and review the quality reports before requesting ten years. Do not increase workers beyond 8; reduce to 1-2 if the source rate-limits requests.
