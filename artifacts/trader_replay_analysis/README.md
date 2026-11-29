# Trader Replay Analysis Artifacts

This directory contains non-compressed JSON summaries for reviewing recent
`trader_replay` runs through GitHub.

`latest_6.json` is generated from the newest replay JSON files under
`research/trader_replays`. It keeps the AI decision text and learning updates,
but omits large repeated market packet data.

Refresh manually:

```powershell
.\.venv\Scripts\python.exe scripts\export_trader_replay_analysis.py --limit 6
```

When `scripts/run_paper_batch.py` is run with `--archive-results`, this analysis
artifact is refreshed after the compressed archive is updated.

