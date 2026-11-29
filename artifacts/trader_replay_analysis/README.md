# Trader Replay Analysis Artifacts

This directory contains non-compressed JSON summaries for reviewing recent
`trader_replay` runs through GitHub.

`latest_6_manifest.json` lists the newest replay analysis files generated from
`research/trader_replays`.

Each replay is written as one non-compressed JSON file under `runs/`. The files
keep the AI decision text, market reads, and learning updates, but omit large
repeated market packet data.

Refresh manually:

```powershell
.\.venv\Scripts\python.exe scripts\export_trader_replay_analysis.py --limit 6
```

When `scripts/run_paper_batch.py` is run with `--archive-results`, this analysis
artifact is refreshed after the compressed archive is updated.

