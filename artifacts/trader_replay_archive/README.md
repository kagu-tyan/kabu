# Trader Replay Archive

This directory stores compressed AI trader verification results for GitHub-based review.

- `manifest.json` is the main index.
- `replays/YYYYMM/*.json.gz` contains gzip-compressed replay JSON files copied from `research/trader_replays/`.
- `reports/*.json.gz` contains gzip-compressed batch summary JSON files copied from `research/reports/`.

The source `research/` directory remains git-ignored. To refresh this archive after new paper replay batches:

```powershell
.\.venv\Scripts\python.exe scripts\archive_trader_replay_results.py
```

Or run a batch and refresh the archive afterward:

```powershell
.\.venv\Scripts\python.exe scripts\run_paper_batch.py --runs 5 --workers 2 --data-role both --model gpt-6-luna --bars 48 --max-api-calls 20 --max-reflection-calls 0 --max-risk-pips 15 --sample-mode random --archive-results
```

The archive script refuses to copy files containing common secret markers such as API key or authorization fields.
