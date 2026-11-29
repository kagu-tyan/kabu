"""Archive trader replay JSON results for GitHub review.

The live research directory is intentionally git-ignored. This script copies
replay/report JSON files into a compact, deterministic artifact directory as
gzip files, then writes a manifest with checksums and lightweight summaries.
It does not run models and does not change trading logic.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from summarize_trader_replays import aggregate, summarize_file  # noqa: E402


SECRET_MARKERS = (
    "api_key", "apikey", "authorization", "bearer ", "openai_api_key",
    "llm_api_key", "password", "secret_key", "access_token", "refresh_token",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contains_secret_marker(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return True
    return any(marker in text for marker in SECRET_MARKERS)


def _gzip_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as source, dst.open("wb") as raw_target:
        target = gzip.GzipFile(filename="", mode="wb", fileobj=raw_target, compresslevel=9, mtime=0)
        with target:
            shutil.copyfileobj(source, target)


def _safe_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _report_summary(path: Path) -> dict:
    data = _safe_json(path)
    aggregate_row = data.get("aggregate") if isinstance(data, dict) else None
    runs = data.get("runs") if isinstance(data, dict) else None
    return {
        "file": path.name,
        "aggregate": aggregate_row if isinstance(aggregate_row, dict) else None,
        "runs": len(runs) if isinstance(runs, list) else None,
    }


def _archive_one(src: Path, dst_root: Path, kind: str, rel_dir: Path, *, scale: float, base_units: int = 1000) -> dict:
    if _contains_secret_marker(src):
        raise ValueError(f"Refusing to archive possible secret-bearing file: {src}")
    dst = dst_root / rel_dir / f"{src.name}.gz"
    _gzip_copy(src, dst)
    row = {
        "kind": kind,
        "source_path": src.relative_to(ROOT).as_posix(),
        "archive_path": dst.relative_to(ROOT).as_posix(),
        "size_bytes": src.stat().st_size,
        "compressed_size_bytes": dst.stat().st_size,
        "sha256": _sha256(src),
        "compressed_sha256": _sha256(dst),
    }
    if kind == "replay":
        try:
            row["summary"] = summarize_file(src, scale=scale, base_units=base_units)
        except (OSError, ValueError, TypeError, KeyError):
            row["summary"] = None
    elif kind == "report":
        row["summary"] = _report_summary(src)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path, default=ROOT / "research" / "trader_replays")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "research" / "reports")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "trader_replay_archive")
    parser.add_argument("--target-units", type=int, default=10000)
    parser.add_argument("--base-units", type=int, default=1000)
    args = parser.parse_args()
    if args.base_units <= 0 or args.target_units <= 0:
        parser.error("Units must be positive")
    scale = args.target_units / args.base_units
    replay_paths = sorted(args.replay_dir.glob("*.json"))
    report_paths = sorted(args.report_dir.glob("trader_replay_summary_*.json"))
    files = []
    for path in replay_paths:
        month = path.stem[:6] if len(path.stem) >= 6 else "unknown"
        files.append(_archive_one(path, args.output_dir, "replay", Path("replays") / month, scale=scale, base_units=args.base_units))
    for path in report_paths:
        files.append(_archive_one(path, args.output_dir, "report", Path("reports"), scale=scale, base_units=args.base_units))
    replay_summaries = [
        row["summary"] for row in files
        if row["kind"] == "replay" and isinstance(row.get("summary"), dict)
    ]
    manifest = {
        "archive_policy": "gzip-compressed research/trader_replays and replay summary JSON for GitHub analysis",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scale": {"base_units": args.base_units, "target_units": args.target_units},
        "source": {
            "replay_dir": args.replay_dir.relative_to(ROOT).as_posix(),
            "report_dir": args.report_dir.relative_to(ROOT).as_posix(),
        },
        "counts": {
            "replays": len(replay_paths),
            "reports": len(report_paths),
            "files": len(files),
        },
        "aggregate": aggregate(replay_summaries),
        "files": files,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output_dir": args.output_dir.relative_to(ROOT).as_posix(),
        "replays": len(replay_paths),
        "reports": len(report_paths),
        "compressed_mb": round(sum(row["compressed_size_bytes"] for row in files) / 1024 / 1024, 2),
        "manifest": manifest_path.relative_to(ROOT).as_posix(),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
