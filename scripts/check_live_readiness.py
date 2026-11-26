"""Check whether paper/replay evidence is strong enough for live-money review.

This script is intentionally conservative. It never places orders and it never
marks the system as live-ready unless the saved paper/replay evidence clears
every configured gate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _number(value: object, default: float = 0.0) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _model(record: dict) -> str:
    settings = record.get("model_settings") or {}
    used = sorted({item.get("model") for item in record.get("llm_usage", []) if item.get("model")})
    return used[0] if len(used) == 1 else settings.get("requested_model") or "unknown"


def _load_records(input_dir: Path) -> list[tuple[Path, dict]]:
    records = []
    for path in sorted(input_dir.glob("*.json")):
        try:
            records.append((path, json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError, TypeError):
            continue
    return records


def _trade_months(records: list[tuple[Path, dict]]) -> dict[str, float]:
    months: dict[str, float] = {}
    for _, record in records:
        for trade in record.get("trades") or []:
            exit_bar = trade.get("exit_bar") or trade.get("entry_bar")
            month = exit_bar[:7] if isinstance(exit_bar, str) and len(exit_bar) >= 7 else "unknown"
            months[month] = months.get(month, 0.0) + _number(trade.get("pnl_yen"))
    return dict(sorted(months.items()))


def _latest_processed_bar(records: list[tuple[Path, dict]]) -> str | None:
    bars = [record.get("processed_through_bar") for _, record in records if record.get("processed_through_bar")]
    return max(bars) if bars else None


def summarize(records: list[tuple[Path, dict]]) -> dict:
    months = _trade_months(records)
    decision_errors = 0
    stopped_runs = 0
    entry_rejections = Counter()
    data_roles = Counter()
    models = Counter()
    total_tokens = 0
    for _, record in records:
        data_roles[str(record.get("data_role", "unknown"))] += 1
        models[_model(record)] += 1
        stopped_runs += int(bool(record.get("stopped")))
        for event in record.get("journal") or []:
            if event.get("event") == "decision_error":
                decision_errors += 1
            if event.get("event") == "entry_rejected":
                entry_rejections[str(event.get("reason", "unknown"))] += 1
        for usage in record.get("llm_usage") or []:
            data = usage.get("usage") or {}
            total_tokens += int(_number(data.get("total_tokens"), _number(data.get("prompt_tokens")) + _number(data.get("completion_tokens"))))
    pnls = [_number((record.get("metrics") or {}).get("pnl_yen")) for _, record in records]
    drawdowns = [_number((record.get("metrics") or {}).get("max_close_drawdown_yen")) for _, record in records]
    trades = [int(_number((record.get("metrics") or {}).get("trades"))) for _, record in records]
    scored = [int(_number((record.get("metrics") or {}).get("scored_forecasts"))) for _, record in records]
    return {
        "runs": len(records),
        "trades": sum(trades),
        "pnl_yen": sum(pnls),
        "worst_run_pnl_yen": min(pnls) if pnls else 0.0,
        "worst_close_drawdown_yen": min(drawdowns) if drawdowns else 0.0,
        "scored_forecasts": sum(scored),
        "months": months,
        "positive_month_rate": (sum(pnl > 0 for pnl in months.values()) / len(months)) if months else None,
        "worst_month_pnl_yen": min(months.values()) if months else None,
        "negative_months": [month for month, pnl in months.items() if pnl <= 0],
        "decision_errors": decision_errors,
        "stopped_runs": stopped_runs,
        "entry_rejections": dict(sorted(entry_rejections.items())),
        "data_roles": dict(sorted(data_roles.items())),
        "models": dict(sorted(models.items())),
        "latest_processed_bar": _latest_processed_bar(records),
        "total_tokens": total_tokens,
    }


def evaluate(summary: dict, args: argparse.Namespace) -> dict:
    checks = [
        ("min_runs", summary["runs"] >= args.min_runs,
         f"runs {summary['runs']} / required {args.min_runs}"),
        ("min_trades", summary["trades"] >= args.min_trades,
         f"trades {summary['trades']} / required {args.min_trades}"),
        ("min_scored_forecasts", summary["scored_forecasts"] >= args.min_scored_forecasts,
         f"scored forecasts {summary['scored_forecasts']} / required {args.min_scored_forecasts}"),
        ("positive_total_pnl", summary["pnl_yen"] > args.min_total_pnl_yen,
         f"pnl {summary['pnl_yen']:.0f} yen / required > {args.min_total_pnl_yen:.0f} yen"),
        ("monthly_stability", bool(summary["months"]) and not summary["negative_months"],
         f"negative or zero months: {summary['negative_months']}"),
        ("drawdown_limit", abs(summary["worst_close_drawdown_yen"]) <= args.max_drawdown_yen,
         f"worst close drawdown {summary['worst_close_drawdown_yen']:.0f} yen / limit -{args.max_drawdown_yen:.0f} yen"),
        ("no_decision_errors", summary["decision_errors"] == 0,
         f"decision errors {summary['decision_errors']}"),
        ("no_stopped_runs", summary["stopped_runs"] == 0,
         f"stopped runs {summary['stopped_runs']}"),
        ("selection_evidence_present", summary["data_roles"].get("selection", 0) >= args.min_selection_runs,
         f"selection runs {summary['data_roles'].get('selection', 0)} / required {args.min_selection_runs}"),
    ]
    failed = [{"name": name, "detail": detail} for name, ok, detail in checks if not ok]
    passed = not failed
    return {
        "passed": passed,
        "verdict": "LIVE_REVIEW_ELIGIBLE" if passed else "LIVE_REVIEW_BLOCKED",
        "checks": [{"name": name, "passed": ok, "detail": detail} for name, ok, detail in checks],
        "failed_checks": failed,
        "rules": {
            "min_runs": args.min_runs,
            "min_selection_runs": args.min_selection_runs,
            "min_trades": args.min_trades,
            "min_scored_forecasts": args.min_scored_forecasts,
            "min_total_pnl_yen": args.min_total_pnl_yen,
            "max_drawdown_yen": args.max_drawdown_yen,
        },
        "live_money_policy": (
            "Even if this passes, broker automation remains disabled. Start only with human-reviewed, "
            "minimum-size paper-to-manual transition rules."
        ),
    }


def write_markdown(report: dict, path: Path) -> None:
    summary = report["summary"]
    verdict = report["readiness"]["verdict"]
    lines = [
        "# kabu Live Readiness Report",
        "",
        f"- Verdict: `{verdict}`",
        f"- Created: `{report['created_at']}`",
        f"- Policy: {report['readiness']['live_money_policy']}",
        "",
        "## Evidence Summary",
        f"- Runs: `{summary['runs']}`",
        f"- Selection runs: `{summary['data_roles'].get('selection', 0)}`",
        f"- Trades: `{summary['trades']}`",
        f"- Total PnL: `{summary['pnl_yen']:.0f}円`",
        f"- Worst run PnL: `{summary['worst_run_pnl_yen']:.0f}円`",
        f"- Worst close DD: `{summary['worst_close_drawdown_yen']:.0f}円`",
        f"- Positive month rate: `{summary['positive_month_rate']}`",
        f"- Negative months: `{summary['negative_months']}`",
        f"- Decision errors: `{summary['decision_errors']}`",
        "",
        "## Checks",
    ]
    for check in report["readiness"]["checks"]:
        mark = "PASS" if check["passed"] else "FAIL"
        lines.append(f"- `{mark}` {check['name']}: {check['detail']}")
    lines.extend(["", "## Months"])
    for month, pnl in summary["months"].items():
        lines.append(f"- `{month}`: `{pnl:.0f}円`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "research" / "trader_replays")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research" / "paper_trades")
    parser.add_argument("--min-runs", type=int, default=30)
    parser.add_argument("--min-selection-runs", type=int, default=10)
    parser.add_argument("--min-trades", type=int, default=50)
    parser.add_argument("--min-scored-forecasts", type=int, default=300)
    parser.add_argument("--min-total-pnl-yen", type=float, default=0.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10_000.0)
    args = parser.parse_args()
    if args.min_runs <= 0 or args.min_selection_runs < 0 or args.min_trades <= 0:
        parser.error("Run and trade requirements must be positive")
    if args.min_scored_forecasts <= 0 or args.max_drawdown_yen <= 0:
        parser.error("Forecast and drawdown requirements must be positive")

    records = _load_records(args.input_dir)
    summary = summarize(records)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(args.input_dir),
        "summary": summary,
        "readiness": evaluate(summary, args),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.output_dir / f"live_readiness_{stamp}.json"
    md_path = args.output_dir / f"live_readiness_{stamp}.md"
    latest_json = args.output_dir / "latest_live_readiness.json"
    latest_md = args.output_dir / "latest_live_readiness.md"
    text = json.dumps(report, ensure_ascii=False, indent=2)
    json_path.write_text(text, encoding="utf-8")
    latest_json.write_text(text, encoding="utf-8")
    write_markdown(report, md_path)
    write_markdown(report, latest_md)
    print(json.dumps({
        "verdict": report["readiness"]["verdict"],
        "runs": summary["runs"],
        "selection_runs": summary["data_roles"].get("selection", 0),
        "trades": summary["trades"],
        "pnl_yen": summary["pnl_yen"],
        "negative_months": summary["negative_months"],
        "failed_checks": [item["name"] for item in report["readiness"]["failed_checks"]],
    }, ensure_ascii=False, indent=2))
    print(f"Saved: {latest_md}")
    return 0 if report["readiness"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
