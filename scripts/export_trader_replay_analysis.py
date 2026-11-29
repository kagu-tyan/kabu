"""Export compact, uncompressed trader replay analysis JSON files.

This keeps the model's original reasoning and learning text while removing
large repeated packet data. It does not run models and does not change trading
logic.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _usage_rows(record: dict) -> list[dict]:
    rows = []
    for index, row in enumerate(record.get("llm_usage") or [], start=1):
        usage = row.get("usage") or {}
        rows.append({
            "api_call_index": index,
            "purpose": row.get("purpose"),
            "model": row.get("model"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        })
    return rows


def _forecast_actuals(record: dict) -> dict[int, dict]:
    actuals = {}
    for row in record.get("forecasts") or []:
        if row.get("status") != "scored":
            continue
        forecast = row.get("forecast") or {}
        actuals[row.get("index")] = {
            "forecast_origin_index": row.get("index"),
            "known_at_origin": row.get("known_at_origin"),
            "horizon_bars": forecast.get("horizon_bars"),
            "forecast": {
                "up": forecast.get("up"),
                "flat": forecast.get("flat"),
                "down": forecast.get("down"),
                "expected_move_pips": forecast.get("expected_move_pips"),
            },
            "actual_pips": row.get("actual_pips"),
            "outcome": row.get("outcome"),
            "absolute_error_pips": row.get("absolute_error_pips"),
            "brier": row.get("brier"),
        }
    return actuals


def _experience_summary(decision: dict) -> dict:
    packet = decision.get("past_trader_experience") or {}
    evidence = packet.get("outcome_evidence") or {}
    nearest = evidence.get("nearest") or []
    return {
        "memory_count": packet.get("memory_count"),
        "similar_count": len(packet.get("similar") or []),
        "winning_playbooks_count": len(packet.get("winning_playbooks") or []),
        "loss_warnings_count": len(packet.get("loss_warnings") or []),
        "outcome_evidence_n": evidence.get("n"),
        "nearest_side_stats": evidence.get("nearest_side_stats"),
        "opportunity_entry_gate": evidence.get("opportunity_entry_gate"),
        "evidence_probe": evidence.get("evidence_probe"),
        "loss_avoidance": evidence.get("loss_avoidance"),
        "nearest_refs": [
            {
                "memory_id": row.get("memory_id"),
                "distance": row.get("distance"),
                "action": row.get("action"),
                "outcome_label": row.get("outcome_label"),
                "outcome": row.get("outcome"),
            }
            for row in nearest[:8]
        ],
    }


def _decision_rows(record: dict) -> list[dict]:
    actuals = _forecast_actuals(record)
    decision_usage = [row for row in _usage_rows(record) if row.get("purpose") == "decision"]
    decisions = []
    decision_index = 0
    for event in record.get("journal") or []:
        if event.get("event") != "decision":
            continue
        decision_index += 1
        usage = decision_usage[decision_index - 1] if decision_index <= len(decision_usage) else None
        forecast = event.get("forecast") or {}
        decisions.append({
            "decision_index": decision_index,
            "api_call": usage,
            "known_at": event.get("known_at"),
            "origin_index": event.get("origin_index"),
            "origin_mid": event.get("origin_mid"),
            "action": event.get("action"),
            "model_action": event.get("model_action"),
            "market_read": event.get("market_read"),
            "reason": event.get("reason"),
            "difference_from_expectation": event.get("difference_from_expectation"),
            "learning_update": event.get("learning_update"),
            "core_application": event.get("core_application"),
            "watch_plan": event.get("watch_plan"),
            "minute_monitor": event.get("minute_monitor"),
            "opportunity_review": event.get("opportunity_review"),
            "plan": event.get("plan"),
            "protective_price": event.get("protective_price"),
            "updated_expectation": event.get("updated_expectation"),
            "forecast": {
                "horizon_bars": forecast.get("horizon_bars"),
                "up": forecast.get("up"),
                "flat": forecast.get("flat"),
                "down": forecast.get("down"),
                "expected_move_pips": forecast.get("expected_move_pips"),
            },
            "actual_forecast_result": actuals.get(event.get("origin_index")),
            "forecast_feedback_required_review": (event.get("forecast_feedback") or {}).get("required_review"),
            "observed_context": event.get("observed_context"),
            "experience_summary": _experience_summary(event),
            "guards": {
                "experience_loss_guard": event.get("experience_loss_guard"),
                "winning_playbook_gate": event.get("winning_playbook_gate"),
                "parent_context_guard": event.get("parent_context_guard"),
                "opportunity_probe_guard": event.get("opportunity_probe_guard"),
            },
        })
    return decisions


def _trade_rows(record: dict) -> list[dict]:
    rows = []
    for trade in record.get("trades") or []:
        reflection = trade.get("reflection") or {}
        original = trade.get("original_decision") or {}
        rows.append({
            "side": "BUY" if trade.get("side") == 1 else "SELL" if trade.get("side") == -1 else "UNKNOWN",
            "entry_index": trade.get("entry_index"),
            "exit_index": trade.get("exit_index"),
            "entry_bar": trade.get("entry_bar"),
            "exit_bar": trade.get("exit_bar"),
            "entry_price": trade.get("entry_price"),
            "exit_price": trade.get("exit_price"),
            "exit_reason": trade.get("exit_reason"),
            "pnl_yen": trade.get("pnl_yen"),
            "pnl_pips": _number(trade.get("pnl_yen")) / record.get("config", {}).get("units", 1) / 0.01
            if _number(trade.get("pnl_yen")) is not None else None,
            "bars_held": trade.get("bars_held"),
            "best_completed_close_pips": reflection.get("best_completed_close_pips"),
            "worst_completed_close_pips": reflection.get("worst_completed_close_pips"),
            "original_decision": {
                "known_at": original.get("known_at"),
                "origin_index": original.get("origin_index"),
                "action": original.get("action"),
                "model_action": original.get("model_action"),
                "market_read": original.get("market_read"),
                "reason": original.get("reason"),
                "learning_update": original.get("learning_update"),
                "plan": original.get("plan"),
                "watch_plan": original.get("watch_plan"),
                "minute_monitor": original.get("minute_monitor"),
            },
            "self_review": trade.get("self_review"),
        })
    return rows


def _post_exit_reviews(record: dict) -> list[dict]:
    reviews = []
    for row in record.get("post_exit_reviews") or []:
        reviews.append({
            "policy": row.get("policy"),
            "known_at": row.get("known_at"),
            "entry_index": row.get("entry_index"),
            "exit_index": row.get("exit_index"),
            "side": "BUY" if row.get("side") == 1 else "SELL" if row.get("side") == -1 else row.get("side"),
            "exit_reason": row.get("exit_reason"),
            "status": row.get("status"),
            "actual_exit_pips": row.get("actual_exit_pips"),
            "entry_price": row.get("entry_price"),
            "exit_price": row.get("exit_price"),
            "initial_stop": row.get("initial_stop"),
            "final_stop": row.get("final_stop"),
            "stop_changes": row.get("stop_changes"),
            "original_thesis": row.get("original_thesis"),
            "original_forecast": row.get("original_forecast"),
            "original_horizon_actual_midpoint_pips": row.get("original_horizon_actual_midpoint_pips"),
            "original_horizon_signed_direction_pips": row.get("original_horizon_signed_direction_pips"),
            "post_exit_windows": row.get("post_exit_windows"),
            "initial_stop_shadow": row.get("initial_stop_shadow"),
            "entry_context": row.get("entry_context"),
        })
    return reviews


def summarize_replay(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    usage = _usage_rows(record)
    metrics = record.get("metrics") or {}
    return {
        "file": path.name,
        "policy": record.get("policy"),
        "model_settings": record.get("model_settings"),
        "config": record.get("config"),
        "account_settings": record.get("account_settings"),
        "active_opportunity": record.get("active_opportunity"),
        "evidence_probe_trading": record.get("evidence_probe_trading"),
        "winning_playbook_only": record.get("winning_playbook_only"),
        "experience_bank": record.get("experience_bank"),
        "core_memory": record.get("core_memory"),
        "metrics": metrics,
        "calls": record.get("calls"),
        "stopped": record.get("stopped"),
        "processed_through_bar": record.get("processed_through_bar"),
        "processed_through_known_at": record.get("processed_through_known_at"),
        "execution_interval_minutes": record.get("execution_interval_minutes", 15),
        "minute_monitor": record.get("minute_monitor"),
        "llm_usage_summary": {
            "api_calls": len(usage),
            "prompt_tokens": sum(row.get("prompt_tokens") or 0 for row in usage),
            "completion_tokens": sum(row.get("completion_tokens") or 0 for row in usage),
            "total_tokens": sum(row.get("total_tokens") or 0 for row in usage),
        },
        "api_calls": usage,
        "decisions": _decision_rows(record),
        "trades": _trade_rows(record),
        "post_exit_reviews": _post_exit_reviews(record),
    }


def export_latest(input_dir: Path, output_dir: Path, *, limit: int) -> Path:
    paths = sorted(input_dir.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    generated_at = datetime.now(timezone.utc).isoformat()
    source_dir = input_dir.relative_to(ROOT).as_posix() if input_dir.is_relative_to(ROOT) else str(input_dir)
    files = []
    for source_path in paths:
        run = summarize_replay(source_path)
        analysis_path = runs_dir / f"{source_path.stem}.analysis.json"
        analysis_path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        files.append({
            "source_file": source_path.name,
            "analysis_file": analysis_path.relative_to(output_dir).as_posix(),
            "bytes": analysis_path.stat().st_size,
            "metrics": run.get("metrics"),
            "calls": run.get("calls"),
            "trades": len(run.get("trades") or []),
            "decisions": len(run.get("decisions") or []),
            "api_calls": len(run.get("api_calls") or []),
        })

    manifest = {
        "generated_at": generated_at,
        "source_dir": source_dir,
        "limit": limit,
        "format": "one_file_per_replay",
        "files": files,
    }
    path = output_dir / f"latest_{limit}_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "research" / "trader_replays")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "trader_replay_analysis")
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("limit must be positive")
    path = export_latest(args.input_dir, args.output_dir, limit=args.limit)
    print(json.dumps({"saved": path.relative_to(ROOT).as_posix()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
