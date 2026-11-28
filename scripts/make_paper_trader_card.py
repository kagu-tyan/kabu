"""Create a human-readable paper-trader card from the latest replay.

The card is an operations summary only. It never places broker orders and it
does not turn a simulated replay into live-trading approval.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def _latest_json(input_dir: Path) -> Path:
    files = sorted(input_dir.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"No replay JSON files found in {input_dir}")
    return files[0]


def _fmt_yen(value: object) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:,.0f}円"
    return "n/a"


def _fmt_pips(value: object) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.2f} pips"
    return "n/a"


def _fmt_price(value: object) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.3f}"
    return "n/a"


def _decision_side(decision: dict) -> str:
    action = decision.get("action", "UNKNOWN")
    override = decision.get("evidence_probe_override")
    if isinstance(override, dict):
        model_action = override.get("model_action", decision.get("model_action", "WAIT"))
        return f"{action} (model={model_action}, evidence_probe)"
    return str(action)


def _last_decision(journal: list[dict]) -> dict | None:
    decisions = [event for event in journal if event.get("event") == "decision"]
    return decisions[-1] if decisions else None


def _decision_counts(journal: list[dict]) -> dict[str, int]:
    actions = Counter()
    for event in journal:
        if event.get("event") == "decision":
            actions[str(event.get("action", "UNKNOWN"))] += 1
    return dict(sorted(actions.items()))


def _entry_rejections(journal: list[dict]) -> dict[str, int]:
    reasons = Counter()
    for event in journal:
        if event.get("event") == "entry_rejected":
            reasons[str(event.get("reason", "unknown"))] += 1
    return dict(sorted(reasons.items()))


def _latest_trade_summary(trades: list[dict], units: int | float | None) -> dict | None:
    if not trades:
        return None
    trade = trades[-1]
    side = "BUY" if trade.get("side") == 1 else "SELL" if trade.get("side") == -1 else "UNKNOWN"
    pnl = trade.get("pnl_yen")
    return {
        "side": side,
        "entry_bar": trade.get("entry_bar"),
        "exit_bar": trade.get("exit_bar"),
        "entry_price": trade.get("entry_price"),
        "exit_price": trade.get("exit_price"),
        "exit_reason": trade.get("exit_reason"),
        "pnl_yen": pnl,
        "realized_pips": ((pnl or 0) / units / 0.01)
        if isinstance(pnl, (int, float)) and isinstance(units, (int, float)) and units
        else None,
    }


def build_card(record: dict, source_path: Path) -> dict:
    journal = record.get("journal") or []
    trades = record.get("trades") or []
    metrics = record.get("metrics") or {}
    config = record.get("config") or {}
    account = record.get("account_settings") or {}
    units = account.get("units") or config.get("units")
    latest = _last_decision(journal)
    usage = record.get("llm_usage") or []
    prompt_tokens = sum((item.get("usage") or {}).get("prompt_tokens", 0) for item in usage)
    completion_tokens = sum((item.get("usage") or {}).get("completion_tokens", 0) for item in usage)
    final_cash = (account.get("initial_cash") or config.get("initial_cash") or 0) + (metrics.get("pnl_yen") or 0)

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_file": str(source_path),
        "mode": "paper_replay_only",
        "warning": "Simulated paper/research result only. No broker order was sent and this is not real-money approval.",
        "data_role": record.get("data_role"),
        "processed_through_bar": record.get("processed_through_bar"),
        "account": {
            "initial_cash_yen": account.get("initial_cash") or config.get("initial_cash"),
            "final_cash_yen": final_cash,
            "units": units,
            "max_drawdown_yen": account.get("max_drawdown_yen") or config.get("max_drawdown_yen"),
            "max_risk_pips": account.get("max_risk_pips") or config.get("max_risk_pips"),
        },
        "metrics": {
            "pnl_yen": metrics.get("pnl_yen"),
            "trades": metrics.get("trades"),
            "max_close_drawdown_yen": metrics.get("max_close_drawdown_yen"),
            "scored_forecasts": metrics.get("scored_forecasts"),
            "mean_brier": metrics.get("mean_brier"),
            "mean_absolute_error_pips": metrics.get("mean_absolute_error_pips"),
        },
        "latest_decision": None if latest is None else {
            "known_at": latest.get("known_at"),
            "action": _decision_side(latest),
            "price_mid": latest.get("origin_mid"),
            "market_read": latest.get("market_read"),
            "reason": latest.get("reason"),
            "forecast": latest.get("forecast"),
            "context": latest.get("observed_context"),
            "risk_pips": (latest.get("plan") or {}).get("risk_pips"),
            "thesis": (latest.get("plan") or {}).get("thesis"),
            "invalidation": (latest.get("plan") or {}).get("invalidation"),
            "opportunity_review": latest.get("opportunity_review"),
        },
        "latest_closed_trade": _latest_trade_summary(trades, units),
        "operations_health": {
            "stopped": record.get("stopped"),
            "decision_calls": record.get("calls"),
            "reflection_calls": record.get("reflection_calls"),
            "completed_self_reviews": record.get("completed_self_reviews"),
            "decision_counts": _decision_counts(journal),
            "entry_rejections": _entry_rejections(journal),
            "decision_errors": sum(1 for event in journal if event.get("event") == "decision_error"),
            "evidence_probe_overrides": sum(
                1 for event in journal
                if event.get("event") == "decision" and isinstance(event.get("evidence_probe_override"), dict)
            ),
            "llm_calls": len(usage),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def write_markdown(card: dict, path: Path) -> None:
    latest = card["latest_decision"] or {}
    metrics = card["metrics"]
    health = card["operations_health"]
    trade = card["latest_closed_trade"] or {}
    lines = [
        "# kabu Paper Trader Card",
        "",
        f"- Mode: `{card['mode']}`",
        f"- Data role: `{card.get('data_role')}`",
        f"- Processed through: `{card.get('processed_through_bar')}`",
        f"- Warning: {card['warning']}",
        "",
        "## Account / Result",
        f"- Units: `{card['account'].get('units')}`",
        f"- PnL: `{_fmt_yen(metrics.get('pnl_yen'))}`",
        f"- Final cash: `{_fmt_yen(card['account'].get('final_cash_yen'))}`",
        f"- Max close DD: `{_fmt_yen(metrics.get('max_close_drawdown_yen'))}`",
        f"- Trades: `{metrics.get('trades')}`",
        "",
        "## Latest Decision",
        f"- Known at: `{latest.get('known_at', 'n/a')}`",
        f"- Action: `{latest.get('action', 'n/a')}`",
        f"- Price mid: `{_fmt_price(latest.get('price_mid'))}`",
        f"- Forecast: `{latest.get('forecast')}`",
        f"- Risk: `{_fmt_pips(latest.get('risk_pips'))}`",
        f"- Market read: {latest.get('market_read', 'n/a')}",
        f"- Reason: {latest.get('reason', 'n/a')}",
        f"- Thesis: {latest.get('thesis', 'n/a')}",
        f"- Invalidation: {latest.get('invalidation', 'n/a')}",
        "",
        "## Latest Closed Trade",
        f"- Side: `{trade.get('side', 'n/a')}`",
        f"- Entry: `{trade.get('entry_bar', 'n/a')}`",
        f"- Entry price: `{_fmt_price(trade.get('entry_price'))}`",
        f"- Exit: `{trade.get('exit_bar', 'n/a')}`",
        f"- Exit price: `{_fmt_price(trade.get('exit_price'))}`",
        f"- Exit reason: `{trade.get('exit_reason', 'n/a')}`",
        f"- Realized: `{_fmt_pips(trade.get('realized_pips'))}`",
        f"- PnL: `{_fmt_yen(trade.get('pnl_yen'))}`",
        "",
        "## Health",
        f"- Stopped: `{health.get('stopped')}`",
        f"- Decision calls: `{health.get('decision_calls')}`",
        f"- Decision counts: `{health.get('decision_counts')}`",
        f"- Entry rejections: `{health.get('entry_rejections')}`",
        f"- Decision errors: `{health.get('decision_errors')}`",
        f"- Evidence probe overrides: `{health.get('evidence_probe_overrides')}`",
        f"- Tokens: `{health.get('total_tokens')}`",
        "",
        f"Source: `{card['source_file']}`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Replay JSON. Defaults to latest research/trader_replays/*.json.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "research" / "trader_replays")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research" / "paper_trades")
    args = parser.parse_args()

    source = args.input or _latest_json(args.input_dir)
    record = json.loads(source.read_text(encoding="utf-8"))
    card = build_card(record, source)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.output_dir / f"paper_trader_card_{stamp}.json"
    md_path = args.output_dir / f"paper_trader_card_{stamp}.md"
    latest_json = args.output_dir / "latest_paper_trader_card.json"
    latest_md = args.output_dir / "latest_paper_trader_card.md"
    json_text = json.dumps(card, ensure_ascii=False, indent=2)
    json_path.write_text(json_text, encoding="utf-8")
    latest_json.write_text(json_text, encoding="utf-8")
    write_markdown(card, md_path)
    write_markdown(card, latest_md)
    print(f"Paper trader card: {latest_md}")
    print(f"Paper trader card JSON: {latest_json}")
    print(json.dumps({
        "pnl_yen": card["metrics"]["pnl_yen"],
        "latest_action": (card["latest_decision"] or {}).get("action"),
        "trades": card["metrics"]["trades"],
        "stopped": card["operations_health"]["stopped"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
