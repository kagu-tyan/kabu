"""Live paper monitor for watching AUD/JPY beside TradingView.

This is a no-order, paper-only monitor. It updates the latest AUD/JPY data,
emits a BUY/SELL/WAIT signal card, appends a history log, then waits until the
next completed M15 candle. It never touches a broker.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

OUT_DIR = ROOT / "research" / "live_paper"
STATE_PATH = OUT_DIR / "latest_live_signal.json"
CARD_PATH = OUT_DIR / "latest_live_signal.md"
HISTORY_PATH = OUT_DIR / "live_signal_history.jsonl"
PAPER_LEDGER_PATH = OUT_DIR / "live_paper_trades.json"
PAPER_SUMMARY_PATH = OUT_DIR / "latest_live_paper_summary.md"
JST = timezone(timedelta(hours=9))


def _next_m15_wait(now: datetime, delay_seconds: int) -> int:
    minute_bucket = (now.minute // 15 + 1) * 15
    if minute_bucket >= 60:
        target = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    else:
        target = now.replace(minute=minute_bucket, second=0, microsecond=0)
    target += timedelta(seconds=delay_seconds)
    return max(1, int((target - now).total_seconds()))


def _extract_json(stdout: str) -> dict:
    start = stdout.rfind("\n{")
    if start >= 0:
        start += 1
    else:
        start = stdout.find("{")
    if start < 0:
        raise ValueError("No JSON payload found in signal output")
    return json.loads(stdout[start:])


def _download_latest_candles(args: argparse.Namespace) -> Path:
    end = date.today() + timedelta(days=1)
    start = end - timedelta(days=args.days)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "download_audjpy.py"),
        "--start", str(start),
        "--end", str(end),
        "--timeout-seconds", str(args.timeout_seconds),
        "--retry-attempts", str(args.retry_attempts),
        "--skip-errors",
    ]
    if args.use_cached_only:
        command = [
            sys.executable,
            str(ROOT / "scripts" / "build_cached_dukascopy_audjpy.py"),
            "--start", str(start),
            "--end", str(end),
        ]
    completed = subprocess.run(
        command, cwd=ROOT, text=True, encoding="utf-8", errors="replace",
        capture_output=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError((completed.stdout + "\n" + completed.stderr).strip())
    stem = "AUDJPY_M15_cached" if args.use_cached_only else "AUDJPY_M15"
    return ROOT / "data" / "processed" / "AUDJPY" / "M15" / f"{stem}_{start}_{end}.parquet"


def _load_live_candles(args: argparse.Namespace) -> tuple[Path, pd.DataFrame, dict, str]:
    if args.live_source in {"auto", "mt5"}:
        try:
            from fxai.data.mt5_live import load_mt5_m15_candles, save_mt5_m15_candles

            candles = load_mt5_m15_candles(symbol=args.mt5_symbol, bars=max(args.mt5_bars, 250))
            candles_path = save_mt5_m15_candles(candles)
            return candles_path, candles, {}, "mt5"
        except Exception as exc:
            if args.live_source == "mt5":
                raise
            print(f"MT5 source unavailable, falling back to Dukascopy: {type(exc).__name__}: {exc}", flush=True)
    candles_path = _download_latest_candles(args)
    candles = pd.read_parquet(candles_path).sort_values("timestamp").reset_index(drop=True)
    return candles_path, candles, _load_quality(candles_path), "dukascopy"


def _quality_path_for(candles_path: Path) -> Path:
    return candles_path.with_name(candles_path.stem + "_quality.json")


def _load_quality(candles_path: Path) -> dict:
    quality_path = _quality_path_for(candles_path)
    if not quality_path.exists():
        return {}
    try:
        return json.loads(quality_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _to_iso(value) -> str | None:
    if value is None:
        return None
    return pd.Timestamp(value).isoformat()


def _to_jst_iso(value) -> str | None:
    if value is None:
        return None
    return pd.Timestamp(value).tz_convert(JST).isoformat()


def _source_close_time(source_timestamp) -> pd.Timestamp:
    return pd.Timestamp(source_timestamp).tz_convert("UTC") + pd.Timedelta(minutes=15)


def _source_age_minutes(source_close: pd.Timestamp, checked_at: datetime) -> float:
    checked = pd.Timestamp(checked_at)
    return max(0.0, (checked - source_close).total_seconds() / 60.0)


def _stale_payload(
    *,
    args: argparse.Namespace,
    candles_path: Path,
    candles: pd.DataFrame,
    checked_at: datetime,
    quality: dict,
    reason: str,
    data_source: str,
) -> dict:
    from fxai.config import AUDJPY

    last = candles.iloc[-1]
    source_timestamp = pd.Timestamp(last["timestamp"]).tz_convert("UTC")
    source_close = _source_close_time(source_timestamp)
    close_mid = float(last["close_mid"])
    close_bid = float(last["close_bid"])
    close_ask = float(last["close_ask"])
    spread_pips = (close_ask - close_bid) / AUDJPY.pip_size
    download_errors = quality.get("download_errors", [])
    failed_days = quality.get("failed_days", [])
    return {
        "instrument": AUDJPY.symbol,
        "mode": "llm_trader_experience_bank",
        "data_source": data_source,
        "timestamp": _to_iso(source_close),
        "timestamp_jst": _to_jst_iso(source_close),
        "source_candle_timestamp": _to_iso(source_timestamp),
        "source_candle_timestamp_jst": _to_jst_iso(source_timestamp),
        "source_age_minutes": _source_age_minutes(source_close, checked_at),
        "max_source_age_minutes": args.max_source_age_minutes,
        "signal": "DATA_STALE",
        "model_action": None,
        "reference_mid": close_mid,
        "reference_bid": close_bid,
        "reference_ask": close_ask,
        "source_high_bid": float(last.get("high_bid", close_bid)),
        "source_high_ask": float(last.get("high_ask", close_ask)),
        "source_low_bid": float(last.get("low_bid", close_bid)),
        "source_low_ask": float(last.get("low_ask", close_ask)),
        "source_close_bid": close_bid,
        "source_close_ask": close_ask,
        "spread_pips": spread_pips,
        "entry_candidate_price": None,
        "stop_candidate_price": None,
        "risk_pips": None,
        "forecast": None,
        "market_read": "最新データが古いため、相場判断は行っていません。",
        "reason": reason,
        "data_path": str(candles_path),
        "data_quality_path": str(_quality_path_for(candles_path)),
        "download_failed_days": failed_days,
        "download_errors": download_errors[-3:],
        "llm_usage": [],
        "monitor_checked_at": checked_at.isoformat(),
        "note": "Live paper signal only. No automatic order execution.",
    }


def _run_research_signal(args: argparse.Namespace) -> dict:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "update_research_signal.py"),
        "--days", str(args.days),
        "--strategy-id", args.strategy_id,
        "--timeout-seconds", str(args.timeout_seconds),
        "--retry-attempts", str(args.retry_attempts),
    ]
    if args.use_cached_only:
        command.append("--use-cached-only")
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError((completed.stdout + "\n" + completed.stderr).strip())
    payload = _extract_json(completed.stdout)
    payload["monitor_checked_at"] = datetime.now(timezone.utc).isoformat()
    payload["monitor_command"] = " ".join(command)
    return payload


def _run_llm_trader_signal(args: argparse.Namespace) -> dict:
    from fxai.config import AUDJPY
    from fxai.research.llm import LLMConfig, generate_json_with_usage
    from fxai.research.trader_experience_bank import load_experience_bank
    from fxai.research.trader_replay import (
        ACTIVE_OPPORTUNITY_PROMPT,
        ReplayConfig,
        SYSTEM_PROMPT,
        replay,
    )
    from fxai.research.wait_review import LEARNING_PROMPT

    candles_path, candles, quality, data_source = _load_live_candles(args)
    candles = candles.sort_values("timestamp").reset_index(drop=True)
    if len(candles) < 250:
        raise RuntimeError(f"Not enough M15 candles for live context: {len(candles)}")
    last = candles.iloc[-1]
    checked_at = datetime.now(timezone.utc)
    source_timestamp = pd.Timestamp(last["timestamp"]).tz_convert("UTC")
    source_close = _source_close_time(source_timestamp)
    source_age = _source_age_minutes(source_close, checked_at)
    if source_age > args.max_source_age_minutes:
        failed_days = quality.get("failed_days", [])
        reason = (
            f"最新の{data_source}データが古いため、AI判断を停止しました。"
            f"最終確定足は {source_close.isoformat()} "
            f"({source_close.tz_convert(JST).isoformat()}) で、"
            f"確認時点から {source_age:.1f} 分遅れています。"
        )
        if failed_days:
            reason += f" 取得失敗日: {', '.join(map(str, failed_days[-5:]))}。"
        return _stale_payload(
            args=args,
            candles_path=candles_path,
            candles=candles,
            checked_at=checked_at,
            quality=quality,
            reason=reason,
            data_source=data_source,
        )
    start_index = len(candles) - 1
    llm = LLMConfig.from_env()
    prompt = SYSTEM_PROMPT + "\n" + ACTIVE_OPPORTUNITY_PROMPT + "\n" + LEARNING_PROMPT
    usage = []

    def decide(packet: dict) -> dict:
        result = generate_json_with_usage(prompt, json.dumps(packet, ensure_ascii=False, allow_nan=False), llm)
        usage.append({"purpose": "live_decision", "model": result.model, "usage": result.usage})
        action = result.payload.get("action")
        print(f"Live decision at {packet['known_at']}: {action} @ mid {packet['current_mid']:.3f}", flush=True)
        return result.payload

    config = ReplayConfig(
        start_index=start_index,
        bars=1,
        max_calls=1,
        units=args.units,
        initial_cash=args.initial_cash,
        max_drawdown_yen=args.max_drawdown_yen,
        max_risk_pips=args.max_risk_pips,
        forecast_horizon=8,
        wait_learning=True,
        evidence_probe_trading=True,
        winning_playbook_only=True,
        terminal_decision=True,
    )
    result = replay(
        candles,
        decide,
        config,
        experience_memories=load_experience_bank(ROOT / "research" / "trader_replays"),
    )
    decisions = [event for event in result["journal"] if event.get("event") == "decision"]
    errors = [event for event in result["journal"] if event.get("event") == "decision_error"]
    close_mid = float(last["close_mid"])
    close_bid = float(last["close_bid"])
    close_ask = float(last["close_ask"])
    spread_pips = (close_ask - close_bid) / AUDJPY.pip_size
    if decisions:
        decision = decisions[-1]
        action = decision.get("action", "WAIT")
        plan = decision.get("plan") or {}
        risk_pips = plan.get("risk_pips")
        entry_candidate = close_ask if action == "BUY" else close_bid if action == "SELL" else None
        stop_candidate = None
        if isinstance(entry_candidate, (int, float)) and isinstance(risk_pips, (int, float)):
            stop_candidate = (
                entry_candidate - risk_pips * AUDJPY.pip_size
                if action == "BUY"
                else entry_candidate + risk_pips * AUDJPY.pip_size
            )
        payload = {
            "instrument": AUDJPY.symbol,
            "mode": "llm_trader_experience_bank",
            "data_source": data_source,
            "timestamp": decision.get("known_at"),
            "timestamp_jst": _to_jst_iso(decision.get("known_at")),
            "source_candle_timestamp": pd.Timestamp(last["timestamp"]).isoformat(),
            "source_candle_timestamp_jst": _to_jst_iso(last["timestamp"]),
            "source_age_minutes": source_age,
            "max_source_age_minutes": args.max_source_age_minutes,
            "signal": action,
            "model_action": decision.get("model_action"),
            "reference_mid": close_mid,
            "reference_bid": close_bid,
            "reference_ask": close_ask,
            "source_high_bid": float(last.get("high_bid", close_bid)),
            "source_high_ask": float(last.get("high_ask", close_ask)),
            "source_low_bid": float(last.get("low_bid", close_bid)),
            "source_low_ask": float(last.get("low_ask", close_ask)),
            "source_close_bid": close_bid,
            "source_close_ask": close_ask,
            "spread_pips": spread_pips,
            "entry_candidate_price": entry_candidate,
            "stop_candidate_price": stop_candidate,
            "risk_pips": risk_pips,
            "forecast": decision.get("forecast"),
            "market_read": decision.get("market_read"),
            "reason": decision.get("reason"),
            "thesis": plan.get("thesis"),
            "invalidation": plan.get("invalidation"),
            "opportunity_review": decision.get("opportunity_review"),
            "experience_loss_guard": decision.get("experience_loss_guard"),
            "winning_playbook_gate": decision.get("winning_playbook_gate"),
            "data_path": str(candles_path),
            "llm_usage": usage,
            "note": "Live paper signal only. No automatic order execution.",
        }
    else:
        payload = {
            "instrument": AUDJPY.symbol,
            "mode": "llm_trader_experience_bank",
            "data_source": data_source,
            "timestamp": (pd.Timestamp(last["timestamp"]) + pd.Timedelta(minutes=15)).isoformat(),
            "timestamp_jst": _to_jst_iso(pd.Timestamp(last["timestamp"]) + pd.Timedelta(minutes=15)),
            "source_candle_timestamp": pd.Timestamp(last["timestamp"]).isoformat(),
            "source_candle_timestamp_jst": _to_jst_iso(last["timestamp"]),
            "source_age_minutes": source_age,
            "max_source_age_minutes": args.max_source_age_minutes,
            "signal": "WAIT",
            "reference_mid": close_mid,
            "reference_bid": close_bid,
            "reference_ask": close_ask,
            "source_high_bid": float(last.get("high_bid", close_bid)),
            "source_high_ask": float(last.get("high_ask", close_ask)),
            "source_low_bid": float(last.get("low_bid", close_bid)),
            "source_low_ask": float(last.get("low_ask", close_ask)),
            "source_close_bid": close_bid,
            "source_close_ask": close_ask,
            "spread_pips": spread_pips,
            "reason": "No live decision was produced. Check context readiness or error details.",
            "decision_errors": errors,
            "data_path": str(candles_path),
            "llm_usage": usage,
            "note": "Live paper signal only. No automatic order execution.",
        }
    payload["monitor_checked_at"] = datetime.now(timezone.utc).isoformat()
    return payload


def _run_signal(args: argparse.Namespace) -> dict:
    if args.mode == "research-signal":
        return _run_research_signal(args)
    return _run_llm_trader_signal(args)


def _already_seen(timestamp: str | None) -> bool:
    if not timestamp or not STATE_PATH.exists():
        return False
    try:
        previous = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return previous.get("timestamp") == timestamp


def _write_outputs(payload: dict, *, duplicate: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "duplicate_candle": duplicate}
    STATE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with HISTORY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    CARD_PATH.write_text(_markdown(payload), encoding="utf-8")


def _load_paper_ledger() -> dict:
    if not PAPER_LEDGER_PATH.exists():
        return {"open_positions": [], "closed_trades": []}
    try:
        ledger = json.loads(PAPER_LEDGER_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"open_positions": [], "closed_trades": []}
    ledger.setdefault("open_positions", [])
    ledger.setdefault("closed_trades", [])
    return ledger


def _update_paper_ledger(payload: dict, args: argparse.Namespace, *, duplicate: bool) -> dict:
    ledger = _load_paper_ledger()
    current_time = pd.Timestamp(payload.get("timestamp")) if payload.get("timestamp") else None
    if current_time is None:
        return ledger
    still_open = []
    for position in ledger["open_positions"]:
        closed = _maybe_close_position(position, payload, current_time)
        if closed is None:
            still_open.append(position)
        else:
            ledger["closed_trades"].append(closed)
    ledger["open_positions"] = still_open

    signal = payload.get("signal")
    if (
        not duplicate
        and signal in {"BUY", "SELL"}
        and len(ledger["open_positions"]) < args.paper_max_open
        and isinstance(payload.get("entry_candidate_price"), (int, float))
    ):
        ledger["open_positions"].append(_open_paper_position(payload, args))

    ledger["updated_at"] = datetime.now(timezone.utc).isoformat()
    PAPER_LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    PAPER_SUMMARY_PATH.write_text(_paper_summary_markdown(ledger), encoding="utf-8")
    return ledger


def _open_paper_position(payload: dict, args: argparse.Namespace) -> dict:
    opened = pd.Timestamp(payload["timestamp"])
    risk_pips = payload.get("risk_pips")
    if not isinstance(risk_pips, (int, float)):
        risk_pips = args.max_risk_pips
    close_after = opened + pd.Timedelta(minutes=15 * args.paper_horizon_bars)
    return {
        "id": f"live-{opened.strftime('%Y%m%dT%H%M%SZ')}-{payload.get('signal')}",
        "status": "open",
        "direction": payload.get("signal"),
        "opened_at": payload.get("monitor_checked_at"),
        "opened_candle": payload.get("timestamp"),
        "opened_candle_jst": payload.get("timestamp_jst"),
        "entry_price": float(payload["entry_candidate_price"]),
        "stop_price": payload.get("stop_candidate_price"),
        "risk_pips": float(risk_pips),
        "close_after": close_after.isoformat(),
        "close_after_jst": _to_jst_iso(close_after),
        "units": args.units,
        "entry_reason": payload.get("reason"),
        "entry_market_read": payload.get("market_read"),
    }


def _maybe_close_position(position: dict, payload: dict, current_time: pd.Timestamp) -> dict | None:
    from fxai.config import AUDJPY

    direction = position.get("direction")
    entry = position.get("entry_price")
    units = position.get("units", 10000)
    if direction not in {"BUY", "SELL"} or not isinstance(entry, (int, float)):
        return None
    stop = position.get("stop_price")
    exit_price = None
    exit_reason = None
    if direction == "BUY" and isinstance(stop, (int, float)) and payload.get("source_low_bid") is not None:
        if float(payload["source_low_bid"]) <= float(stop):
            exit_price = float(stop)
            exit_reason = "stop"
    if direction == "SELL" and isinstance(stop, (int, float)) and payload.get("source_high_ask") is not None:
        if float(payload["source_high_ask"]) >= float(stop):
            exit_price = float(stop)
            exit_reason = "stop"
    close_after = pd.Timestamp(position.get("close_after")) if position.get("close_after") else None
    if exit_price is None and close_after is not None and current_time >= close_after:
        exit_price = (
            float(payload.get("source_close_bid", payload.get("reference_bid")))
            if direction == "BUY"
            else float(payload.get("source_close_ask", payload.get("reference_ask")))
        )
        exit_reason = "horizon"
    if exit_price is None:
        return None
    pnl_pips = ((exit_price - entry) / AUDJPY.pip_size) if direction == "BUY" else ((entry - exit_price) / AUDJPY.pip_size)
    pnl_yen = pnl_pips * units * AUDJPY.pip_size
    closed = {
        **position,
        "status": "closed",
        "closed_at": payload.get("monitor_checked_at"),
        "closed_candle": payload.get("timestamp"),
        "closed_candle_jst": payload.get("timestamp_jst"),
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "pnl_pips": pnl_pips,
        "pnl_yen": pnl_yen,
    }
    return closed


def _paper_summary_markdown(ledger: dict) -> str:
    closed = ledger.get("closed_trades", [])
    open_positions = ledger.get("open_positions", [])
    total_yen = sum(float(trade.get("pnl_yen", 0.0)) for trade in closed)
    total_pips = sum(float(trade.get("pnl_pips", 0.0)) for trade in closed)
    wins = sum(1 for trade in closed if float(trade.get("pnl_yen", 0.0)) > 0)
    lines = [
        "# kabu Live Paper Trades",
        "",
        f"- Updated at: `{ledger.get('updated_at')}`",
        f"- Updated at JST: `{_to_jst_iso(ledger.get('updated_at'))}`",
        f"- Open positions: `{len(open_positions)}`",
        f"- Closed trades: `{len(closed)}`",
        f"- Total pips: `{total_pips:.1f}`",
        f"- Total yen: `{total_yen:.0f}`",
        f"- Win rate: `{(wins / len(closed) * 100):.1f}%`" if closed else "- Win rate: `n/a`",
        "",
        "## Open Positions",
    ]
    if open_positions:
        for position in open_positions[-5:]:
            lines.append(
                f"- `{position.get('id')}` {position.get('direction')} entry `{position.get('entry_price')}` "
                f"stop `{position.get('stop_price')}` close after `{position.get('close_after_jst')}`"
            )
    else:
        lines.append("- none")
    lines.extend(["", "## Recent Closed Trades"])
    if closed:
        for trade in closed[-10:]:
            lines.append(
                f"- `{trade.get('id')}` {trade.get('direction')} {trade.get('exit_reason')} "
                f"{float(trade.get('pnl_pips', 0.0)):.1f} pips / {float(trade.get('pnl_yen', 0.0)):.0f} yen"
            )
    else:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


def _markdown(payload: dict) -> str:
    signal = payload.get("signal", "UNKNOWN")
    price = payload.get("reference_mid")
    spread = payload.get("spread_pips")
    lines = [
        "# kabu Live Paper Signal",
        "",
        "- Mode: `live_paper_no_order`",
        f"- Engine: `{payload.get('mode', 'research_signal')}`",
        f"- Data source: `{payload.get('data_source', 'n/a')}`",
        f"- Instrument: `{payload.get('instrument')}`",
        f"- Candle: `{payload.get('timestamp')}`",
        f"- Candle JST: `{payload.get('timestamp_jst', 'n/a')}`",
        f"- Source candle: `{payload.get('source_candle_timestamp', 'n/a')}`",
        f"- Source candle JST: `{payload.get('source_candle_timestamp_jst', 'n/a')}`",
        f"- Checked at: `{payload.get('monitor_checked_at')}`",
        f"- Checked at JST: `{_to_jst_iso(payload.get('monitor_checked_at'))}`",
        f"- Source age: `{payload.get('source_age_minutes'):.1f} min`"
        if isinstance(payload.get("source_age_minutes"), (int, float)) else "- Source age: `n/a`",
        f"- Max source age: `{payload.get('max_source_age_minutes')} min`",
        f"- Signal: `{signal}`",
        f"- Reference mid: `{price:.3f}`" if isinstance(price, (int, float)) else "- Reference mid: `n/a`",
        f"- Bid/Ask: `{payload.get('reference_bid'):.3f} / {payload.get('reference_ask'):.3f}`"
        if isinstance(payload.get("reference_bid"), (int, float)) and isinstance(payload.get("reference_ask"), (int, float))
        else "- Bid/Ask: `n/a`",
        f"- Spread: `{spread:.2f} pips`" if isinstance(spread, (int, float)) else "- Spread: `n/a`",
        f"- Entry candidate: `{payload.get('entry_candidate_price'):.3f}`"
        if isinstance(payload.get("entry_candidate_price"), (int, float)) else "- Entry candidate: `n/a`",
        f"- Stop candidate: `{payload.get('stop_candidate_price'):.3f}`"
        if isinstance(payload.get("stop_candidate_price"), (int, float)) else "- Stop candidate: `n/a`",
        f"- Risk: `{payload.get('risk_pips')} pips`" if payload.get("risk_pips") is not None else "- Risk: `n/a`",
        f"- Duplicate candle: `{payload.get('duplicate_candle')}`",
        f"- Download failed days: `{', '.join(map(str, payload.get('download_failed_days', []))) or 'none'}`",
        "",
        "## TradingView Check",
        "- Open AUD/JPY on M15.",
        "- Match the candle timestamp and approximate mid price.",
        "- If BUY/SELL appears, treat it as paper-only and record what actually happened.",
        "",
        "## Reason",
        str(payload.get("reason", "n/a")),
        "",
        "## Market Read",
        str(payload.get("market_read", "n/a")),
        "",
        "## Forecast",
        json.dumps(payload.get("forecast"), ensure_ascii=False),
        "",
        "## Strategy",
        f"- ID: `{payload.get('strategy_id')}`",
        f"- Name: `{payload.get('strategy_name')}`",
        "",
        "No broker order was sent.",
        "",
    ]
    return "\n".join(lines)


def _print_signal(payload: dict, *, duplicate: bool) -> None:
    price = payload.get("reference_mid")
    price_text = f"{price:.3f}" if isinstance(price, (int, float)) else "n/a"
    spread = payload.get("spread_pips")
    spread_text = f"{spread:.1f}p" if isinstance(spread, (int, float)) else "n/a"
    tag = "duplicate" if duplicate else "new"
    age = payload.get("source_age_minutes")
    age_text = f" age={age:.1f}m" if isinstance(age, (int, float)) else ""
    print(
        f"[{payload.get('monitor_checked_at')}] {payload.get('timestamp')} "
        f"{payload.get('signal')} @ {price_text} spread={spread_text}{age_text} ({tag})",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=45)
    parser.add_argument("--live-source", choices=("auto", "mt5", "dukascopy"), default="auto",
                        help="Live candle source. auto uses MT5 first and falls back to Dukascopy.")
    parser.add_argument("--mt5-symbol", default="AUDJPY")
    parser.add_argument("--mt5-bars", type=int, default=1200)
    parser.add_argument("--mode", choices=("llm-trader", "research-signal"), default="llm-trader")
    parser.add_argument("--strategy-id", default="range_reversion_sweep_best_v1")
    parser.add_argument("--units", type=int, default=10000)
    parser.add_argument("--initial-cash", type=float, default=100000.0)
    parser.add_argument("--max-drawdown-yen", type=float, default=10000.0)
    parser.add_argument("--max-risk-pips", type=float, default=8.0)
    parser.add_argument("--paper-horizon-bars", type=int, default=8)
    parser.add_argument("--paper-max-open", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=30)
    parser.add_argument("--retry-attempts", type=int, default=2)
    parser.add_argument("--max-source-age-minutes", type=float, default=45.0,
                        help="Stop live decisions when the latest completed M15 candle is older than this.")
    parser.add_argument("--settle-delay-seconds", type=int, default=10,
                        help="Wait this long after an M15 boundary before updating.")
    parser.add_argument("--use-cached-only", action="store_true")
    parser.add_argument("--once", action="store_true", help="Run one update and exit.")
    args = parser.parse_args()
    if (
        args.days <= 0
        or args.timeout_seconds <= 0
        or args.retry_attempts < 0
        or args.mt5_bars < 250
        or args.paper_horizon_bars <= 0
        or args.paper_max_open < 0
    ):
        parser.error("days/timeout/retry values are invalid")

    print("kabu live paper monitor started. No broker orders will be sent.", flush=True)
    while True:
        try:
            payload = _run_signal(args)
            duplicate = _already_seen(payload.get("timestamp"))
            _write_outputs(payload, duplicate=duplicate)
            ledger = _update_paper_ledger(payload, args, duplicate=duplicate)
            _print_signal(payload, duplicate=duplicate)
            print(f"Card: {CARD_PATH}", flush=True)
            print(f"Paper trades: {PAPER_SUMMARY_PATH} open={len(ledger.get('open_positions', []))} closed={len(ledger.get('closed_trades', []))}", flush=True)
        except Exception as exc:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            error = {
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "error_type": type(exc).__name__,
                "message": str(exc)[:2000],
            }
            (OUT_DIR / "latest_live_error.json").write_text(
                json.dumps(error, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"ERROR {error['error_type']}: {error['message']}", flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        wait = _next_m15_wait(datetime.now(timezone.utc), args.settle_delay_seconds)
        print(f"Sleeping {wait}s until next M15 close check...", flush=True)
        time.sleep(wait)


if __name__ == "__main__":
    raise SystemExit(main())
