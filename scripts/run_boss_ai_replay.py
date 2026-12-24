"""Retrospective BOSS-only or paired AI replay, with optional decision budget."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from fxai.research.boss_physics import PROMPT, M, load_model, observation
from fxai.research.boss_context import REVIEW_PROMPT, compact_packet, physics_review
from fxai.research.boss_physics_first import PHYSICS_FIRST_PROMPT, physics_first_packet, physics_first_review
from boss_motion_context import MotionHistory, MOTION_HISTORY_PROMPT, VERSION as MOTION_HISTORY_VERSION, remove_profit_pressure
from boss_physics_wake import PhysicsWake, WAKE_PROMPT, VERSION as WAKE_VERSION
from boss_structure_wake import StructureWake, VERSION as STRUCTURE_WAKE_VERSION
from boss_regime_context import regime_context, REGIME_PROMPT, VERSION as REGIME_VERSION
from fxai.research.partitions import load_partition_manifest, file_sha256
from fxai.research.minute_monitor import load_cached_minutes
from fxai.research.llm import LLMConfig, generate_json_with_usage
from fxai.research.trader_replay import (
    SYSTEM_PROMPT, STEP, ReplayConfig, prepare_candles, replay, smoke_decision
)
from fxai.research.wait_review import LEARNING_PROMPT
from fxai.research.decision_timing import TIMING_PROMPT

# Do not give the replay model the aggregate strategy performance discovered later.
BOSS_PROMPT = "\n".join(line for line in PROMPT.splitlines()
                        if not line.startswith("歴史的既存台帳"))
BOSS_PROMPT += "\n過去の研究は参考仮説にすぎない。方向予測の優位性は未確立。"


# BOSS4 changes the decision hypothesis, not the trained model or execution.
SUSTAINED_MOTION_PROMPT = """【BOSS4・運動の持続を読む実験】
BOSS3の物理先行と既存JSONを維持する。目的は値動きの開始点や予測時刻を当てることではなく、現在の運動が取引費用と逆行リスクを上回るだけ持続する根拠があるかを評価し、その途中を捉えること。提供された物理モデルは利益や方向別の継続時間を保証・推定するモデルではない。
物理観測を起点に、現在の方向性、相対的な活動性、効率、反転頻度、速度・加速度の変化を比較し、継続・減速・反転・往復・不明の競合仮説を立てる。異なる時間窓の指標や直近の価格構造を照合し、同じ価格変化から得た指標の一致を独立した証拠とみなさない。Reachは方向・持続時間の確率ではなく、ForecastTravelは累積移動距離の推定。
新規取引では単なる直近の急伸・急落や高安値突破と、その後も方向運動が持続し得る根拠を区別する。物理との不一致は具体的に解消できるかを検討し、価格構造の言い換えや小さなストップだけで正当化しない。BUY・SELL・WAITを対等に評価し、根拠不足のWAITは失敗ではない。低Effや不一致だけで一律に禁止せず、現在の観測から持続仮説と反証条件を説明できる場合は自主的に判断する。
保有時は当初の仮説、エントリー時・前回・現在の観測を比較し、一時的な揺れと運動の減速・失効を区別する。予測期間の終了や一時的な含み損だけを撤退理由にしない。持続が弱まる場合は決済も検討し、損失を放置したりストップを広げたりしない。既存の資金保護と約定規則、予測の採点期間を変更しない。
physics_first_review.scenario に持続仮説・競合仮説・反証条件、decision_impact にコストと逆行リスクを踏まえた選択理由、position_comparison に持続状態の変化を簡潔に記録する。時間は再観察の仮説として扱い、未検証の持続確率や分数を捏造しない。既存の出力形式・文字数・資金管理を守る。"""


def minute_features(minutes):
    # Input is timestamped at bar open; only completed bars are visible.
    z = minutes.sort_values("timestamp").copy()
    t = pd.to_datetime(z.timestamp, utc=True)
    return pd.DataFrame(dict(
        Time=t.to_numpy(dtype="datetime64[ms]").astype("int64") + M,
        High=z.high_mid.to_numpy(), Low=z.low_mid.to_numpy(),
        Close=z.close_mid.to_numpy(),
    ))


def causal_observation(m1, known_at, model):
    now = pd.Timestamp(known_at)
    end = now.value // 10**6
    lo = end - 10 * 24 * 60 * M
    visible = m1[(m1.Time > lo) & (m1.Time <= end)]
    result = observation(visible, now, model, "mid")
    result["historical_price_source"] = "Dukascopy M1 paired BID/ASK; high/low midpoint proxies"
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--start-index", type=int, default=4000)
    p.add_argument("--bars", type=int, default=96)
    p.add_argument("--max-calls", type=int, default=12, help="Decision budget per variant; 0 disables it")
    p.add_argument("--variant", choices=("both", "boss", "baseline", "boss3", "boss4", "boss5", "boss6", "boss7", "boss8", "physics-compare", "duration-compare", "motion-compare"), default="both")
    p.add_argument("--equity-floor-yen", type=float, default=None, help="BOSS7/8 offline only; fixed equity stop instead of peak-relative drawdown")
    p.add_argument("--breakeven-trigger-pips", type=float, default=None, help="BOSS7 offline only; move stop to fill price after favorable M1 excursion")
    p.add_argument("--llm-model", default="gpt-6-luna")
    p.add_argument("--use-llm", action="store_true", help="Explicitly permit paid calls")
    a = p.parse_args(argv)
    if not 0 <= a.max_calls <= 100 or not 1 <= a.bars <= 2000:
        p.error("Require 0..100 calls (0 = unlimited), 1..2000 bars")
    if a.equity_floor_yen is not None and (a.variant not in ("boss7", "boss8") or not 0 < a.equity_floor_yen < 100000):
        p.error("Fixed equity floor requires boss7 or boss8 and a value between 0 and 100000")
    if a.breakeven_trigger_pips is not None:
        import math
        if a.variant != "boss7" or not math.isfinite(a.breakeven_trigger_pips) or a.breakeven_trigger_pips <= 0:
            p.error("Breakeven trigger requires boss7 and positive finite pips")
    return a


def main():
    a = parse_args()
    variants = {"both": ("baseline", "boss"), "physics-compare": ("boss", "boss3"), "duration-compare": ("boss3", "boss4"), "motion-compare": ("boss4", "boss5")}.get(a.variant, (a.variant,))
    max_calls = a.max_calls or None
    model = load_model(a.model)
    paths = load_partition_manifest(a.split_manifest)
    research = prepare_candles(pd.read_parquet(paths["research_candles"]))
    selected = prepare_candles(pd.read_parquet(paths["selection_candles"]))
    if not 1 <= a.start_index or a.start_index+a.bars > len(selected):
        raise ValueError("Selection range outside partition")
    if research.iloc[-1].timestamp+STEP > selected.iloc[0].timestamp:
        raise ValueError("Partitions overlap")
    start = selected.iloc[a.start_index].timestamp
    end = selected.iloc[a.start_index+a.bars-1].timestamp+STEP
    if pd.Timestamp(model["cutoff"]) > start-pd.Timedelta(minutes=16):
        raise ValueError("Physics model must precede the replay: train through 2024 to test 2025")
    # Same cached input feed as the M15 partition; no network or MT5 orders.
    minutes = load_cached_minutes(start-pd.Timedelta(days=10), end)
    m1 = minute_features(minutes)
    motion_history = MotionHistory(minutes, start, end, model) if any(v in ("boss5", "boss6", "boss7", "boss8") for v in variants) else None
    data = pd.concat([research, selected], ignore_index=True)
    config = ReplayConfig(start_index=len(research)+a.start_index, bars=a.bars,
                          max_calls=max_calls, units=10000, initial_cash=100000,
                          max_risk_pips=100, max_drawdown_yen=10000, equity_floor_yen=a.equity_floor_yen,
                          breakeven_trigger_pips=a.breakeven_trigger_pips,
                          forecast_horizon=8, dynamic_timing=True,
                          wait_learning=True, post_exit_learning=True)
    from dataclasses import replace
    llm = replace(LLMConfig.from_env(), model=a.llm_model) if a.use_llm else None
    common = SYSTEM_PROMPT+"\n"+LEARNING_PROMPT+"\n"+TIMING_PROMPT
    out = ROOT/"research"/"boss_ai_replays"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    print("RANGE", start, end, "MODE", "LLM" if llm else "SMOKE",
          "VARIANTS", ",".join(variants), "MAX_CALLS_TOTAL",
          "UNLIMITED" if max_calls is None else max_calls*len(variants), flush=True)
    if a.equity_floor_yen is not None:
        print("PROTECTION", "FIXED_EQUITY_FLOOR_YEN", a.equity_floor_yen, flush=True)
    if a.breakeven_trigger_pips is not None:
        print("PROTECTION", "BREAKEVEN_TRIGGER_PIPS", a.breakeven_trigger_pips, flush=True)
    summary = {}
    for variant in variants:
        audits = []
        prompt = common + ("\n"+BOSS_PROMPT+"\n"+REVIEW_PROMPT if variant in ("boss", "boss3", "boss4", "boss5", "boss6", "boss7", "boss8") else "")
        if variant in ("boss3", "boss4", "boss5", "boss6", "boss7", "boss8"):
            prompt = PHYSICS_FIRST_PROMPT + "\n" + prompt
        if variant in ("boss4", "boss5", "boss6", "boss7", "boss8"):
            prompt += "\n" + SUSTAINED_MOTION_PROMPT
        if variant in ("boss5", "boss6", "boss7", "boss8"):
            prompt = remove_profit_pressure(prompt) + "\n" + MOTION_HISTORY_PROMPT
        if variant in ("boss6", "boss7", "boss8"):
            prompt += "\n" + WAKE_PROMPT
        if variant == "boss8":
            prompt += "\n" + REGIME_PROMPT
        def decide(packet):
            packet = compact_packet(packet)
            physics = None
            if variant in ("boss", "boss3", "boss4", "boss5", "boss6", "boss7", "boss8"):
                physics = causal_observation(m1, packet["known_at"], model)
                packet["boss_physics"] = physics
            if variant in ("boss3", "boss4", "boss5", "boss6", "boss7", "boss8"):
                packet = physics_first_packet(packet, audits)
            if variant in ("boss5", "boss6", "boss7", "boss8"):
                packet = {"motion_history": motion_history.packet(packet["known_at"], physics, packet.get("position")), **packet}
            if variant == "boss8":
                packet = {"regime_context": regime_context(motion_history.t, motion_history.c, packet["known_at"]), **packet}
            if llm:
                result = generate_json_with_usage(prompt, json.dumps(packet, ensure_ascii=False, allow_nan=False), llm)
                raw, usage = result.payload, result.usage
            else:
                raw, usage = smoke_decision(packet), None
            audit = {"known_at": packet["known_at"], "action": raw.get("action"), "usage": usage}
            if physics is not None:
                audit["physics"] = physics
                audit["boss_review"] = physics_review(raw.get("boss_review"), physics)
            if variant in ("boss3", "boss4", "boss5", "boss6", "boss7", "boss8"):
                audit["physics_first_review"] = physics_first_review(raw.get("physics_first_review"))
                audit["physics_comparison"] = packet["physics_comparison"]
            if variant in ("boss5", "boss6", "boss7", "boss8"):
                audit["motion_history"] = packet["motion_history"]
            if variant in ("boss6", "boss7", "boss8"):
                audit["wake_reasons"] = packet.get("market_notification", [])
            if variant == "boss8":
                audit["regime_context"] = packet["regime_context"]
            audits.append(audit)
            print("DECISION", variant, packet["known_at"], raw.get("action"),
                  physics.get("activity_status") if physics else "",
                  *([",".join(e["event"] for e in audit["wake_reasons"])] if variant in ("boss6", "boss7", "boss8") else []), flush=True)
            return raw
        if variant in ("boss6", "boss7", "boss8"):
            wake_class = StructureWake if variant in ("boss7", "boss8") else PhysicsWake
            wake = wake_class(motion_history, lambda at: causal_observation(m1, at, model))
            result = replay(data, decide, replace(config, dynamic_timing=False),
                            experience_memories=[], minute_candles=minutes, minute_attention=wake)
        else:
            result = replay(data, decide, config, experience_memories=[])
        result.update(variant=variant, mode="llm" if llm else "smoke", physics_cutoff=model["cutoff"],
                      model_sha256=file_sha256(a.model), audit=audits,
                      selection_sha256=file_sha256(paths["selection_candles"]),
                      start_index=a.start_index, external_experience_bank=False,
                      retrospective=True, execution_interval_minutes=1 if variant in ("boss6", "boss7", "boss8") else 15)
        if variant in ("boss3", "boss4", "boss5", "boss6", "boss7", "boss8"):
            import hashlib
            result.update(physics_first_version="v1", prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest())
            if variant in ("boss4", "boss5", "boss6", "boss7", "boss8"):
                result["sustained_motion_version"] = "v1"
            if variant in ("boss5", "boss6", "boss7", "boss8"):
                result["motion_history_version"] = MOTION_HISTORY_VERSION
        if variant in ("boss6", "boss7", "boss8"):
            from collections import Counter
            result["physics_wake_version"] = STRUCTURE_WAKE_VERSION if variant in ("boss7", "boss8") else WAKE_VERSION
            result["wake_counts"] = dict(Counter(e["event"] for audit in audits for e in audit["wake_reasons"]))
        if variant == "boss8":
            result["regime_context_version"] = REGIME_VERSION
        (out/(variant+".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        summary[variant] = {"metrics":result["metrics"], "calls":result["calls"],
                            "stopped":result["stopped"], "processed_through_bar":result["processed_through_bar"],
                            "max_calls":max_calls, "budget_skipped_bars":result["decision_gate"]["budget_skipped_bars"],
                            "decision_errors":sum(e["event"]=="decision_error" for e in result["journal"]),
                            "physics_available":sum(e.get("physics",{}).get("activity_status")=="available" for e in audits)}
        if variant in ("boss6", "boss7", "boss8"):
            summary[variant]["wake_counts"] = result["wake_counts"]
        if a.equity_floor_yen is not None:
            summary[variant]["equity_floor_yen"] = a.equity_floor_yen
        if a.breakeven_trigger_pips is not None:
            summary[variant]["breakeven_trigger_pips"] = a.breakeven_trigger_pips
            summary[variant]["breakeven_stop_moves"] = sum(e["event"]=="breakeven_stop" for e in result["journal"])
        print("RESULT",variant,json.dumps(summary[variant]),flush=True)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),encoding="utf-8")
    print("SAVED",out,flush=True)
    return int(any(v["decision_errors"] or not v["calls"] for v in summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())
