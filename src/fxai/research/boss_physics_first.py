"""BOSS3 experiment: physics-first presentation and concise auditable evidence."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime

PHYSICS_FIRST_PROMPT = """【BOSS3・物理先行の判断方針】
以下は既存BOSS2の研究知識を使う順序の変更であり、売買ルールや指標の意味を変えない。
全ての判断（WAIT、BUY、SELL、HOLD、EXIT）で、まず boss_physics の観測から相場の活動性、到達余地、往復性と運動の状態を評価する。次に、その性質と現在の価格構造・方向・過去の経験を照合する。物理指標は将来の方向や継続時間を直接保証しない。Reachの方向確率への読み替え、ForecastTravelの純変位への読み替え、過去Effの未来への断定は禁止。
競合する仮説（継続、反転、往復、判断不能）を検討し、現在の根拠と反証条件の整合性を確認する。物理が往復性や不明を示すのに単なる高値・安値突破を追随する場合、なぜ今回は継続を見込めるかを具体的な現在の観測で説明する。矛盾しても自律的に取引できるが、矛盾を無視したり固定閾値で機械的に売買・見送りしたりしない。
保有時は physics_comparison にある前回判断時・エントリー判断時の物理観測と現在の観測を比較し、想定との差が一時的な揺れか、構造・運動の変化か、まだ不明かを評価する。保有・撤退の判断にも用いる。不明や欠損を認め、ストップを広げる根拠にしない。資金管理・既存の実行ルールは変更しない。
既存の判断JSONとboss_reviewを全て維持し、追加で physics_first_review を返す。簡潔な観測・判断根拠の要約のみを記録する（各400文字以内）。
physics_first_review={"physical_state":"観測された物理状態と不確実性","scenario":"継続・反転・往復などの仮説と反証条件","alignment":"consistent|conflicting|uncertain","decision_impact":"最終判断に影響した根拠。矛盾する場合はその理由","position_comparison":"保有時の観測変化・保有または撤退根拠。未保有や比較不能ならその旨"}
売買方向・保有・決済はAI自身が判断する。数値やV1候補を命令として扱わない。既存のboss_reviewは指標別の使用記録として維持する。"""

SCALARS = ("Reach", "Clock", "Travel", "Eff", "ForecastTravel", "ClockTravel", "ActivityRatio")
MOTION = ("speed", "expansion", "acceleration_pips", "EFF_1H", "TURN_1H", "EFF_4H", "TURN_4H")
TEXT_FIELDS = ("physical_state", "scenario", "decision_impact", "position_comparison")


def _time(s):
    if not isinstance(s, str):
        return None
    try:
        t = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return t if t.tzinfo is not None else None
    except ValueError:
        return None


def _snapshot(row):
    if not row:
        return None
    physics = row.get("physics") or {}
    motion = physics.get("v1_motion_diagnostics") or {}
    return {
        "known_at": row["known_at"],
        "activity_status": physics.get("activity_status"),
        **{k: physics[k] for k in SCALARS if k in physics},
        "motion": {k: motion[k] for k in MOTION if k in motion},
    }


def physics_first_packet(packet, audits):
    """Prepend observed physics; prior/entry snapshots only from strictly earlier calls."""
    now = _time(packet["known_at"])
    if now is None:
        raise ValueError("Timezone-aware known_at required")
    earlier = [(t, row) for row in audits
               if (t := _time(row.get("known_at"))) is not None and t < now and row.get("physics")]
    previous = max(earlier, key=lambda item: item[0])[1] if earlier else None
    pos = packet.get("position") or {}
    entry_at = _time((pos.get("original_decision") or {}).get("known_at"))
    entry = next((row for t, row in earlier if t == entry_at), None)
    comparison = {"previous_decision": _snapshot(previous), "entry_decision": _snapshot(entry)}
    return {"boss_physics": deepcopy(packet.get("boss_physics")),
            "physics_comparison": deepcopy(comparison),
            **{k: v for k, v in packet.items() if k not in ("boss_physics", "physics_comparison")}}


def physics_first_review(raw):
    """Audit only: malformed extra fields must never invalidate a valid action."""
    raw = raw if isinstance(raw, dict) else {}
    result = {}
    for key in TEXT_FIELDS:
        value = raw.get(key)
        result[key] = value.strip() if isinstance(value, str) and 0 < len(value.strip()) <= 400 else None
    alignment = raw.get("alignment")
    result["alignment"] = alignment if alignment in ("consistent", "conflicting", "uncertain") else None
    result["status"] = "complete" if all(v is not None for v in result.values()) else "missing_or_invalid"
    return result
