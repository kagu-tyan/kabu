from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class Evidence:
    name: str
    side: str
    strength: float
    reason: str


@dataclass(frozen=True)
class FinalDecision:
    signal: str
    confidence: float
    expected_value_score: float
    opportunity_score: float
    edge_score: float
    risk_pips: float
    reward_pips: float
    reward_risk: float
    max_hold_bars: int
    wait_type: str
    market_context: str
    winning_thesis: str
    losing_thesis: str
    invalidation: str
    entry_plan: str
    stop_loss_plan: str
    take_profit_plan: str
    evidence: list[Evidence]
    conflicts: list[str]
    judgment_notes: list[str]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["evidence"] = [asdict(item) for item in self.evidence]
        return data


def make_final_decision(
    features: pd.Series,
    *,
    model_signal: int,
    model_confidence: float,
) -> FinalDecision:
    """AIの最終判断。

    Opportunity Detectorを別物にしない。
    動く局面か / 勝てる形か / 今入るべきかを一体で判断する。
    """
    evidence = _collect_evidence(features, model_signal=model_signal, model_confidence=model_confidence)
    conflicts = _find_conflicts(evidence)
    market_context = _market_context(features)

    spread = float(features.get("spread_pips", 0.0) or 0.0)
    atr = float(features.get("atr_14_pips", 0.0) or 0.0)
    buy_score = sum(item.strength for item in evidence if item.side == "BUY")
    sell_score = sum(item.strength for item in evidence if item.side == "SELL")
    wait_score = sum(item.strength for item in evidence if item.side == "WAIT") + len(conflicts) * 0.7

    preferred = "BUY" if buy_score >= sell_score else "SELL"
    risk_pips, reward_pips, max_hold_bars = _exit_plan(features, preferred=preferred)
    reward_risk = reward_pips / risk_pips if risk_pips else 0.0
    opportunity_score = _opportunity_score(features, model_confidence=model_confidence)
    edge_score = _edge_score(
        features,
        evidence=evidence,
        conflicts=conflicts,
        model_signal=model_signal,
        model_confidence=model_confidence,
        reward_risk=reward_risk,
        spread=spread,
        atr=atr,
    )
    preferred_score = max(buy_score, sell_score) - min(buy_score, sell_score) - wait_score
    preferred_model_ok = (model_signal == 1 and preferred == "BUY") or (model_signal == -1 and preferred == "SELL")

    notes: list[str] = []
    notes.append(f"動く局面スコア: {opportunity_score:.2f}")
    notes.append(f"勝てる形スコア: {edge_score:.2f}")
    notes.append(f"方向優勢: {preferred} ({preferred_score:.2f})")

    # ここがAI判断の核:
    # 動くだけでもダメ、方向だけでもダメ、勝てる形が揃って初めて入る。
    can_trade = (
        opportunity_score >= 2.0
        and edge_score >= 2.2
        and preferred_score >= 1.5
        and preferred_model_ok
        and model_confidence >= 0.55
        and reward_risk >= 1.4
    )

    if can_trade:
        signal = preferred
        wait_type = "NONE"
        notes.append("動く局面 × 勝てる形 × 方向一致が揃ったので入る。")
    else:
        signal = "WAIT"
        wait_type = _classify_wait(
            opportunity_score=opportunity_score,
            edge_score=edge_score,
            preferred_score=preferred_score,
            preferred_model_ok=preferred_model_ok,
            model_confidence=model_confidence,
            conflicts=conflicts,
        )
        notes.append(f"WAIT分類: {wait_type}")
        if opportunity_score < 2.0:
            notes.append("まだ動く局面として弱い。")
        if edge_score < 2.2:
            notes.append("動いても勝てる形まで揃っていない。")
        if not preferred_model_ok:
            notes.append("モデル方向とテクニカル方向が一致していない。")
        if conflicts:
            notes.append("矛盾がある。矛盾を超える勝ち筋がない限り入らない。")

    expected_value_score = (
        opportunity_score * edge_score * model_confidence * reward_risk * (1.0 if signal != "WAIT" else -1.0)
    )
    direction_text = "買い" if signal == "BUY" else "売り" if signal == "SELL" else "見送り"

    return FinalDecision(
        signal=signal,
        confidence=float(model_confidence),
        expected_value_score=float(expected_value_score),
        opportunity_score=float(opportunity_score),
        edge_score=float(edge_score),
        risk_pips=float(risk_pips),
        reward_pips=float(reward_pips),
        reward_risk=float(reward_risk),
        max_hold_bars=int(max_hold_bars),
        wait_type=wait_type,
        market_context=market_context,
        winning_thesis=_winning_thesis(signal, market_context, evidence, wait_type),
        losing_thesis=_losing_thesis(signal, conflicts, wait_type),
        invalidation=_invalidation_text(signal, risk_pips),
        entry_plan=(
            f"{direction_text}を取る。勝ち筋が継続する限り次足確定後に実行。"
            if signal != "WAIT"
            else "見送り。動く局面かつ勝てる形が揃うまで入らない。"
        ),
        stop_loss_plan=f"想定逆行幅は約{risk_pips:.1f}pips。これを超えるなら判断失敗として撤退。",
        take_profit_plan=f"第一利確目安は約{reward_pips:.1f}pips。勢いが弱ければ分割利確またはWAIT継続。",
        evidence=evidence,
        conflicts=conflicts,
        judgment_notes=notes,
    )


def _opportunity_score(features: pd.Series, *, model_confidence: float) -> float:
    """動く局面か。これ単体では取引しない。"""
    score = 0.0
    atr = float(features.get("atr_14_pips", 0.0) or 0.0)
    vol20 = float(features.get("volatility_20_pips", 0.0) or 0.0)
    vol96 = float(features.get("volatility_96_pips", 0.0) or 0.0)
    bb_width = float(features.get("bb_width_pips", 0.0) or 0.0)
    adx = float(features.get("adx_14", 0.0) or 0.0)
    trend_1d = abs(float(features.get("trend_1d_pips", 0.0) or 0.0))
    trend_4d = abs(float(features.get("trend_4d_pips", 0.0) or 0.0))

    if atr >= 8:
        score += 0.8
    if vol20 > 0 and vol96 > 0 and vol20 / vol96 >= 1.15:
        score += 1.0
    if bb_width >= 20:
        score += 0.6
    if adx >= 22:
        score += 0.8
    if trend_1d >= 15 or trend_4d >= 40:
        score += 0.8
    if model_confidence >= 0.6:
        score += 0.5
    if int(features.get("bb_above_upper", 0)) == 1 or int(features.get("bb_below_lower", 0)) == 1:
        score += 0.4
    return score


def _exit_plan(features: pd.Series, *, preferred: str) -> tuple[float, float, int]:
    atr = max(float(features.get("atr_14_pips", 0.0) or 0.0), 4.0)
    adx = float(features.get("adx_14", 0.0) or 0.0)
    fib = float(features.get("fib_position_384", 0.5) or 0.5)
    regime_up = int(features.get("regime_up", 0)) == 1
    regime_down = int(features.get("regime_down", 0)) == 1

    # Strong trend: wider stop, bigger target, longer hold.
    if adx >= 25 and ((preferred == "BUY" and regime_up) or (preferred == "SELL" and regime_down)):
        return max(atr * 1.4, 7.0), max(atr * 3.0, 14.0), 16

    # Pullback / retracement area: use balanced risk and enough time for rebound.
    if 0.35 <= fib <= 0.65:
        return max(atr * 1.1, 6.0), max(atr * 2.3, 11.0), 12

    # Range or unclear context: demand faster proof.
    if adx < 18:
        return max(atr * 0.9, 5.0), max(atr * 1.5, 8.0), 6

    # Default: moderate trend/transition.
    return max(atr * 1.2, 6.0), max(atr * 2.2, 10.0), 12


def _edge_score(
    features: pd.Series,
    *,
    evidence: list[Evidence],
    conflicts: list[str],
    model_signal: int,
    model_confidence: float,
    reward_risk: float,
    spread: float,
    atr: float,
) -> float:
    """動く局面の中でも、勝てる形か。ここがAI判断の本命。"""
    score = 0.0
    trend_4d = float(features.get("trend_4d_pips", 0.0) or 0.0)
    rsi = float(features.get("rsi_14", 50.0) or 50.0)
    macd_hist = float(features.get("macd_hist_pips", 0.0) or 0.0)
    fib = float(features.get("fib_position_384", 0.5) or 0.5)
    bb_pos = float(features.get("bb_position", 0.5) or 0.5)
    adx = float(features.get("adx_14", 0.0) or 0.0)

    # 上位足トレンドと押し目/戻りの一致
    if int(features.get("regime_up", 0)) == 1 and 0.35 <= fib <= 0.65 and rsi <= 45 and macd_hist >= -0.5:
        score += 1.5
    if int(features.get("regime_down", 0)) == 1 and 0.35 <= fib <= 0.65 and rsi >= 55 and macd_hist <= 0.5:
        score += 1.5

    # トレンド継続の押し目/戻り
    if trend_4d > 25 and bb_pos < 0.35 and rsi < 45:
        score += 1.0
    if trend_4d < -25 and bb_pos > 0.65 and rsi > 55:
        score += 1.0

    # トレンドが明確で、モデルも同方向
    if adx >= 25 and model_signal == 1 and trend_4d > 0:
        score += 0.8
    if adx >= 25 and model_signal == -1 and trend_4d < 0:
        score += 0.8

    # コストとリスクリワード
    if reward_risk >= 1.6:
        score += 0.8
    if atr > 0 and spread / atr <= 0.12:
        score += 0.5
    if atr > 0 and spread / atr > 0.2:
        score -= 1.2

    # 根拠の厚みと矛盾
    buy_count = sum(1 for item in evidence if item.side == "BUY")
    sell_count = sum(1 for item in evidence if item.side == "SELL")
    if max(buy_count, sell_count) >= 3:
        score += 0.8
    if conflicts:
        score -= 0.8 * len(conflicts)
    if model_confidence >= 0.65:
        score += 0.5
    return score


def _classify_wait(
    *,
    opportunity_score: float,
    edge_score: float,
    preferred_score: float,
    preferred_model_ok: bool,
    model_confidence: float,
    conflicts: list[str],
) -> str:
    if opportunity_score >= 2.0 and edge_score >= 1.5 and preferred_model_ok and model_confidence >= 0.6:
        return "ESCAPE_WAIT"
    if opportunity_score >= 2.0 and edge_score < 2.2:
        return "STRATEGIC_WAIT"
    if opportunity_score < 2.0 and preferred_score < 1.0:
        return "CORRECT_WAIT"
    if conflicts:
        return "CONFLICT_WAIT"
    return "BLIND_WAIT"


def _collect_evidence(features: pd.Series, *, model_signal: int, model_confidence: float) -> list[Evidence]:
    evidence: list[Evidence] = []

    if model_signal == 1:
        evidence.append(Evidence("model_probability", "BUY", model_confidence * 3, "LightGBMはBUY寄り。"))
    elif model_signal == -1:
        evidence.append(Evidence("model_probability", "SELL", model_confidence * 3, "LightGBMはSELL寄り。"))
    else:
        evidence.append(Evidence("model_probability", "WAIT", 2.0, "LightGBMはWAIT寄り。"))

    trend_4d = float(features.get("trend_4d_pips", 0.0) or 0.0)
    trend_10d = float(features.get("trend_10d_pips", 0.0) or 0.0)
    if int(features.get("regime_up", 0)) == 1 or (trend_4d > 20 and trend_10d > 30):
        evidence.append(Evidence("market_regime", "BUY", 2.0, "大きい流れは上向き。"))
    if int(features.get("regime_down", 0)) == 1 or (trend_4d < -20 and trend_10d < -30):
        evidence.append(Evidence("market_regime", "SELL", 2.0, "大きい流れは下向き。"))

    rsi = float(features.get("rsi_14", 50.0) or 50.0)
    if rsi < 35:
        evidence.append(Evidence("rsi", "BUY", 1.0, "RSIは売られすぎ圏。"))
    elif rsi > 65:
        evidence.append(Evidence("rsi", "SELL", 1.0, "RSIは買われすぎ圏。"))

    macd_hist = float(features.get("macd_hist_pips", 0.0) or 0.0)
    if macd_hist > 0:
        evidence.append(Evidence("macd", "BUY", 1.0, "MACDヒストグラムは上向き。"))
    elif macd_hist < 0:
        evidence.append(Evidence("macd", "SELL", 1.0, "MACDヒストグラムは下向き。"))

    bb_position = float(features.get("bb_position", 0.5) or 0.5)
    if bb_position < 0.15:
        evidence.append(Evidence("bollinger", "BUY", 1.0, "ボリンジャー下限付近。"))
    elif bb_position > 0.85:
        evidence.append(Evidence("bollinger", "SELL", 1.0, "ボリンジャー上限付近。"))

    fib_position = float(features.get("fib_position_384", 0.5) or 0.5)
    if 0.38 <= fib_position <= 0.62:
        if trend_4d >= 0:
            evidence.append(Evidence("fibonacci", "BUY", 1.2, "上昇中のフィボ押し目候補帯。"))
        else:
            evidence.append(Evidence("fibonacci", "SELL", 1.2, "下降中のフィボ戻り候補帯。"))

    adx = float(features.get("adx_14", 0.0) or 0.0)
    if adx < 18:
        evidence.append(Evidence("adx", "WAIT", 1.2, "ADXが低く、方向感が弱い。"))
    elif adx > 25:
        evidence.append(Evidence("adx", "BUY" if trend_4d >= 0 else "SELL", 1.0, "ADXが高く、トレンド継続に注意。"))

    spread = float(features.get("spread_pips", 0.0) or 0.0)
    atr = float(features.get("atr_14_pips", 0.0) or 0.0)
    if atr > 0 and spread / atr > 0.18:
        evidence.append(Evidence("cost", "WAIT", 1.5, "スプレッド負担がATRに対して重い。"))

    return evidence


def _find_conflicts(evidence: list[Evidence]) -> list[str]:
    has_buy = any(item.side == "BUY" for item in evidence)
    has_sell = any(item.side == "SELL" for item in evidence)
    has_wait = any(item.side == "WAIT" for item in evidence)
    conflicts = []
    if has_buy and has_sell:
        conflicts.append("BUY材料とSELL材料が同時に出ている。")
    if has_wait and (has_buy or has_sell):
        conflicts.append("方向材料はあるが、見送り材料も出ている。")
    return conflicts


def _market_context(features: pd.Series) -> str:
    if int(features.get("regime_up", 0)) == 1:
        return "上昇レジーム"
    if int(features.get("regime_down", 0)) == 1:
        return "下降レジーム"
    adx = float(features.get("adx_14", 0.0) or 0.0)
    return "レンジ/方向感弱め" if adx < 18 else "転換または不明瞭"


def _winning_thesis(signal: str, market_context: str, evidence: list[Evidence], wait_type: str) -> str:
    if signal == "WAIT":
        if wait_type == "ESCAPE_WAIT":
            return "動く局面と方向は見えているが、勝てる形がまだ足りないため見送る。"
        if wait_type == "STRATEGIC_WAIT":
            return "動く局面だが、押し目/戻り/利幅の条件が揃うまで待つのが勝ち筋。"
        if wait_type == "CORRECT_WAIT":
            return "動かない局面。入らないことが勝ち筋。"
        return "勝ち筋が十分に揃っていないため、取引しないことを勝ち筋とする。"
    strongest = sorted(
        [item for item in evidence if item.side == signal],
        key=lambda item: item.strength,
        reverse=True,
    )[:3]
    reasons = " / ".join(item.reason for item in strongest)
    return f"{market_context}で{signal}材料が優勢。主根拠: {reasons}"


def _losing_thesis(signal: str, conflicts: list[str], wait_type: str) -> str:
    if signal == "WAIT":
        if wait_type == "ESCAPE_WAIT":
            return "負け筋: 条件が揃う前に入れば勝ち逃し。待つこと自体が逃げになるリスクもある。"
        return "無理に入ると根拠不足の負けになりやすい。"
    if conflicts:
        return "負け筋: " + " ".join(conflicts)
    return "負け筋: 反対方向へのブレイク、または根拠にしたトレンド/反発条件の消滅。"


def _invalidation_text(signal: str, risk_pips: float) -> str:
    if signal == "BUY":
        return f"直近押し目を割り込み、約{risk_pips:.1f}pips以上逆行するならBUY根拠を無効化。"
    if signal == "SELL":
        return f"直近戻り高値を上抜き、約{risk_pips:.1f}pips以上逆行するならSELL根拠を無効化。"
    return "勝ち筋が揃うまで無効。動く局面かつ勝てる形が揃わない限り取引しない。"
