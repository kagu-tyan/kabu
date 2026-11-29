"""Append-only, causal self-improvement memory for simulated traders.

No order execution, strategy rules or model training. All learned claims are
hypotheses; the trader decides whether they apply. One optional learning call
per decision plus one final review, accounted for separately by the caller.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from uuid import uuid4


def stamp(value):
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def before(value, cutoff):
    t, c = stamp(value), stamp(cutoff)
    return t is not None and c is not None and t < c


def bar_close(value):
    t = stamp(value)
    return (t + timedelta(minutes=15)).isoformat() if t is not None else None


def causal_bank(memories, directory, cutoff, *, research_digest=None, selection_digest=None):
    """Conservatively admit only completely finished, compatible old replays.

    Old logs may themselves have used noncausal memory. This is not a clean
    out-of-sample certification. No raw future outcomes enter the new packet.
    """
    allowed = set()
    for path in Path(directory).glob("*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if research_digest and row.get("research_candles_sha256") != research_digest:
                continue
            if row.get("data_role") == "selection" and (
                not selection_digest or row.get("replay_candles_sha256") != selection_digest
            ):
                continue
            if row.get("data_role") not in ("research", "selection"):
                continue
            end = row.get("processed_through_known_at") or bar_close(row.get("processed_through_bar"))
            if before(end, cutoff):
                allowed.add(path.stem)
        except (OSError, ValueError, TypeError):
            continue
    return [m for m in memories if str(m.get("memory_id", "")).split(":")[0] in allowed
            and before(m.get("known_at"), cutoff)]


def short(value, n=600):
    return value[:n] if isinstance(value, str) else ""


def items(value):
    return value if isinstance(value, list) else []


def search_experience(memories, query):
    """Model-selected filters and terms, not an automatic direction gate."""
    if not isinstance(query, dict):
        return []
    action = query.get("action")
    label = query.get("outcome_label")
    terms = [str(t).lower()[:80] for t in items(query.get("terms"))[:8] if isinstance(t, str) and t.strip()]
    try:
        limit = max(1, min(20, int(query.get("limit", 8))))
    except (ValueError, TypeError, OverflowError):
        limit = 8
    ranked = []
    seen = set()
    for m in memories:
        if action in ("BUY", "SELL", "WAIT") and m.get("action") != action:
            continue
        if isinstance(label, str) and label not in ("", "any") and m.get("outcome_label") != label:
            continue
        if not m.get("outcome"):
            continue
        context = m.get("context") or {}
        outcome = m.get("outcome") or {}
        key = (m.get("known_at"), m.get("action"), outcome.get("type"))
        if key in seen:
            continue
        seen.add(key)
        row = {k: m.get(k) for k in ("memory_id", "known_at", "action", "outcome_label", "outcome", "forecast")}
        row["context"] = context
        row["market_read"] = short(m.get("market_read"), 400)
        row["reason"] = short(m.get("reason"), 400)
        haystack = json.dumps(row, ensure_ascii=False).lower()
        score = sum(t in haystack for t in terms)
        if terms and not score:
            continue
        ranked.append((score, str(m.get("known_at")), row))
    ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [r for _, _, r in ranked[:limit]]


LEARN_PROMPT = """あなたは利益を積み重ねるトレーダー自身の学習回路。
成功から勝ち方を学び、失敗から改善方法を学べ。過去の経験から使える知識を獲得し、現在の相場で活用せよ。
方向、値幅、入る位置、保有、退出の何が利益や損失につながったかを考え、次の判断で使える具体的な知識に変えよ。
似た相場の成功と失敗の違いを知りたいときは、自分で経験を検索せよ。検索結果は次の判断と学習に渡る。
結果を受けて知識を更新し続けよ。記録や比較を目的にせず、得た知識と次にどう活かすかを優先する。
実行損益と代替行動の結果は区別する。side-signed pipsの正はその方向に有利。未確定の結果や未来の情報は使わない。
JSONのみ:
{"assessments":[{"evidence_id":"入力のID","task_ids":["既存ID"],"applied":"実際に活かした知識",
"evaluation":"成功・失敗の原因と得た知識","next_step":"次の判断でどう改善するか"}],
"updates":[{"task_id":"既存IDまたは短い新規ID","issue":"自分の弱点",
"hypothesis":"具体的な改善方法","test":"次の実践で確認する点","status":"testing|supported|revising|retired",
"lesson":"得た実用的な知識と使える相場の特徴","evidence_ids":["入力のIDまたは検索結果memory_id"]}],
"search":{"terms":["任意の検索語"],"action":"any|BUY|SELL|WAIT","outcome_label":"anyまたはラベル","limit":8},
"next_focus":"次の判断に活かす具体的な知識"}。
新しく確定した取引を個別に評価し、見送り・予測・退出後の値動きからも学べ。watch_planの呼び出し結果から、狙った価格やタイミング、待ち方も改善せよ。plan_executionでは前回の予定と実際の判断を比較し、計画変更が妥当だったかを後から確定した取引・WAIT・予測の結果と照合せよ。結果が未確定なら利益改善を断定しない。
更新は最大4件。同じ課題は同じtask_idを使い、未解決の課題を引き継ぐ。
statusは知識の現状を表す内部ラベル。得た知識は確度に応じて活用し、結果から修正する。"""


DECISION_GUIDANCE = """core_memoryは自分が経験から得た知識と改善方法であり、固定の売買条件ではない。
今の相場に役立つ知識を自分で選び、売買判断に活かせ。
通常の取引JSONに任意で core_application={"task_ids":["ID"],"method":"今回活かした知識と具体的な使い方"}
および core_search={"terms":["検索語"],"action":"any","outcome_label":"any","limit":8} を追加できる。
検索は次の判断で利用できる。取引の正規フィールドと制約はそのまま守る。"""


class CoreMemory:
    def __init__(self, directory, cutoff, memories, learn, *, scope, max_calls):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cutoff = cutoff
        self.memories = memories
        self.learn = learn
        self.scope = scope
        self.max_calls = max_calls
        self.run_id = uuid4().hex
        self.calls = 0
        self.history = []
        self.decisions = {}
        self.evidence = {}
        self.assessed = set()
        self.search_results = []
        self.next_focus = ""
        self.errors = []
        self.tasks = {}
        self.task_history = {}
        self.task_assessments = {}
        self.previous_assessments = []
        old = []
        for path in self.directory.glob("*.json"):
            try:
                event = json.loads(path.read_text(encoding="utf-8"))
                if event.get("scope") == scope and before(event.get("known_at"), cutoff):
                    old.append(event)
            except (OSError, ValueError, TypeError):
                continue
        old.sort(key=lambda x: (stamp(x["known_at"]), x.get("run_id", ""), x.get("sequence", 0), x.get("event_id", "")))
        for event in old:
            self._apply(event)
        self.initial_task_count = len(self.tasks)

    def _apply(self, event):
        for update in event.get("updates", []):
            key = update["task_id"]
            self.tasks[key] = update
            self.task_history.setdefault(key, []).append({
                "known_at": event["known_at"], "event_id": event["event_id"],
                "status": update["status"], "lesson": update["lesson"],
                "evidence_ids": update["evidence_ids"],
            })
        for assessment in event.get("assessments", []):
            fact = next((v for v in event.get("evidence", []) if v.get("evidence_id") == assessment["evidence_id"]), {})
            outcome = {"type": fact.get("type"), "pnl_yen": fact.get("pnl_yen"), "side": fact.get("side"),
                       "exit_reason": fact.get("exit_reason")}
            row = {"known_at": event["known_at"], "assessment": assessment, "observed_outcome": outcome}
            for key in assessment.get("task_ids", []):
                self.task_assessments.setdefault(key, []).append(row)
        if event.get("assessments"):
            self.previous_assessments = event["assessments"]
        if "search_results" in event:
            self.search_results = event["search_results"]
        if event.get("next_focus"):
            self.next_focus = event["next_focus"]

    def _snapshot(self):
        # All task revisions remain on disk. Recent active tasks take priority
        # in bounded model context, with their last two revisions.
        keys = sorted(self.tasks, key=lambda k: (
            self.tasks[k]["status"] != "retired",
            self.task_history[k][-1]["known_at"]), reverse=True)
        return [{"task": self.tasks[k], "recent_revisions": self.task_history[k][-2:],
                 "assessment_count": len(self.task_assessments.get(k, [])),
                 "recent_assessments": self.task_assessments.get(k, [])[-3:]}
                for k in keys[:20]]

    def _add_trade(self, t):
        key = "trade:" + str(t.get("entry_index"))
        if key in self.evidence:
            return
        original = t.get("original_decision") or {}
        entry_time = original.get("known_at")
        exit_time = t.get("exit_known_at") or bar_close(t.get("exit_bar"))
        applications = [v for k, v in self.decisions.items()
                        if before(entry_time, k) and before(k, exit_time)]
        self.evidence[key] = {
            "evidence_id": self.run_id + ":" + key, "type": "executed_trade",
            "entry_bar": t.get("entry_bar"), "exit_bar": t.get("exit_bar"),
            "side": "BUY" if t.get("side") == 1 else "SELL",
            "entry_price": t.get("entry_price"), "exit_price": t.get("exit_price"),
            "pnl_yen": t.get("pnl_yen"), "exit_reason": t.get("exit_reason"),
            "reflection": t.get("reflection"), "entry_context": t.get("entry_context"),
            "entry_reason": original.get("reason"), "entry_forecast": original.get("forecast"),
            "entry_watch_plan": original.get("watch_plan"), "entry_wake": original.get("minute_monitor"),
            "entry_application": self.decisions.get(original.get("known_at")),
            "management_applications": applications,
        }

    def _add_review(self, kind, row, key):
        if not isinstance(row, dict):
            return
        name = kind + ":" + str(key)
        if name in self.evidence:
            return
        self.evidence[name] = {"evidence_id": self.run_id + ":" + name,
                               "type": kind, "result": row}

    def _observe(self, trades, waits, forecasts, exits):
        for t in trades:
            self._add_trade(t)
        for r in waits:
            if r.get("status") == "completed":
                self._add_review("wait_shadow", r, r.get("origin_index"))
        for r in forecasts:
            self._add_review("forecast", r, r.get("forecast_index", r.get("index")))
        for r in exits:
            if r.get("status") == "completed":
                self._add_review("post_exit", r, r.get("entry_index"))

    def _review(self, known_at, context=None, *, initial=False):
        pending = [v for v in self.evidence.values() if v["evidence_id"] not in self.assessed]
        if (not pending and not initial) or self.calls >= self.max_calls:
            return
        # Never drop a closed trade in favor of a forecast or shadow.
        pending.sort(key=lambda v: v["type"] != "executed_trade")
        pending = pending[:32]
        payload = {"known_at": known_at, "current_context": context,
                   "core_tasks": self._snapshot(), "new_evidence": pending,
                   "previous_focus": self.next_focus, "previous_assessments": self.previous_assessments,
                   "self_requested_experience": self.search_results,
                   "available_outcome_labels": ["win_executed", "loss_executed",
                       "direction_ok_timing_loss", "win_wait_buy", "win_wait_sell", "loss_wait"],
                   "search_note": "Terms match text or context fields; empty terms search by action/label."}
        self.calls += 1
        try:
            raw = self.learn(LEARN_PROMPT, payload)
            if not isinstance(raw, dict):
                raise ValueError("core review must be a JSON object")
            evidence_ids = {v["evidence_id"] for v in pending}
            allowed_ids = evidence_ids | {r["memory_id"] for r in self.search_results}
            assessments = []
            for a in items(raw.get("assessments")):
                if not isinstance(a, dict) or a.get("evidence_id") not in evidence_ids:
                    continue
                if not short(a.get("evaluation")):
                    continue
                assessments.append({"evidence_id": a["evidence_id"],
                    "task_ids": [short(k, 80) for k in items(a.get("task_ids"))[:10] if isinstance(k, str)],
                    "applied": short(a.get("applied")), "evaluation": short(a.get("evaluation")),
                    "next_step": short(a.get("next_step"))})
            updates = []
            for u in items(raw.get("updates"))[:4]:
                if not isinstance(u, dict):
                    continue
                key = short(u.get("task_id"), 80).strip()
                issue, hypothesis = short(u.get("issue")), short(u.get("hypothesis"))
                test = short(u.get("test"))
                if not key or not issue or not hypothesis or not test:
                    continue
                refs = list(dict.fromkeys(v for v in items(u.get("evidence_ids"))
                                         if isinstance(v, str) and v in allowed_ids))[:20]
                status = u.get("status")
                if status not in ("testing", "supported", "revising", "retired") or not refs:
                    status = "testing"
                updates.append({"task_id": key, "issue": issue, "hypothesis": hypothesis,
                                "test": test, "status": status, "lesson": short(u.get("lesson")),
                                "evidence_ids": refs})
            query = raw.get("search")
            found = search_experience(self.memories, query)
            event_id = uuid4().hex
            event = {"event_id": event_id, "run_id": self.run_id, "scope": self.scope,
                     "known_at": known_at, "sequence": self.calls, "evidence": pending, "assessments": assessments,
                     "updates": updates, "next_focus": short(raw.get("next_focus")),
                     "search_query": query if isinstance(query, dict) else None,
                     "search_results": found}
            # Unique immutable files, atomic publication. Concurrent workers
            # never overwrite each other's observations or revisions.
            dest = self.directory / (event_id + ".json")
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(event, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            temp.replace(dest)
            self.history.append(event)
            self._apply(event)
            self.assessed.update(a["evidence_id"] for a in assessments)
            self.search_results = found
        except Exception as exc:
            self.errors.append({"known_at": known_at, "stage": "learning", "error_type": type(exc).__name__})

    def prepare(self, packet):
        for d in packet.get("recent_thoughts", []):
            if d.get("known_at") in self.decisions:
                self.decisions[d["known_at"]]["validated_action"] = d.get("action")
                if d.get("plan_review") and (d.get("minute_monitor") or {}).get("previous_plan"):
                    self._add_review("plan_execution", {"known_at": d["known_at"],
                        "wake": d["minute_monitor"], "action": d.get("action"),
                        "plan_review": d["plan_review"], "next_plan": d.get("watch_plan")},
                        d["known_at"])
        feedback = packet.get("forecast_feedback") or {}
        self._observe(packet.get("related_closed_trades", []),
                      (packet.get("wait_learning") or {}).get("newly_available", []),
                      feedback.get("newly_resolved", []),
                      (packet.get("post_exit_learning") or {}).get("newly_available", []))
        wake = packet.get("minute_monitor")
        if wake and wake.get("previous_plan"):
            self._add_review("watch_plan", {**wake, "known_at": packet["known_at"], "current_mid": packet["current_mid"],
                             "previous_decision": (packet.get("recent_thoughts") or [None])[-1]}, packet["known_at"])
        self._review(packet["known_at"], packet.get("context"), initial=self.calls == 0)
        return {**packet, "core_memory": {"guidance": DECISION_GUIDANCE,
                  "tasks": self._snapshot(), "next_focus": self.next_focus,
                  "self_requested_experience": self.search_results,
                  "last_assessments": self.previous_assessments}}

    def record_decision(self, known_at, raw):
        if not isinstance(raw, dict):
            return
        a = raw.get("core_application")
        a = a if isinstance(a, dict) else {}
        self.decisions[known_at] = {"known_at": known_at, "model_action": raw.get("action"),
             "task_ids": [k for k in items(a.get("task_ids"))[:10] if isinstance(k, str) and k in self.tasks],
             "method": short(a.get("method")), "focus_at_decision": self.next_focus}
        if isinstance(raw.get("core_search"), dict):
            self.search_results = search_experience(self.memories, raw["core_search"])
            self.decisions[known_at]["search_query"] = raw["core_search"]
            self.decisions[known_at]["search_result_ids"] = [r["memory_id"] for r in self.search_results]

    def finish(self, result):
        for d in result.get("journal", []):
            if d.get("event") == "decision" and d.get("known_at") in self.decisions:
                self.decisions[d["known_at"]]["validated_action"] = d.get("action")
                if d.get("plan_review") and (d.get("minute_monitor") or {}).get("previous_plan"):
                    self._add_review("plan_execution", {"known_at": d["known_at"],
                        "wake": d["minute_monitor"], "action": d.get("action"),
                        "plan_review": d["plan_review"], "next_plan": d.get("watch_plan")},
                        d["known_at"])
                d["core_application"] = self.decisions[d["known_at"]]
        self._observe(result.get("trades", []), result.get("wait_reviews", []),
                      [r for r in result.get("forecasts", []) if r.get("status") == "scored"],
                      result.get("post_exit_reviews", []))
        end = result.get("processed_through_known_at") or bar_close(result.get("processed_through_bar"))
        if end:
            self._review(end)
        return {"enabled": True, "run_id": self.run_id, "scope": self.scope,
                "start_cutoff": self.cutoff, "eligible_experiences": len(self.memories),
                "initial_task_count": self.initial_task_count, "learning_calls": self.calls,
                "learning_call_budget": self.max_calls, "tasks": self._snapshot(),
                "total_task_count": len(self.tasks), "learning_history": self.history,
                "applications": list(self.decisions.values()), "errors": self.errors,
                "unassessed_evidence": [v for v in self.evidence.values()
                                        if v["evidence_id"] not in self.assessed]}
