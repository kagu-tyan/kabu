"""Durable fail-closed journal for demo broker operations."""
import json
import os
import sqlite3
from datetime import datetime, timezone

class DemoOrderJournal:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=10, isolation_level=None)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS intents (id INTEGER PRIMARY KEY, created TEXT NOT NULL, request TEXT NOT NULL, result TEXT, evidence TEXT, status TEXT NOT NULL)")
        self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_pending ON intents(status) WHERE status='pending'")

    def begin(self, request):
        cursor = self.db.execute("INSERT INTO intents(created,request,status) VALUES(?,?,'pending')",
            (datetime.now(timezone.utc).isoformat(), json.dumps(request, allow_nan=False)))
        return cursor.lastrowid

    def pending(self):
        return self.db.execute("SELECT id,request,result FROM intents WHERE status='pending'").fetchone()

    def record_result(self, intent_id, result):
        cursor = self.db.execute("UPDATE intents SET result=? WHERE id=? AND status='pending'",
            (json.dumps(result, allow_nan=False), intent_id))
        if cursor.rowcount != 1:
            raise RuntimeError("Missing pending intent")

    def reconcile(self, intent_id, evidence):
        # Caller must independently verify broker deals and positions.
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("Broker evidence required")
        cursor = self.db.execute("UPDATE intents SET evidence=?,status='reconciled' WHERE id=? AND status='pending'",
            (json.dumps(evidence, allow_nan=False), intent_id))
        if cursor.rowcount != 1:
            raise RuntimeError("Missing pending intent")

    def close(self):
        self.db.close()
