"""
Memory Manager — persists conversations in SQLite (local) or MongoDB (remote).
"""
from __future__ import annotations
import os
import json
import uuid
import sqlite3
from datetime import datetime
from typing import List, Dict, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Base interface
# ─────────────────────────────────────────────────────────────────────────────

class MemoryBackend:
    def save_conversation(self, data: dict) -> str: ...
    def load_conversation(self, conv_id: str) -> Optional[dict]: ...
    def list_conversations(self) -> List[dict]: ...
    def delete_conversation(self, conv_id: str) -> None: ...
    def add_message(self, conv_id: str, role: str, content: str) -> None: ...


# ─────────────────────────────────────────────────────────────────────────────
# SQLite implementation
# ─────────────────────────────────────────────────────────────────────────────

class SQLiteMemory(MemoryBackend):
    def __init__(self, db_path: str = "./data/conversations.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id          TEXT PRIMARY KEY,
                    start_url   TEXT,
                    title       TEXT,
                    created_at  TEXT,
                    updated_at  TEXT,
                    final_report TEXT,
                    metadata    TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT,
                    role            TEXT,
                    content         TEXT,
                    timestamp       TEXT,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
                )
            """)
            conn.commit()

    def save_conversation(self, data: dict) -> str:
        conv_id = data.get("conversation_id") or str(uuid.uuid4())
        now = datetime.now().isoformat()
        with self._conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO conversations
                (id, start_url, title, created_at, updated_at, final_report, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                conv_id,
                data.get("start_url", ""),
                data.get("title", "Untitled Research"),
                data.get("created_at", now),
                now,
                data.get("final_report", ""),
                json.dumps(data.get("metadata", {})),
            ))
            # Save messages (only new ones — identified by position)
            existing = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (conv_id,)
            ).fetchone()[0]
            for msg in data.get("messages", [])[existing:]:
                conn.execute(
                    "INSERT INTO messages (conversation_id, role, content, timestamp) VALUES (?,?,?,?)",
                    (conv_id, msg["role"], msg["content"], now)
                )
            conn.commit()
        return conv_id

    def load_conversation(self, conv_id: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, start_url, title, created_at, updated_at, final_report, metadata "
                "FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if not row:
                return None
            msgs = conn.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
                (conv_id,)
            ).fetchall()
        return {
            "conversation_id": row[0],
            "start_url": row[1],
            "title": row[2],
            "created_at": row[3],
            "updated_at": row[4],
            "final_report": row[5],
            "metadata": json.loads(row[6] or "{}"),
            "messages": [{"role": r[0], "content": r[1]} for r in msgs],
        }

    def list_conversations(self) -> List[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, start_url, title, created_at, updated_at FROM conversations "
                "ORDER BY updated_at DESC"
            ).fetchall()
        return [
            {"id": r[0], "start_url": r[1], "title": r[2],
             "created_at": r[3], "updated_at": r[4]}
            for r in rows
        ]

    def delete_conversation(self, conv_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
            conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            conn.commit()

    def add_message(self, conv_id: str, role: str, content: str) -> None:
        now = datetime.now().isoformat()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, timestamp) VALUES (?,?,?,?)",
                (conv_id, role, content, now)
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id)
            )
            conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# MongoDB implementation
# ─────────────────────────────────────────────────────────────────────────────

class MongoMemory(MemoryBackend):
    def __init__(self, uri: str, db_name: str = "journal_agent", collection: str = "conversations"):
        from pymongo import MongoClient
        self.client = MongoClient(uri)
        self.db = self.client[db_name]
        self.col = self.db[collection]

    def save_conversation(self, data: dict) -> str:
        conv_id = data.get("conversation_id") or str(uuid.uuid4())
        now = datetime.now().isoformat()
        doc = {
            "_id": conv_id,
            "start_url": data.get("start_url", ""),
            "title": data.get("title", "Untitled Research"),
            "created_at": data.get("created_at", now),
            "updated_at": now,
            "final_report": data.get("final_report", ""),
            "messages": data.get("messages", []),
            "metadata": data.get("metadata", {}),
        }
        self.col.replace_one({"_id": conv_id}, doc, upsert=True)
        return conv_id

    def load_conversation(self, conv_id: str) -> Optional[dict]:
        doc = self.col.find_one({"_id": conv_id})
        if not doc:
            return None
        doc["conversation_id"] = doc.pop("_id")
        return doc

    def list_conversations(self) -> List[dict]:
        docs = self.col.find(
            {}, {"_id": 1, "start_url": 1, "title": 1, "created_at": 1, "updated_at": 1}
        ).sort("updated_at", -1)
        return [
            {"id": d["_id"], "start_url": d.get("start_url", ""),
             "title": d.get("title", ""), "created_at": d.get("created_at", ""),
             "updated_at": d.get("updated_at", "")}
            for d in docs
        ]

    def delete_conversation(self, conv_id: str) -> None:
        self.col.delete_one({"_id": conv_id})

    def add_message(self, conv_id: str, role: str, content: str) -> None:
        now = datetime.now().isoformat()
        self.col.update_one(
            {"_id": conv_id},
            {"$push": {"messages": {"role": role, "content": content}},
             "$set": {"updated_at": now}}
        )


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_memory_backend(
    backend: str = "sqlite",
    sqlite_path: str = "./data/conversations.db",
    mongo_uri: str = "",
    mongo_db: str = "journal_agent",
) -> MemoryBackend:
    if backend == "mongodb" and mongo_uri:
        return MongoMemory(uri=mongo_uri, db_name=mongo_db)
    return SQLiteMemory(db_path=sqlite_path)
