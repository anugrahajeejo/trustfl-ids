"""Unified storage layer: MongoDB when configured & reachable, with automatic JSON fallback."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from threading import Lock
import uuid

ROOT = Path(__file__).resolve().parents[1]
LOCAL_STORE = ROOT / "backend" / "local_store"
MONGO_URI = os.getenv("MONGO_URI", "")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "trustfl_ids")

_lock = Lock()
_mongo_db = None
_mongo_checked = False


def _get_mongo_db():
    global _mongo_db, _mongo_checked
    if _mongo_checked:
        return _mongo_db
    _mongo_checked = True
    uri = MONGO_URI or "mongodb://localhost:27017"
    if not os.getenv("MONGO_URI"):
        # Avoid blocking startup on Windows when Docker/MongoDB isn't configured
        return None
    try:
        from pymongo import MongoClient  # type: ignore

        client = MongoClient(uri, serverSelectionTimeoutMS=1500)
        client.admin.command("ping")
        _mongo_db = client[MONGO_DB_NAME]
        return _mongo_db
    except Exception:
        return None


def backend_status() -> dict:
    db = _get_mongo_db()
    if db is not None:
        return {"engine": "mongodb", "connected": True, "database": MONGO_DB_NAME}
    return {
        "engine": "local_json_fallback",
        "connected": True,
        "path": str(LOCAL_STORE.relative_to(ROOT)),
        "note": "Set MONGO_URI (or run docker-compose) to switch seamlessly to MongoDB.",
    }


def _json_path(collection: str) -> Path:
    LOCAL_STORE.mkdir(parents=True, exist_ok=True)
    return LOCAL_STORE / f"{collection}.json"


def _read_local(collection: str) -> list[dict]:
    path = _json_path(collection)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_local(collection: str, items: list[dict]):
    path = _json_path(collection)
    path.write_text(json.dumps(items, indent=2), encoding="utf-8")


def list_documents(collection: str, limit: int = 200) -> list[dict]:
    db = _get_mongo_db()
    if db is not None:
        docs = list(db[collection].find({}, {"_id": 0}).sort("timestamp", -1).limit(limit))
        return docs
    with _lock:
        items = _read_local(collection)
    items.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
    return items[:limit]


def insert_document(collection: str, doc: dict) -> dict:
    record = dict(doc)
    record.setdefault("id", str(uuid.uuid4()))
    record.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    db = _get_mongo_db()
    if db is not None:
        db[collection].insert_one(dict(record))
        return record
    with _lock:
        items = _read_local(collection)
        items.append(record)
        if len(items) > 500:
            items = items[-500:]
        _write_local(collection, items)
    return record


def update_alert_ack(alert_id: str, acknowledged: bool = True) -> dict | None:
    db = _get_mongo_db()
    if db is not None:
        db["alerts"].update_one(
            {"alert_id": alert_id},
            {"$set": {"acknowledged": acknowledged}},
        )
        return db["alerts"].find_one({"alert_id": alert_id}, {"_id": 0})
    with _lock:
        items = _read_local("alerts")
        updated = None
        for item in items:
            if item.get("alert_id") == alert_id or item.get("id") == alert_id:
                item["acknowledged"] = acknowledged
                updated = dict(item)
                break
        if updated is not None:
            _write_local("alerts", items)
        return updated


def clear_collection(collection: str):
    db = _get_mongo_db()
    if db is not None:
        db[collection].delete_many({})
        return
    with _lock:
        _write_local(collection, [])


def seed_alerts_from_trustfl():
    """Populate initial alerts from saved TrustFL isolation JSON files if store is empty."""
    existing = list_documents("alerts", limit=10)
    if existing:
        return
    trustfl_dir = ROOT / "results" / "trustfl"
    if not trustfl_dir.exists():
        return
    for path in sorted(trustfl_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for alert in data.get("alerts", []):
                insert_document("alerts", alert)
        except Exception:
            continue
