"""Append-only audit log of every inference request this suite serves
(roadmap Phase 5), for traceability and compliance review. Never logs
the raw image: only a SHA-256 fingerprint, so a specific request can
still be matched against a file later without storing patient data.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = ROOT / "logs" / "audit.jsonl"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def log_event(event: str, log_path: Path = DEFAULT_LOG_PATH, **fields) -> dict:
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def read_events(
    log_path: Path = DEFAULT_LOG_PATH,
    event: str | None = None,
    modality: str | None = None,
    limit: int | None = None,
) -> list:
    if not log_path.exists():
        return []
    entries = []
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if event is not None and entry.get("event") != event:
            continue
        if modality is not None and entry.get("modality") != modality:
            continue
        entries.append(entry)
    if limit is not None:
        entries = entries[-limit:]
    return entries
