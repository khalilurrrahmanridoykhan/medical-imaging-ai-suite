import json

from common.audit import log_event, read_events, sha256_bytes


def test_sha256_bytes_is_deterministic():
    assert sha256_bytes(b"hello") == sha256_bytes(b"hello")
    assert sha256_bytes(b"hello") != sha256_bytes(b"world")


def test_log_event_appends_jsonl(tmp_path):
    log_path = tmp_path / "audit.jsonl"

    entry = log_event("predict", log_path=log_path, modality="xray", label="NORMAL")

    assert log_path.exists()
    lines = log_path.read_text().splitlines()
    assert len(lines) == 1
    on_disk = json.loads(lines[0])
    assert on_disk["event"] == "predict"
    assert on_disk["modality"] == "xray"
    assert on_disk["label"] == "NORMAL"
    assert "timestamp" in on_disk
    assert entry == on_disk


def test_log_event_creates_parent_directory(tmp_path):
    log_path = tmp_path / "nested" / "dir" / "audit.jsonl"

    log_event("predict", log_path=log_path, modality="ct")

    assert log_path.exists()


def test_read_events_filters_by_event_and_modality(tmp_path):
    log_path = tmp_path / "audit.jsonl"
    log_event("predict", log_path=log_path, modality="xray")
    log_event("predict", log_path=log_path, modality="ct")
    log_event("explain", log_path=log_path, modality="xray")

    assert len(read_events(log_path=log_path)) == 3
    assert len(read_events(log_path=log_path, event="predict")) == 2
    assert len(read_events(log_path=log_path, modality="xray")) == 2
    assert len(read_events(log_path=log_path, event="predict", modality="xray")) == 1


def test_read_events_returns_empty_list_for_missing_file(tmp_path):
    assert read_events(log_path=tmp_path / "missing.jsonl") == []


def test_read_events_respects_limit(tmp_path):
    log_path = tmp_path / "audit.jsonl"
    for i in range(5):
        log_event("predict", log_path=log_path, modality="xray", i=i)

    recent = read_events(log_path=log_path, limit=2)
    assert [e["i"] for e in recent] == [3, 4]
