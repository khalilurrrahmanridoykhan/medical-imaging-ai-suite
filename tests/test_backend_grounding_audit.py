from functools import partial

from fastapi.testclient import TestClient
from PIL import Image

import backend.main as backend_main
from common.audit import log_event as real_log_event
from common.audit import read_events


def test_chat_logs_numeric_consistency_for_a_grounded_answer(tmp_path, monkeypatch):
    log_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr("backend.main.log_event", partial(real_log_event, log_path=log_path))
    backend_main.SESSIONS.clear()
    client = TestClient(backend_main.app)

    img = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), color=(128, 128, 128)).save(img)
    with open(img, "rb") as f:
        pred = client.post(
            "/api/predict",
            files={"file": ("sample.png", f, "image/png")},
            data={"modality": "xray"},
        ).json()

    session = backend_main.SESSIONS[pred["session_id"]]
    # Use a real number straight from this session's own evidence, so a
    # correct, grounded answer should score consistency_rate == 1.0.
    grounded_number = str(round(pred["confidence"], 4))
    monkeypatch.setattr("chat.llm.chat", lambda messages: f"Confidence was {grounded_number}.")

    client.post("/api/chat", data={"session_id": pred["session_id"], "question": "How confident?"})

    entries = read_events(log_path=log_path, event="chat")
    assert len(entries) == 1
    assert entries[0]["numeric_consistency_rate"] == 1.0
    assert entries[0]["numeric_claims"] == 1


def test_chat_logs_low_consistency_for_a_fabricated_number(tmp_path, monkeypatch):
    log_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr("backend.main.log_event", partial(real_log_event, log_path=log_path))
    backend_main.SESSIONS.clear()
    client = TestClient(backend_main.app)

    img = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), color=(128, 128, 128)).save(img)
    with open(img, "rb") as f:
        pred = client.post(
            "/api/predict",
            files={"file": ("sample.png", f, "image/png")},
            data={"modality": "xray"},
        ).json()

    monkeypatch.setattr(
        "chat.llm.chat", lambda messages: "This model is 12.3% accurate in all cases."
    )

    client.post("/api/chat", data={"session_id": pred["session_id"], "question": "How good is this?"})

    entries = read_events(log_path=log_path, event="chat")
    assert entries[0]["numeric_consistency_rate"] == 0.0
