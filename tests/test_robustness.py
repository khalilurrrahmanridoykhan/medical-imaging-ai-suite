"""Phase 5 robustness checks: corrupted input, missing/invalid modality,
and other failure modes the roadmap explicitly calls out for this phase
("Latency, memory use, failure handling, missing modality ও corrupted
input test করো"). These hit the real FastAPI app - no mocked models -
to confirm bad input fails cleanly with an HTTP error, not a crash, and
that the failure still gets audited.
"""

from functools import partial

from fastapi.testclient import TestClient

import backend.main as backend_main
from common.audit import log_event as real_log_event
from common.audit import read_events


def _make_client():
    backend_main.SESSIONS.clear()
    return TestClient(backend_main.app)


def test_predict_rejects_unknown_modality():
    client = _make_client()

    resp = client.post(
        "/api/predict",
        files={"file": ("x.png", b"\x89PNG fake", "image/png")},
        data={"modality": "not-a-real-modality"},
    )

    assert resp.status_code == 400


def test_predict_requires_modality_field():
    client = _make_client()

    resp = client.post("/api/predict", files={"file": ("x.png", b"data", "image/png")})

    assert resp.status_code == 422


def test_predict_requires_file_field():
    client = _make_client()

    resp = client.post("/api/predict", data={"modality": "xray"})

    assert resp.status_code == 422


def test_predict_on_corrupted_image_fails_cleanly_and_is_audited(tmp_path, monkeypatch):
    log_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr("backend.main.log_event", partial(real_log_event, log_path=log_path))
    client = _make_client()

    resp = client.post(
        "/api/predict",
        files={"file": ("corrupt.png", b"this is not a real png file at all", "image/png")},
        data={"modality": "xray"},
    )

    assert resp.status_code == 500
    assert "Prediction failed" in resp.json()["detail"]

    entries = read_events(log_path=log_path, event="predict")
    assert any(e.get("error") for e in entries)


def test_explain_on_corrupted_image_fails_cleanly(tmp_path, monkeypatch):
    client = _make_client()

    resp = client.post(
        "/api/explain",
        files={"file": ("corrupt.png", b"garbage bytes, not an image", "image/png")},
        data={"modality": "mri"},
    )

    assert resp.status_code == 500


def test_explain_rejects_unknown_modality():
    client = _make_client()

    resp = client.post(
        "/api/explain",
        files={"file": ("x.png", b"data", "image/png")},
        data={"modality": "not-a-real-modality"},
    )

    assert resp.status_code == 400
    assert "not-a-real-modality" in resp.json()["detail"]


def test_localize_rejects_modality_without_segmentation():
    client = _make_client()

    resp = client.post(
        "/api/localize",
        files={"file": ("x.png", b"data", "image/png")},
        data={"modality": "xray"},
    )

    assert resp.status_code == 400


def test_chat_rejects_unsupported_image_content_type(monkeypatch):
    monkeypatch.setattr("chat.llm.chat", lambda messages: "ok")
    client = _make_client()

    resp = client.post(
        "/api/chat",
        data={"question": "what is this?"},
        files={"image": ("x.gif", b"gif bytes", "image/gif")},
    )

    assert resp.status_code == 415


def test_chat_rejects_oversized_image(monkeypatch):
    monkeypatch.setattr("chat.llm.chat", lambda messages: "ok")
    client = _make_client()

    oversized = b"0" * (10 * 1024 * 1024 + 10)
    resp = client.post(
        "/api/chat",
        data={"question": "what is this?"},
        files={"image": ("x.png", oversized, "image/png")},
    )

    assert resp.status_code == 413


def test_chat_with_unknown_session_id_returns_404():
    client = _make_client()

    resp = client.post(
        "/api/chat", data={"question": "hi", "session_id": "does-not-exist"}
    )

    assert resp.status_code == 404
