from fastapi.testclient import TestClient
from PIL import Image

import backend.main as backend_main


def _make_client():
    backend_main.SESSIONS.clear()
    return TestClient(backend_main.app)


def test_predict_then_report_round_trip(tmp_path):
    client = _make_client()

    img = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), color=(128, 128, 128)).save(img)

    with open(img, "rb") as f:
        pred = client.post(
            "/api/predict",
            files={"file": ("sample.png", f, "image/png")},
            data={"modality": "xray"},
        ).json()

    resp = client.get(f"/api/report/{pred['session_id']}")

    assert resp.status_code == 200
    body = resp.json()
    assert "generated_at" in body
    assert "# xray case report" in body["markdown"]
    assert pred["label"] in body["markdown"]
    assert f"`{pred['session_id']}`" in body["markdown"]


def test_report_for_unknown_session_returns_404():
    client = _make_client()

    resp = client.get("/api/report/does-not-exist")

    assert resp.status_code == 404


def test_report_for_standalone_chat_session_returns_400(monkeypatch):
    monkeypatch.setattr("chat.llm.chat", lambda messages: "ok")
    client = _make_client()

    chat_resp = client.post("/api/chat", data={"question": "hello"})
    session_id = chat_resp.json()["session_id"]

    report_resp = client.get(f"/api/report/{session_id}")

    assert report_resp.status_code == 400
