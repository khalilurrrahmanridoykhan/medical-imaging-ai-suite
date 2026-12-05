from chat.assistant import ChatSession
from router.registry import MODALITY_REGISTRY


def test_chat_session_asks_and_tracks_history(monkeypatch, tmp_path):
    MODALITY_REGISTRY.clear()
    MODALITY_REGISTRY["xray"] = lambda path: {"label": "PNEUMONIA", "confidence": 0.93}
    # Don't let run_prediction's register_all() overwrite our stub above.
    monkeypatch.setattr("chat.assistant.register_all", lambda: None)
    monkeypatch.setattr("chat.llm.chat", lambda messages: "This suggests pneumonia.")

    dummy_input = tmp_path / "sample.png"
    dummy_input.write_text("fake")

    session = ChatSession("xray", str(dummy_input))
    assert session.prediction == {"label": "PNEUMONIA", "confidence": 0.93}
    assert "EVIDENCE" in session.history[0]["content"]
    assert "PNEUMONIA" in session.history[0]["content"]

    answer = session.ask("What does this mean?")

    assert answer == "This suggests pneumonia."
    assert session.history[-2] == {"role": "user", "content": "What does this mean?"}
    assert session.history[-1] == {"role": "assistant", "content": answer}


def test_unknown_modality_raises(monkeypatch, tmp_path):
    MODALITY_REGISTRY.clear()
    monkeypatch.setattr("chat.assistant.register_all", lambda: None)

    dummy_input = tmp_path / "sample.png"
    dummy_input.write_text("fake")

    try:
        ChatSession("not-a-modality", str(dummy_input))
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_standalone_chat_forwards_image_to_llm(monkeypatch):
    seen = {}

    def fake_chat(messages):
        # Snapshot now: `messages` is ChatSession.history itself, which
        # ask() appends the assistant's reply to right after this returns.
        seen["messages"] = list(messages)
        return "The image shows a sample."

    monkeypatch.setattr("chat.llm.chat", fake_chat)

    session = ChatSession()
    answer = session.ask("What is in this image?", b"image bytes")

    assert answer == "The image shows a sample."
    assert seen["messages"][-1] == {
        "role": "user",
        "content": "What is in this image?",
        "images": [b"image bytes"],
    }


def test_chat_requires_both_prediction_arguments():
    try:
        ChatSession("xray")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_attach_explain_folds_new_evidence_into_system_prompt(monkeypatch, tmp_path):
    MODALITY_REGISTRY.clear()
    MODALITY_REGISTRY["xray"] = lambda path: {"label": "PNEUMONIA", "confidence": 0.93}
    monkeypatch.setattr("chat.assistant.register_all", lambda: None)

    dummy_input = tmp_path / "sample.png"
    dummy_input.write_text("fake")
    session = ChatSession("xray", str(dummy_input))
    assert "Visual explanation" not in session.history[0]["content"]

    session.attach_explain({"target_class": "PNEUMONIA", "limitation": "Grad-CAM caveat."})

    assert "Visual explanation" in session.history[0]["content"]
    assert "Grad-CAM caveat." in session.history[0]["content"]


def test_attach_localize_folds_new_evidence_into_system_prompt(monkeypatch, tmp_path):
    MODALITY_REGISTRY.clear()
    MODALITY_REGISTRY["xray"] = lambda path: {"label": "PNEUMONIA", "confidence": 0.93}
    monkeypatch.setattr("chat.assistant.register_all", lambda: None)

    dummy_input = tmp_path / "sample.png"
    dummy_input.write_text("fake")
    session = ChatSession("xray", str(dummy_input))

    session.attach_localize({"lesion_area_fraction": 0.1, "limitation": "U-Net caveat."})

    assert "Lesion localization" in session.history[0]["content"]
    assert "U-Net caveat." in session.history[0]["content"]


def test_attach_explain_stores_image_separately_from_text_evidence(monkeypatch, tmp_path):
    MODALITY_REGISTRY.clear()
    MODALITY_REGISTRY["xray"] = lambda path: {"label": "PNEUMONIA", "confidence": 0.93}
    monkeypatch.setattr("chat.assistant.register_all", lambda: None)

    dummy_input = tmp_path / "sample.png"
    dummy_input.write_text("fake")
    session = ChatSession("xray", str(dummy_input))

    session.attach_explain(
        {
            "target_class": "PNEUMONIA",
            "limitation": "caveat",
            "heatmap_overlay_png_base64": "hugebase64string",
        }
    )

    assert session.explain_image_b64 == "hugebase64string"
    assert "heatmap_overlay_png_base64" not in session.explain_result
    assert "hugebase64string" not in session.history[0]["content"]


def test_attach_localize_stores_image_separately_from_text_evidence(monkeypatch, tmp_path):
    MODALITY_REGISTRY.clear()
    MODALITY_REGISTRY["xray"] = lambda path: {"label": "PNEUMONIA", "confidence": 0.93}
    monkeypatch.setattr("chat.assistant.register_all", lambda: None)

    dummy_input = tmp_path / "sample.png"
    dummy_input.write_text("fake")
    session = ChatSession("xray", str(dummy_input))

    session.attach_localize(
        {"lesion_area_fraction": 0.1, "mask_overlay_png_base64": "hugemaskbase64"}
    )

    assert session.localize_image_b64 == "hugemaskbase64"
    assert "mask_overlay_png_base64" not in session.localize_result
    assert "hugemaskbase64" not in session.history[0]["content"]


def test_uncertainty_flag_adds_early_warning_instruction(monkeypatch, tmp_path):
    MODALITY_REGISTRY.clear()
    MODALITY_REGISTRY["xray"] = lambda path: {
        "label": "NORMAL",
        "confidence": 0.96,
        "calibrated_confidence": 0.9,
        "uncertainty_flag": "review_needed",
    }
    monkeypatch.setattr("chat.assistant.register_all", lambda: None)

    dummy_input = tmp_path / "sample.png"
    dummy_input.write_text("fake")
    session = ChatSession("xray", str(dummy_input))

    assert "flag to the user early" in session.history[0]["content"]
