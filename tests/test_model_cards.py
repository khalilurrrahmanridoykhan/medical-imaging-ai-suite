from scripts.model_cards import render_model_card


def test_render_model_card_includes_real_metrics_and_sections():
    card = render_model_card("xray")

    assert "# Model Card - xray" in card
    assert "Intended use" in card
    assert "Training data" in card
    assert "Architecture" in card
    assert "NORMAL" in card
    assert "Explainability" in card
    assert "Known limitations" in card


def test_render_model_card_includes_localization_section_only_where_applicable():
    ultrasound_card = render_model_card("ultrasound")
    xray_card = render_model_card("xray")

    assert "## Localization" in ultrasound_card
    assert "## Localization" not in xray_card
