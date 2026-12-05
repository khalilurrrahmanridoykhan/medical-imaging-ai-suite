"""Natural-language chat over a modality model's prediction, grounded in
that model's real test-set evidence and this specific prediction's
confidence/calibration/visual-explanation data (roadmap Phase 4) rather
than hand-typed performance prose or free-form LLM recall.

Runs the chosen modality's classifier once on the given input, then lets
a local Ollama model answer questions about the prediction. Standalone
chat sessions can also answer questions about image attachments.
"""

from common.evidence import (
    DISCLAIMER,
    GROUNDING_INSTRUCTIONS,
    build_evidence_block,
    load_model_evidence,
)
from router.bootstrap import register_all
from router.registry import MODALITY_REGISTRY

GENERAL_CHAT_PROMPT = (
    "You are a helpful assistant that can answer questions about user-provided images. "
    f"{DISCLAIMER} Do not diagnose conditions or recommend treatment. If an image is "
    "provided, describe only what is visibly present and be clear about uncertainty."
)


def run_prediction(modality: str, input_path: str) -> dict:
    register_all()
    if modality not in MODALITY_REGISTRY:
        raise ValueError(f"Unknown or untrained modality '{modality}'")
    return MODALITY_REGISTRY[modality](input_path)


def build_system_prompt(
    modality: str,
    prediction: dict,
    model_evidence: dict,
    explain_result: dict | None = None,
    localize_result: dict | None = None,
) -> str:
    evidence_block = build_evidence_block(
        modality, prediction, model_evidence, explain_result, localize_result
    )
    uncertainty_note = ""
    if prediction.get("uncertainty_flag") == "review_needed":
        uncertainty_note = (
            "\nThis specific prediction's calibrated confidence fell below this model's "
            "review threshold (see EVIDENCE above) - flag to the user early in your first "
            "reply that this one is lower-confidence than usual and would warrant a second "
            "look, not just when asked."
        )
    return (
        f"You are a plain-language explainer for a {modality} AI model's result.\n"
        f"{evidence_block}\n"
        f"Important: {DISCLAIMER}\n"
        f"{GROUNDING_INSTRUCTIONS}{uncertainty_note}\n"
        "Answer the user's questions about this specific result in clear, simple language, "
        "in whatever language they ask in. You may receive an image attachment and can "
        "describe what is visibly present, but distinguish visual observations from this "
        "model's prediction and the EVIDENCE above. Without an image attachment, do not "
        "claim visual details."
    )


class ChatSession:
    def __init__(self, modality: str | None = None, input_path: str | None = None):
        if modality is None and input_path is None:
            self.modality = None
            self.prediction = None
            self.model_evidence = None
            self.explain_result = None
            self.localize_result = None
            self.explain_image_b64 = None
            self.localize_image_b64 = None
            self.history = [{"role": "system", "content": GENERAL_CHAT_PROMPT}]
            return
        if modality is None or input_path is None:
            raise ValueError("Both modality and input_path are required for prediction chat")
        self.modality = modality
        self.prediction = run_prediction(modality, input_path)
        self.model_evidence = load_model_evidence(modality)
        self.explain_result = None
        self.localize_result = None
        self.explain_image_b64 = None
        self.localize_image_b64 = None
        self.history = [{"role": "system", "content": self._build_system_prompt()}]

    def _build_system_prompt(self) -> str:
        return build_system_prompt(
            self.modality,
            self.prediction,
            self.model_evidence,
            self.explain_result,
            self.localize_result,
        )

    def attach_explain(self, result: dict) -> None:
        """Fold a Grad-CAM result into this session's evidence so every
        later answer is grounded in it too, not just facts known at
        session creation. The heatmap image itself is kept aside (for the
        Phase 5 case report) rather than sent to the text LLM as a giant
        base64 string."""
        self.explain_image_b64 = result.get("heatmap_overlay_png_base64")
        self.explain_result = {
            k: v for k, v in result.items() if k != "heatmap_overlay_png_base64"
        }
        self.history[0] = {"role": "system", "content": self._build_system_prompt()}

    def attach_localize(self, result: dict) -> None:
        """Fold a U-Net segmentation result into this session's evidence
        (see attach_explain for why the mask image is kept aside)."""
        self.localize_image_b64 = result.get("mask_overlay_png_base64")
        self.localize_result = {
            k: v for k, v in result.items() if k != "mask_overlay_png_base64"
        }
        self.history[0] = {"role": "system", "content": self._build_system_prompt()}

    def ask(self, question: str, image: bytes | None = None) -> str:
        from chat.llm import chat as llm_chat

        message = {"role": "user", "content": question}
        if image is not None:
            message["images"] = [image]
        self.history.append(message)
        answer = llm_chat(self.history)
        self.history.append({"role": "assistant", "content": answer})
        return answer
