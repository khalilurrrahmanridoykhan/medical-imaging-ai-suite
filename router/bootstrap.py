"""Import each implemented modality's infer module and register it.

Modalities not built yet (see README roadmap) are skipped silently so the
CLI keeps working as phases land one at a time.
"""

from router.registry import register, register_explain, register_localize


def register_all() -> None:
    try:
        from modalities.xray.infer import explain as xray_explain
        from modalities.xray.infer import predict as xray_predict

        register("xray", xray_predict)
        register_explain("xray", xray_explain)
    except ImportError:
        pass

    try:
        from modalities.ct.infer import explain as ct_explain
        from modalities.ct.infer import predict as ct_predict

        register("ct", ct_predict)
        register_explain("ct", ct_explain)
        # Integrated Gradients, not Grad-CAM: a 3-D volume has no 2-D conv
        # grid for Grad-CAM's hook (roadmap Phase 1 follow-up).
    except ImportError:
        pass

    try:
        from modalities.mri.infer import explain as mri_explain
        from modalities.mri.infer import predict as mri_predict

        register("mri", mri_predict)
        register_explain("mri", mri_explain)
    except ImportError:
        pass

    try:
        from modalities.ultrasound.infer import explain as ultrasound_explain
        from modalities.ultrasound.infer import predict as ultrasound_predict

        register("ultrasound", ultrasound_predict)
        register_explain("ultrasound", ultrasound_explain)
    except ImportError:
        pass

    try:
        from localization.ultrasound_unet.infer import segment as ultrasound_segment

        register_localize("ultrasound", ultrasound_segment)
        # Raises FileNotFoundError at call time, not here, if the U-Net
        # hasn't been trained yet (python -m localization.ultrasound_unet.train).
    except ImportError:
        pass

    try:
        from modalities.ecg.infer import explain as ecg_explain
        from modalities.ecg.infer import predict as ecg_predict

        register("ecg", ecg_predict)
        register_explain("ecg", ecg_explain)
        # Integrated Gradients, not Grad-CAM: ECG is a 1-D signal with no
        # 2-D conv grid for Grad-CAM's hook (roadmap Phase 1 follow-up).
    except ImportError:
        pass
