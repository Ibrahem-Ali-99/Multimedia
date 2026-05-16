from __future__ import annotations

import os

MEDGEMMA_MODEL_ID = os.environ.get("MEDGEMMA_MODEL_ID", "google/medgemma-1.5-4b-it")
VLM_MODEL_ID = os.environ.get("VLM_MODEL_ID", MEDGEMMA_MODEL_ID)
VLM_DISPLAY_NAME = os.environ.get("VLM_DISPLAY_NAME", "MedGemma")

CLIP_MODEL_ID = os.environ.get("CLIP_MODEL_ID", "openai/clip-vit-base-patch32")
COLPALI_MODEL_ID = os.environ.get("COLPALI_MODEL_ID", "vidore/colpali-v1.2")
DEFAULT_RETRIEVER = os.environ.get("DEFAULT_RETRIEVER", "clip")

HF_TOKEN = os.environ.get("HF_TOKEN", "")


def offline_mode() -> bool:
    return os.environ.get("CXR_OFFLINE", "1").strip().lower() in ("1", "true", "yes", "on")


def skip_model_download() -> bool:
    return offline_mode()


def setup_hf() -> None:
    if offline_mode() or not HF_TOKEN:
        return
    os.environ["HF_TOKEN"] = HF_TOKEN
    try:
        from huggingface_hub import login
        login(token=HF_TOKEN, add_to_git_credential=False)
    except Exception:
        pass
