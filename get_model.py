"""One-time download of the AI detector weights (needs internet)."""
from huggingface_hub import hf_hub_download

from backend.forensics.ai_detector import MODEL_DIR, REPO, REVISION, WEIGHTS

if __name__ == "__main__":
    if WEIGHTS.is_file():
        print("AI detector model already present.")
    else:
        print("Downloading AI detector model (about 90 MB, one time)...")
        hf_hub_download(REPO, "model.safetensors", revision=REVISION, local_dir=MODEL_DIR)
        print("Done.")
