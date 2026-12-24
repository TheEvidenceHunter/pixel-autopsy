"""Runtime configuration. Every value can be overridden by an environment variable."""
import os
import sys
from pathlib import Path

ENGINE_VERSION = "1.0.0"
FROZEN = getattr(sys, "frozen", False)   # packaged with PyInstaller
BASE_DIR = Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parent.parent
USER_DIR = Path(sys.executable).parent if FROZEN else BASE_DIR
BENCHMARK_PATH = USER_DIR / "benchmark_results.json"
DATA_DIR = Path(os.getenv("PA_DATA_DIR", USER_DIR / "evidence_store")).resolve()
FRONTEND_DIR = BASE_DIR / "frontend"
MAX_UPLOAD_BYTES = int(os.getenv("PA_MAX_UPLOAD_MB", "300")) * 1024 * 1024
MAX_IMAGE_PIXELS = int(os.getenv("PA_MAX_MEGAPIXELS", "60")) * 1_000_000
WEIGHTS_PATH = os.getenv("PA_WEIGHTS", "")          # fine-tuned checkpoint (see training/)
MODEL_ARCH = os.getenv("PA_ARCH", "efficientnet_b0")  # or resnet50
