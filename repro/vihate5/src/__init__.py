"""NLP-15 ViHateT5 on ViHSD reproduction package."""

import os
from pathlib import Path

# Keep Hugging Face model/dataset caches inside the project workspace
# so offline sandboxed runs and online download steps share one cache.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(_PROJECT_ROOT / ".hf_cache"))
