"""Make `src/` importable when the package is not pip-installed."""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Must be set before CUDA/cuBLAS initialises (D-008).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
