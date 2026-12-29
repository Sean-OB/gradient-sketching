import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # these are CPU tests
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
