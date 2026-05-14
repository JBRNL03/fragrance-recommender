"""
run_pipeline.py
---------------
One-shot runner that executes the full pipeline in order:
    1. build the dataset
    2. preprocess
    3. build features
    4. evaluate

Use this when you just want to reproduce the reported numbers from scratch.
For the Streamlit demo, run `streamlit run app/app.py` afterwards.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parent

STEPS = [
    ("Build dataset",   [sys.executable, "src/build_dataset.py"]),
    ("Preprocess",      [sys.executable, "src/preprocess.py"]),
    ("Build features",  [sys.executable, "src/features.py"]),
    ("Evaluate",        [sys.executable, "src/evaluate.py"]),
]


def main() -> None:
    for name, cmd in STEPS:
        print(f"\n{'=' * 60}\n=== {name}\n{'=' * 60}")
        rc = subprocess.call(cmd, cwd=REPO)
        if rc != 0:
            sys.exit(f"Step failed: {name}")
    print("\nAll steps done. To launch the demo:")
    print("    streamlit run app/app.py")


if __name__ == "__main__":
    main()
