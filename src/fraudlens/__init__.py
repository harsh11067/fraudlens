"""FraudLens — fraud detection on tabular card transactions with a TabTransformer."""

import os
from pathlib import Path

__version__ = "0.4.0"

ROOT = Path(os.environ.get("FRAUDLENS_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
