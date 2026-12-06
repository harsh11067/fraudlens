"""FraudLens — fraud detection on tabular card transactions with a TabTransformer."""

from pathlib import Path

__version__ = "0.4.0"

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
