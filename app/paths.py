"""Project paths for the app. Also makes the reservoir_rc package importable."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RUN_LOG = RESULTS / "_lab_run.log"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
