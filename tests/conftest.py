import sys
from pathlib import Path

# allow running without installing: repo/src on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
