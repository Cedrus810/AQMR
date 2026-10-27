import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

pyscf = pytest.importorskip("pyscf", reason="integration tests need pyscf")
