import sys
from pathlib import Path

# Ensure the package under the repo root is importable when running pytest from forest_python/.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
