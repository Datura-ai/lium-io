"""The preflight image (Dockerfile.preflight) copies src/preflight and src/services only: no datura package."""

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

# a fresh interpreter whose only source root is src/, with datura made unimportable even if installed
_IMPORT_WITHOUT_DATURA = f"""
import sys
sys.path[:] = [p for p in sys.path if "datura" not in p]
sys.path.insert(0, {str(SRC)!r})

class _NoDatura:
    def find_spec(self, name, path=None, target=None):
        if name == "datura" or name.startswith("datura."):
            raise ModuleNotFoundError(f"No module named {{name!r}}")
        return None

sys.meta_path.insert(0, _NoDatura())
import preflight.constants
"""


def test_the_preflight_constants_import_without_the_datura_package():
    # Regression: services.const imported datura.rental_egress, so `lium mine` failed on import in the image
    result = subprocess.run([sys.executable, "-c", _IMPORT_WITHOUT_DATURA], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
