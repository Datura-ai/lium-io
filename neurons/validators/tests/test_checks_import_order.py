"""Each check module imports cleanly as the first module loaded, so no import cycle hides behind the package order."""

import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize(
    "module",
    [
        "services.task.checks.capability",
        "services.task.checks.sshd_bootstrap",
        "services.task.checks.rental_verification",
        "services.task.checks.post_rental_gpu_recheck",
    ],
)
def test_a_check_module_imports_first_in_a_fresh_interpreter(module):
    # Regression: capability -> sshd_bootstrap -> rental_verification -> ... -> capability failed on a partial module
    code = f"import sys; sys.path[:0] = {[str(SRC), *sys.path]!r}; import {module}"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
