import runpy
from unittest.mock import Mock


def test_executor_delegates_one_report_to_liumd(monkeypatch):
    replace_process = Mock()
    monkeypatch.setattr("os.execv", replace_process)

    runpy.run_module("services.telemetry_once", run_name="__main__")

    replace_process.assert_called_once_with(
        "/usr/local/bin/liumd", ["/usr/local/bin/liumd", "telemetry", "send"]
    )
