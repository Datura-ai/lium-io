"""The pod network check: the command it runs and the block it reads back."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurons.validators.src.services.task.checks.pod_network_probe import (  # noqa: E402
    NetworkReading,
    pod_command,
    read_network,
)


def test_the_command_runs_the_executor_in_a_container_on_the_rentals_bridge():
    cmd = pod_command("/root/app/abc123", 42, "deadbeef", image="python:3.12-slim", sysbox=True)
    assert "--network lium-rentals" in cmd
    assert "--runtime=sysbox-runc" in cmd
    assert "--gpus all" in cmd
    assert "-v /root/app/abc123:/v:ro" in cmd
    assert "-v /usr/lib/libverifyx.so:/usr/lib/libverifyx.so:ro" in cmd
    assert "python:3.12-slim" in cmd
    assert "--seed 42" in cmd
    assert "--cipher_text deadbeef" in cmd


def test_without_sysbox_the_plain_runtime_is_used():
    assert "--runtime=sysbox-runc" not in pod_command("/d", 1, "c", image="img", sysbox=False)


def test_the_executor_and_library_are_found_inside_the_mount():
    cmd = pod_command("/d", 1, "c", image="img", sysbox=False)
    assert "find /v -name verifyx_executor.py" in cmd
    assert "find /v -name libverifyx.so" in cmd
    # the node's own library wins; the upload is only the fallback
    assert 'l=/usr/lib/libverifyx.so; [ -f "$l" ]' in cmd


def test_the_network_block_is_read_into_one_reading():
    data = {
        "network": {
            "speedtest": {"download_mbps": 2120.4, "upload_mbps": 2769.3},
            "download": {"pkg": "microsoft/beit-base-patch16-224", "speed_mbps": 2318.3},
            "execution_time_ms": 14800,
        }
    }
    assert read_network(data) == NetworkReading(
        capacity_mbps=2120.4, upload_mbps=2769.3, package_mbps=2318.3,
        package="microsoft/beit-base-patch16-224", elapsed_ms=14800,
    )


def test_a_partial_or_missing_block_reads_as_none_not_an_error():
    assert read_network(None) == NetworkReading()
    assert read_network({"network": {"speedtest": {"download_mbps": 5.0}}}) == NetworkReading(capacity_mbps=5.0)
    # a malformed value is missing, never a crash
    assert read_network({"network": {"download": {"speed_mbps": "fast"}}}).package_mbps is None
