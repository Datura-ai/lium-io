from copy import deepcopy

import pytest

from lium_protocol import VALIDATOR_MESSAGES, ProtocolError
from lium_protocol.recorded import recorded


@pytest.mark.parametrize("fault", ["version", "extra", "duplicate", "card", "time", "percentage", "count", "size"])
def test_invalid_telemetry_is_rejected(fault):
    message = deepcopy(next(e["message"] for e in recorded("validator_to_backend") if e["expect"] == "TelemetryBatch"))
    sample = message["samples"][0]
    if fault == "version":
        message["version"] = 2
    if fault == "extra":
        sample["cmdline"] = "unexpected"
    if fault == "duplicate":
        message["samples"].append(sample)
    if fault == "card":
        sample["gpus"] *= 2
        sample["gpu_count"] = 2
    if fault == "time":
        sample["received_at_ms"] += 90_000
    if fault == "percentage":
        sample["cpu_busy_pct"] = 101
    if fault == "count":
        sample["running_container_count"] = sample["container_count"] + 1
    if fault == "size":
        message["samples"] *= 101

    with pytest.raises(ProtocolError):
        VALIDATOR_MESSAGES.parse_obj(message)
