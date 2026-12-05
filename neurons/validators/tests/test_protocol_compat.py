"""lium_protocol ↔ the validator's own models: the recorded wire messages (lium_protocol/recorded/)
go through both, and both must read every field the same way (DAH-3247).

This is the replay test of the protocol package on the validator's side: the recordings are what
the two peers' models serialise today, `payload_models` / `vc_protocol` are what the validator
runs, and `lium_protocol` is the one copy both repos are meant to pin. A field one of them drops,
renames or types differently fails here before it fails on the socket.
"""

import json
import sys
from pathlib import Path

import pydantic
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "lium_protocol") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "lium_protocol"))

import lium_protocol  # noqa: E402
from lium_protocol import http as protocol_http  # noqa: E402
from lium_protocol.recorded import json_keys, recorded  # noqa: E402
from payload_models import payloads  # noqa: E402
from protocol.vc_protocol import compute_requests, validator_requests  # noqa: E402

# declared in both enums, sent by neither peer, and the validator has no model for it
VALIDATOR_TYPES_WITHOUT_A_VALIDATOR_MODEL = {"MachineSpecRequest"}
# the validator sends this body to the backend and builds it ad hoc: no model to compare
# fields the backend puts on the wire that the validator's model does not declare (so ignores):
# the known drift, by recording. A new entry here is a wire field the validator silently drops —
# decide whether the validator should read it before adding it.
VALIDATOR_IGNORES: dict[str, set[str]] = {
    "RentedMachineResponse": {"machines[].rented_ports", "machines[].containers[].rented_ports"},
}


def _ids(direction: str) -> list[str]:
    return [f"{entry['expect']}[{i}]" for i, entry in enumerate(recorded(direction))]


def _validator_parse_validator_message(message: dict) -> pydantic.BaseModel:
    """The validator's own model for a message it sends: the cycle messages live in vc_protocol,
    the answers to container requests in payload_models; both dispatch on `message_type` through
    datura's BaseRequest.parse."""
    raw = json.dumps(message)
    if message["message_type"] in {member.value for member in validator_requests.RequestType}:
        return validator_requests.BaseValidatorRequest.parse(raw)
    return payloads.BaseValidatorResponse.parse(raw)


def _dropped(recorded_value: object, view: object, path: str = "") -> set[str]:
    """Paths present in the recorded message that `view` (a model's JSON dump) does not carry."""
    if isinstance(recorded_value, dict):
        if not isinstance(view, dict):
            return {path or "$"}
        dropped: set[str] = set()
        for key, value in recorded_value.items():
            here = f"{path}.{key}" if path else key
            dropped |= {here} if key not in view else _dropped(value, view[key], here)
        return dropped
    if isinstance(recorded_value, list):
        if not isinstance(view, list) or len(view) != len(recorded_value):
            return {path}
        dropped = set()
        for item, seen in zip(recorded_value, view, strict=True):
            dropped |= _dropped(item, seen, f"{path}[]")
        return dropped
    return set()


def _disagreements(
    recorded_value: object, ours: object, theirs: object, path: str = ""
) -> list[str]:
    """Recorded leaf paths where the two models' views differ; a path the validator's model does not
    carry is not a disagreement (it is a drop, checked separately)."""
    if isinstance(recorded_value, dict):
        out: list[str] = []
        for key, value in recorded_value.items():
            here = f"{path}.{key}" if path else key
            if isinstance(theirs, dict) and key in theirs and isinstance(ours, dict):
                out += _disagreements(value, ours.get(key), theirs[key], here)
        return out
    if isinstance(recorded_value, list) and isinstance(ours, list) and isinstance(theirs, list):
        out = []
        for item, mine, its in zip(recorded_value, ours, theirs, strict=True):
            out += _disagreements(item, mine, its, f"{path}[]")
        return out
    return [] if ours == theirs else [f"{path}: lium_protocol {ours!r} != validator {theirs!r}"]


def _same_wire_view(
    message: dict,
    ours: pydantic.BaseModel,
    theirs: pydantic.BaseModel,
    *,
    ignores: set[str] = frozenset(),
) -> None:
    """Both models read every recorded field (but the validator's documented ignores) and agree,
    leaf by leaf, on every field the validator reads."""
    our_view = json_keys(ours.model_dump(mode="json"))
    their_view = json_keys(theirs.model_dump(mode="json"))
    assert _dropped(message, our_view) == set(), "lium_protocol drops a recorded field"
    assert _dropped(message, their_view) == ignores, "the validator's model drops a recorded field"
    assert _disagreements(message, our_view, their_view) == []


@pytest.mark.parametrize(
    "entry", recorded("validator_to_backend"), ids=_ids("validator_to_backend")
)
def test_what_the_validator_sends_parses_the_same_on_both_sides(entry: dict) -> None:
    message = entry["message"]
    ours = lium_protocol.VALIDATOR_MESSAGES.parse_obj(message)
    assert type(ours).__name__ == entry["expect"]
    if message["message_type"] in VALIDATOR_TYPES_WITHOUT_A_VALIDATOR_MODEL:
        with pytest.raises(KeyError):
            _validator_parse_validator_message(message)
        return
    theirs = _validator_parse_validator_message(message)
    assert type(theirs).__name__ == entry["expect"]
    _same_wire_view(message, ours, theirs)


@pytest.mark.parametrize(
    "entry", recorded("backend_to_validator"), ids=_ids("backend_to_validator")
)
def test_what_the_backend_sends_parses_through_the_validators_own_parser(entry: dict) -> None:
    """The exact code paths compute_client.py takes for a backend message."""
    message = entry["message"]
    raw = json.dumps(message)
    ours = lium_protocol.BACKEND_MESSAGES.parse_obj(message)
    assert type(ours).__name__ == entry["expect"]
    if entry["expect"] == "ForcedValidationCycleRequest":
        theirs = pydantic.TypeAdapter(payloads.ForcedValidationCycleRequest).validate_json(raw)
    elif entry["expect"] == "RecheckExecutorRequest":
        theirs = pydantic.TypeAdapter(payloads.RecheckExecutorRequest).validate_json(raw)
    elif entry["expect"] == "GetEstimateRequest":
        theirs = pydantic.TypeAdapter(payloads.GetEstimateRequest).validate_json(raw)
        # the validator's model has no message_type: it ignores the discriminator, reads the rest
        assert _dropped(message, json_keys(theirs.model_dump(mode="json"))) == {"message_type"}
        assert _dropped(message, json_keys(ours.model_dump(mode="json"))) == set()
        return
    elif entry["expect"] == "DuplicateExecutorsResponse":
        theirs = payloads.DuplicateExecutorsResponse.model_validate_json(raw)
    else:
        theirs = payloads.BaseServerRequest.parse(raw)
    assert type(theirs).__name__ == entry["expect"]
    _same_wire_view(message, ours, theirs)


@pytest.mark.parametrize(
    "entry", recorded("backend_to_validator"), ids=_ids("backend_to_validator")
)
def test_validator_preserves_command_id(entry: dict) -> None:
    from lium_protocol.backend_to_validator import ServerRequest

    if isinstance(lium_protocol.BACKEND_MESSAGES.parse_obj(entry["message"]), ServerRequest):
        for command_id in ("", "retry"):
            message = {**entry["message"], "command_id": command_id}
            assert payloads.BaseServerRequest.parse(json.dumps(message)).command_id == command_id


@pytest.mark.parametrize("value", [None, [], ["executor.validate.rental_probe", "executor.validate.node_account"]])
def test_the_idle_only_checks_that_passed_read_the_same_on_both_sides(value) -> None:
    # DAH-6784: lium_protocol 2.21.0 ExecutorSpecRequest.idle_checks_passed
    [spec, *_] = [e["message"] for e in recorded("validator_to_backend") if e["expect"] == "ExecutorSpecRequest"]
    message = {**spec, "idle_checks_passed": value}
    ours = lium_protocol.VALIDATOR_MESSAGES.parse_obj(message)
    theirs = _validator_parse_validator_message(message)
    assert ours.idle_checks_passed == theirs.idle_checks_passed == value
    _same_wire_view(message, ours, theirs)


@pytest.mark.parametrize("value", [None, {"previous": ["GPU-a", "GPU-b"], "current": ["GPU-c", "GPU-d"]}])
def test_the_gpu_set_move_reads_the_same_on_both_sides(value) -> None:
    # DAH-7595: ExecutorSpecRequest.gpu_set_moved
    [spec, *_] = [e["message"] for e in recorded("validator_to_backend") if e["expect"] == "ExecutorSpecRequest"]
    message = {**spec, "gpu_set_moved": value}
    ours = lium_protocol.VALIDATOR_MESSAGES.parse_obj(message)
    theirs = _validator_parse_validator_message(message)
    assert ours.gpu_set_moved == theirs.gpu_set_moved == value
    _same_wire_view(message, ours, theirs)


def test_the_executor_configs_of_the_rented_executors_reply_read_the_same_on_both_sides() -> None:
    [reply] = [e["message"] for e in recorded("http") if e["expect"] == "RentedExecutorsResponse"]
    message = {**reply, "executor_configs": {"6f1d2c3b-4a5e-4f60-9b7c-8d9e0f1a2b3c": {"tier": "flex"}}}
    ours = protocol_http.RentedExecutorsResponse.model_validate(message)
    theirs = compute_requests.RentedExecutorsResponse.model_validate(message)
    assert ours.model_dump()["executor_configs"] == theirs.model_dump()["executor_configs"] == message["executor_configs"]
    _same_wire_view(message, ours, theirs)
