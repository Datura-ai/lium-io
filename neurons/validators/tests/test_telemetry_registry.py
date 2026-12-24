from types import SimpleNamespace
from uuid import uuid4

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from services.telemetry_registry import (
    verified_bindings,
)


def checked_node(key, *, executor=None, verified=True):
    public = key.public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()
    return SimpleNamespace(
        executor_info=SimpleNamespace(uuid=str(executor or uuid4()), ssh_host_key=public),
        ssh_host_key_verified=verified,
        node_account_passed=True,
        carried_for_renter_gpu_reset=False,
        carried_for_rental_change=False,
    )


def test_ambiguous_executor_and_unverified_keys_are_not_bound():
    key = Ed25519PrivateKey.generate().public_key()
    executor = uuid4()
    rotated = checked_node(Ed25519PrivateKey.generate().public_key(), executor=executor)
    original = checked_node(key, executor=executor)
    unknown = checked_node(Ed25519PrivateKey.generate().public_key(), verified=False)

    assert verified_bindings({"miner": [original, rotated, unknown]}) == {}
