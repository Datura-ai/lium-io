"""Refuses a prod validator release whose wire protocol is newer than the prod backend's.

The backend rejects message types, codes and fields it does not know, so a validator on a newer minor
protocol than the backend in prod sends replies the backend drops. backend_protocol_in_prod holds the
PROTOCOL_VERSION that lium-platform's prod backend vendors; raise it only after that backend is live in prod.
validator_protocol holds the PROTOCOL_VERSION this validator speaks (a test keeps it equal to lium_protocol's).
That version moves only at a protocol release, so a wire change merged since (a new message type, field or code) is
in this build under the old version and in no backend yet. unreleased_protocol_changes lists the fragments under
lium_protocol/changes/ (a test keeps it equal to them; release.py empties it), and the gate refuses while it lists one
without the VALIDATOR_FIRST mark: the prod backend works with a validator that already has a marked change.
The Dockerfile runs this check when built with PROTOCOL_RELEASE_GATE=1, which every prod build passes: docker_build.sh
for the public latest image and the deployment's prod stack for the image Lium's prod runs. Staging, dev and other
builds pass nothing, run ahead of the prod backend and are not held.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = HERE / "backend_protocol_in_prod"
VALIDATOR_PROTOCOL = HERE / "validator_protocol"
UNRELEASED = HERE / "unreleased_protocol_changes"
VALIDATOR_FIRST = "validator-first"


def _minor(version: str) -> tuple[int, int]:
    major, minor = version.strip().split(".")[:2]
    return int(major), int(minor)


def changes_waiting_for_the_backend(unreleased: str) -> list[str]:
    lines = [line.split() for line in unreleased.splitlines() if line.strip()]
    return [name for name, *marks in lines if marks != [VALIDATOR_FIRST]]


def refusal(validator_version: str, backend_version: str, unreleased: str = "") -> str | None:
    """Why the release must wait, or None when the prod backend reads everything this validator sends."""
    if waiting := changes_waiting_for_the_backend(unreleased):
        return (
            f"this build carries wire changes no protocol release has shipped ({', '.join(waiting)}): "
            "release lium_protocol and the backend first, then set "
            f"{PIN.name} to its version"
        )
    if _minor(validator_version) > _minor(backend_version):
        return (
            f"validator speaks protocol {validator_version.strip()}, the prod backend {backend_version.strip()}: "
            f"release the backend first, then set {PIN.name} to its version"
        )
    return None


def main() -> int:
    reason = refusal(VALIDATOR_PROTOCOL.read_text(), PIN.read_text(), UNRELEASED.read_text())
    if reason:
        print(f"protocol release gate: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
