"""`docker compose up --remove-orphans` in the provider's checkout deletes the executor and the monitor, `docker rm`
only the executor. The runner exits then, so its restart policy starts the stack again; it stays up in every other
case."""

import pytest
import test_runner_entrypoint_updater as updater

# The stub ends the background log follower, which would hold the test's output open.
EXTRA_CASES = """\
    "compose logs -f") kill "$PPID" ;;
    "compose ps --all --quiet executor") echo "$STUB_EXECUTOR"; exit "${STUB_PS_EXIT:-0}" ;;
"""


@pytest.mark.parametrize(
    "executor, ps_exit, exit_code",
    [
        ("", "0", 1),  # removed
        ("e1", "0", 9),  # there, running or stopped
        ("", "1", 9),  # Docker does not answer: not proof that it is gone
    ],
)
def test_the_runner_exits_only_when_the_executor_was_removed(tmp_path, monkeypatch, executor, ps_exit, exit_code):
    stub = updater.DOCKER_STUB.replace("esac", EXTRA_CASES + "esac")
    monkeypatch.setattr(updater, "DOCKER_STUB", stub)
    # the second round of the wait loop ends the script with 9: the runner stayed up after the first
    monkeypatch.setattr(
        updater, "SLEEP_STUB", '#!/bin/sh\n[ ! -e "$STUB_CALLS.round" ] || exit 9\n: > "$STUB_CALLS.round"\n'
    )

    result, _ = updater.run(
        tmp_path,
        updater.EXECUTOR,
        STUB_UPDATER_IMAGE="daturaai/lium-watchtower:1.2.6",
        STUB_EXECUTOR=executor,
        STUB_PS_EXIT=ps_exit,
    )

    assert result.returncode == exit_code
    assert ("The executor container was removed" in result.stdout) == (exit_code == 1)
