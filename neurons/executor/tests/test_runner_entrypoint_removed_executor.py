"""`docker compose up --remove-orphans` in the provider's checkout deletes the executor and the monitor. The runner
exits then, so its restart policy starts the stack again; it stays up in every other case."""

import pytest
import test_runner_entrypoint_updater as updater

# The second round of the log-follow loop ends the script with 9: the runner stayed up after the first.
EXTRA_CASES = """\
    "compose logs -f") [ ! -e "$STUB_CALLS.round" ] || exit 9; : > "$STUB_CALLS.round" ;;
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
    monkeypatch.setattr(updater, "SLEEP_STUB", "#!/bin/sh\nexit 0\n")

    result, _ = updater.run(
        tmp_path,
        updater.EXECUTOR,
        STUB_UPDATER_IMAGE="daturaai/lium-watchtower:1.2.6",
        STUB_EXECUTOR=executor,
        STUB_PS_EXIT=ps_exit,
    )

    assert result.returncode == exit_code
    assert ("The executor container was removed" in result.stdout) == (exit_code == 1)
