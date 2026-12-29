import os
import re
import subprocess

import pytest

SCRIPT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nvidia_docker_sysbox_setup.sh"))


def _function(name: str) -> str:
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", open(SCRIPT).read(), re.S | re.M)
    assert match, name
    return match.group(0)


def _gate(tmp_path, installed: str, validator_containers: str = "", attempt: str | None = None):
    marker = tmp_path / "state" / "sysbox-upgrade.attempt"
    if attempt is not None:
        marker.parent.mkdir()
        marker.write_text(attempt)
    script = (
        f'SYSBOX_VERSION=0.7.2\nUPGRADE_ATTEMPT_FILE="{marker}"\n'
        f'sysbox_runc_version() {{ echo "{installed}"; }}\n'
        f'docker() {{ printf "%s" "{validator_containers}"; }}\nsleep() {{ :; }}\n'
        + _function("version3_ge")
        + _function("unattended_upgrade_gate")
        + "unattended_upgrade_gate\n"
    )
    run = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    return run.returncode, run.stdout.strip(), marker


def test_an_older_sysbox_on_a_quiet_host_goes_ahead_and_records_the_attempt(tmp_path):
    code, out, marker = _gate(tmp_path, "0.7.1")

    assert (code, out) == (0, "")
    assert re.fullmatch(r"0\.7\.2 \d+\n", marker.read_text())


def test_a_sysbox_that_is_not_older_is_left_alone(tmp_path):
    code, out, marker = _gate(tmp_path, "0.7.2")

    assert (code, out, marker.exists()) == (1, "upgrade_skipped not_older", False)


def test_a_second_attempt_at_the_same_version_waits_a_day(tmp_path):
    code, out, _ = _gate(tmp_path, "0.7.1", attempt=f"0.7.2 {int(subprocess.check_output(['date', '+%s']))}\n")

    assert (code, out) == (1, "upgrade_skipped attempted_today")


def test_an_attempt_at_another_version_or_a_day_ago_does_not_hold_it(tmp_path):
    code, out, _ = _gate(tmp_path, "0.7.1", attempt="0.7.2 1000\n")

    assert (code, out) == (0, "")


def test_it_never_starts_under_a_validator_check_and_keeps_the_attempt(tmp_path):
    code, out, marker = _gate(tmp_path, "0.7.1", validator_containers="container_abc\\n")

    assert (code, out, marker.exists()) == (1, "upgrade_skipped validator_busy", False)


def test_an_unattended_run_starts_the_executor_and_the_default_job_again_on_exit(tmp_path):
    log = tmp_path / "docker.log"
    script = (
        f'docker() {{ echo "$*" >> "{log}"; }}\n'
        'DOWNLOADED_DEB="" VLOOPBACK_TEST_NAME="" UNATTENDED_UPGRADE=true EXECUTOR_STOPPED_DIR=/opt/executor\n'
        'DAEMON_JSON_BACKUP="" EXECUTOR_STOPPED_IDS="abc def"\n'
        "filler_list='filler_a '\n" + _function("cleanup") + "trap cleanup EXIT\nexit 1\n"
    )

    subprocess.run(["bash", "-c", script])

    assert log.read_text().splitlines() == [
        "start filler_a",
        "start abc def",
        "compose -f /opt/executor/docker-compose.yml up -d",
    ]


def test_an_unattended_run_leaves_one_bounded_ascii_line_saying_how_it_ended(tmp_path):
    outcome = tmp_path / "sysbox-upgrade.outcome"
    script = (
        "docker() { :; }\n"
        'DOWNLOADED_DEB="" VLOOPBACK_TEST_NAME="" UNATTENDED_UPGRADE=true EXECUTOR_STOPPED_DIR="" DAEMON_JSON_BACKUP=""\n'
        f'EXECUTOR_STOPPED_IDS="" SYSBOX_VERSION=0.7.2 UPGRADE_OUTCOME_FILE="{outcome}" LAST_STEP=4\n'
        "LAST_FAIL=$'Docker failed \\xe2\\x9c\\x97 to restart\\n'$(printf 'x%.0s' $(seq 300))\n"
        + _function("cleanup")
        + "trap cleanup EXIT\nexit 3\n"
    )

    subprocess.run(["bash", "-c", script])

    line = outcome.read_text()
    assert re.fullmatch(r"0\.7\.2 \d+ rc=3 step=4 Docker failed  to restartx+", line)
    assert len(line) == 200


@pytest.mark.parametrize(
    ("apt_output", "reason"),
    [
        (
            "Reading package lists...\nE: The repository 'https://me:secret@mirror.example jammy Release' is not signed.\nE: more\n",
            "apt-get install: E: The repository 'https://mirror.example jammy Release' is not signed. | Reading package lists...",
        ),
        (
            "Setting up sysbox-ce\nDocker has to be restarted first.\n\n"
            "dpkg: error processing package sysbox-ce (--configure):\nE: Sub-process /usr/bin/dpkg returned an error code (1)\n",
            "apt-get install: dpkg: error processing package sysbox-ce (--configure): | Docker has to be restarted first.",
        ),
        ("E: mirror unavailable\n", "apt-get install: E: mirror unavailable"),
        ("", "apt-get install -y -qq synthetic-package failed:"),
        ("Killed\n", "apt-get install -y -qq synthetic-package failed: Killed"),
    ],
    ids=["apt_error", "deb_script_error", "first_line_error", "silent", "unprefixed_error"],
)
def test_a_failed_apt_run_leaves_its_reason_for_the_outcome_line(tmp_path, apt_output, reason):
    outcome = tmp_path / "sysbox-upgrade.outcome"
    script = (
        f'SYSBOX_SETUP_LIB=1 . "{SCRIPT}"\n'
        f'UNATTENDED_UPGRADE=true UPGRADE_OUTCOME_FILE="{outcome}" LAST_STEP=3\n'
        "apt-get() { printf '%s' \"$APT_OUTPUT\"; return 100; }\n"
        "apt_install install -y -qq synthetic-package || exit 1\n"
    )

    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={**os.environ, "APT_OUTPUT": apt_output})

    assert result.returncode == 1, result.stderr
    assert outcome.read_text().endswith(f" rc=1 step=3 {reason}")


def test_a_docker_that_did_not_come_back_gets_its_old_configuration_before_the_executor_starts(tmp_path):
    log = tmp_path / "calls.log"
    (tmp_path / "etc/docker").mkdir(parents=True)
    (tmp_path / "etc/docker/daemon.json").write_text("written by this run")
    (tmp_path / "backup.json").write_text("the one docker ran with")
    script = (
        f'host_path() {{ echo "{tmp_path}$1"; }}\n'
        f'docker() {{ if [ "$1" = ps ]; then [ -f "{tmp_path}/restarted" ]; else echo "docker $*" >> "{log}"; fi; }}\n'
        f'systemctl() {{ [ "$*" = "restart docker" ] && touch "{tmp_path}/restarted"; echo "systemctl $*" >> "{log}"; }}\n'
        'DOWNLOADED_DEB="" VLOOPBACK_TEST_NAME="" UNATTENDED_UPGRADE=true EXECUTOR_STOPPED_DIR=/opt/executor\n'
        f'DAEMON_JSON_BACKUP="{tmp_path}/backup.json" EXECUTOR_STOPPED_IDS=""\n' + _function("cleanup") + "trap cleanup EXIT\nexit 1\n"
    )

    subprocess.run(["bash", "-c", script])

    assert (tmp_path / "etc/docker/daemon.json").read_text() == "the one docker ran with"
    assert log.read_text().splitlines() == [
        "systemctl restart sysbox",
        "systemctl reset-failed docker",
        "systemctl restart docker",
        "docker compose -f /opt/executor/docker-compose.yml up -d",
    ]


def test_a_run_the_kernel_preflight_refuses_records_why_in_its_outcome_line(tmp_path):
    outcome = tmp_path / "sysbox-upgrade.outcome"
    script = (
        "docker() { :; }\nuname() { echo 5.15.0-91-generic; }\nkernel_supports_idmapped() { return 1; }\n"
        "os_release_field() { echo 22.04; }\nself_cmd() { echo setup.sh; }\n"
        "check_arch() { :; }\ncheck_docker() { :; }\n"
        'DOWNLOADED_DEB="" VLOOPBACK_TEST_NAME="" UNATTENDED_UPGRADE=true EXECUTOR_STOPPED_DIR="" DAEMON_JSON_BACKUP=""\n'
        f'EXECUTOR_STOPPED_IDS="" SYSBOX_VERSION=0.7.2 UPGRADE_OUTCOME_FILE="{outcome}" LAST_STEP=1 LAST_FAIL=""\n'
        "PREFLIGHT_PASS=0 PREFLIGHT_FIX=0 PREFLIGHT_SKIP=0\n"
        + "pf_pass() { :; }\n"
        + _function("pf_fix")
        + _function("check_kernel")
        + _function("preflight_blocking")
        + _function("cleanup")
        + "trap cleanup EXIT\npreflight_blocking || exit 1\n"
    )

    subprocess.run(["bash", "-c", script], capture_output=True)

    assert re.fullmatch(r"0\.7\.2 \d+ rc=1 step=1 preflight_refused Kernel 5\.15\.0-91-generic is below 5\.19 .*",
                        outcome.read_text())


def _engy_default_job_runs(images: str) -> int:
    script = (
        f"docker() {{ if [ \"$1\" = ps ]; then echo c1 c2; else printf '%s\\n' {images}; fi; }}\n"
        + _function("engy_default_job_runs")
        + "engy_default_job_runs\n"
    )
    return subprocess.run(["bash", "-c", script]).returncode


def test_a_running_default_job_of_engy_is_seen_by_the_image_it_was_created_from():
    assert _engy_default_job_runs("daturaai/dolphin:latest ghcr.io/hanlinai/engy-golden-serve:prod") == 0


def test_a_host_with_no_default_job_of_engy_goes_on():
    assert _engy_default_job_runs("daturaai/dolphin:latest daturaai/pearl-miner:1") != 0


def test_the_unattended_run_ends_before_docker_is_touched_when_a_default_job_of_engy_runs():
    text = open(SCRIPT).read()

    assert text.index("! engy_default_job_runs ||") < text.index('DAEMON_JSON_BACKUP="$(dirname')
