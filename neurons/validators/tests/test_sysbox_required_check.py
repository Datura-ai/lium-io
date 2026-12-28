from __future__ import annotations

import asyncio
import time

import pytest
from neurons.validators.src.services.executor_connectivity.dind_probe import (
    DIND_SSH_READY_TIMEOUT_SECONDS,
    DIND_SSHD_NOT_READY_MESSAGE,
    DOCKER_RUN_CAUSES,
    diagnose_docker_run_error,
    ssh_ready_timeout,
)
from neurons.validators.src.services.task.checks.sysbox_required import (
    _NVIDIA_HOOK_TEMPLATE_BY_REASON_CODE,
    SysboxRequiredCheck,
)
from neurons.validators.src.services.task.messages import SysboxRequiredMessages as Msg
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)

from core.config import settings
from services.executor_connectivity.models import DindLogCause
from services.task.availability import NODE_GPU_FAULT_CODES, AvailabilityErrorCode
from tests.helpers import build_state


def _rented_data(miner_hotkey: str = "test-miner", port: str = "22") -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={
            "executor-123": RentedExecutor(
                miner_hotkey=miner_hotkey,
                executor_ip_address="127.0.0.1",
                executor_ip_port=port,
                pods=[RentedPod(pod_id="pod-1", container_name="container_test", rented_ports=[8080, 8081])],
            )
        },
    )


@pytest.mark.asyncio
async def test_no_sysbox_unrented_fails(context_factory):
    """Unrented executor without sysbox is rejected, but its verification is kept."""
    ctx = context_factory(state=build_state(sysbox_runtime=False))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.SYSBOX_MISSING.reason
    assert "clear_verified_job_info" not in result.updates


@pytest.mark.asyncio
async def test_no_sysbox_rented_passes(context_factory):
    """Rented executor without sysbox is left untouched so live rentals are not disrupted."""
    ctx = context_factory(state=build_state(sysbox_runtime=False, rented_data=_rented_data()))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SYSBOX_OK.reason


@pytest.mark.asyncio
async def test_sysbox_present_passes(context_factory):
    """Executor with sysbox passes regardless of rental status."""
    ctx = context_factory(state=build_state(sysbox_runtime=True))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SYSBOX_OK.reason


@pytest.mark.asyncio
async def test_no_sysbox_with_dind_probe_error_names_the_cause(context_factory):
    """DAH-2856: when the probe's container never answered on sshd, the verdict says why instead of
    "install sysbox" (ticket-0309: three reinstalls on a host whose inner dockerd could not use
    legacy iptables). Scoring is unchanged: still a failed check."""
    cause = DindLogCause(
        "DIND_INNER_DOCKERD_IPTABLES",
        "the inner dockerd cannot use legacy iptables. dockerd said: can't initialize iptables table `nat'",
        dockerd_line="can't initialize iptables table `nat'",
    )
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=cause))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.SYSBOX_MISSING.reason
    assert result.event.what_we_saw["dind_probe_error"] == cause.text
    assert cause.text in result.event.remediation
    assert "reinstalling sysbox does not change it" in result.event.remediation
    assert "Install the sysbox runtime" not in result.event.remediation


@pytest.mark.asyncio
async def test_inner_dockerd_down_with_dockerd_line_says_sysbox_is_not_the_fix(context_factory):
    """DIND_INNER_DOCKERD_DOWN with dockerd's own line read from the log: the fix is on the host."""
    cause = DindLogCause(
        "DIND_INNER_DOCKERD_DOWN",
        "the inner dockerd did not start. dockerd said: failed to start daemon: no space left on device",
        dockerd_line="failed to start daemon: no space left on device",
    )
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=cause))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert cause.text in result.event.remediation
    assert "reinstalling sysbox does not change it" in result.event.remediation


@pytest.mark.asyncio
async def test_inner_dockerd_down_without_dockerd_line_keeps_the_generic_guidance(context_factory):
    """DIND_INNER_DOCKERD_DOWN with no line read names the symptom only: the verdict must not claim
    sysbox is irrelevant, because an inner dockerd that never started can be a sysbox fault too."""
    cause = DindLogCause("DIND_INNER_DOCKERD_DOWN", "the inner dockerd did not start")
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=cause))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.what_we_saw["dind_probe_error"] == cause.text
    assert cause.text in result.event.remediation
    assert "reinstalling sysbox" not in result.event.remediation


@pytest.mark.asyncio
async def test_no_sysbox_with_unknown_dind_cause_does_not_claim_sysbox_is_irrelevant(context_factory):
    """DIND_SSHD_NOT_READY means the log showed nothing: the verdict quotes it and does not blame sysbox.
    DAH-5844: it gets its own reason code, so the notice no longer says sysbox is missing; still a failed check."""
    cause = DindLogCause("DIND_SSHD_NOT_READY", DIND_SSHD_NOT_READY_MESSAGE)
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=cause))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.DIND_PROBE_UNREACHABLE.reason == "DIND_PROBE_UNREACHABLE"
    assert cause.text in result.event.remediation
    assert Msg.DIND_PROBE_UNREACHABLE.remediation in result.event.remediation
    assert "reinstalling sysbox" not in result.event.remediation
    assert "Install the sysbox runtime" not in result.event.remediation


def test_ssh_ready_wait_is_cut_to_the_cycle_deadline_but_never_below_the_old_wait():
    """DAH-5844: up to 60s, never past the cycle deadline, and never shorter than the 30s it replaced."""
    now = time.monotonic()
    assert ssh_ready_timeout(None) == DIND_SSH_READY_TIMEOUT_SECONDS == 60
    assert ssh_ready_timeout(now + 600) == 60
    assert 44 < ssh_ready_timeout(now + 45) <= 45
    assert ssh_ready_timeout(now + 5) == ssh_ready_timeout(now - 5) == 30


@pytest.mark.asyncio
async def test_no_sysbox_without_dind_probe_error_keeps_the_install_advice(context_factory):
    ctx = context_factory(state=build_state(sysbox_runtime=False))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.remediation == Msg.SYSBOX_MISSING.remediation
    assert "dind_probe_error" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_no_sysbox_event_carries_the_nodes_own_sysbox_test_error(context_factory):
    error = "Sysbox runtime does not support GPU access. docker: Error response from daemon: unknown runtime"
    ctx = context_factory(state=build_state(sysbox_runtime=False, specs={"sysbox_runtime_scrape_error": error}))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.event.reason_code == Msg.SYSBOX_MISSING.reason
    assert result.event.what_we_saw["sysbox_scrape_error"] == error
    assert error in result.event.remediation and Msg.SYSBOX_MISSING.remediation in result.event.remediation


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_error", [None, DindLogCause("DIND_SSHD_NOT_READY", DIND_SSHD_NOT_READY_MESSAGE)])
@pytest.mark.parametrize("rental_list", ["idle", "rented", "unread", "idle, dry run", "idle, no time left"])
async def test_a_dead_sysbox_daemon_takes_an_idle_node_off_the_listing_and_is_started(
    context_factory, mock_ssh_client, rental_list, probe_error
):
    rented = rental_list == "rented"
    idle = RentedExecutorsResponse(executors={})
    rented_data = {"rented": _rented_data(), "unread": None}.get(rental_list, idle)
    error = (
        "Sysbox runtime does not support GPU access. docker: OCI runtime create failed: failed to get config from "
        "sysbox-fs: failed to get sysbox-fs mountpoint: dial unix /run/sysbox/sysfs.sock: connect: connection refused"
    )
    state = build_state(
        sysbox_runtime=False,
        specs={"sysbox_runtime_scrape_error": error},
        rented_data=rented_data,
        dind_probe_error=probe_error,
    )

    check = SysboxRequiredCheck(write=rental_list != "idle, dry run")
    # with no time left the verdict and its reset come first
    deadline = time.monotonic() + 45 if rental_list == "idle, no time left" else None
    result = await check.run(context_factory(state=state, ssh=mock_ssh_client, deadline_monotonic=deadline))

    # only a node this cycle's list shows idle is touched, and a daemon that still runs is never restarted
    commands = [call.args[0] for call in mock_ssh_client.run.await_args_list]
    assert commands == (
        ["nsenter -t 1 -m -- systemctl start --no-block sysbox-mgr sysbox-fs sysbox"] if rental_list == "idle" else []
    )
    assert result.passed is rented
    if rented:
        assert result.updates == {}
    else:
        assert result.updates == {"clear_verified_job_info": True, "clear_verified_job_unrented_only": True}
        assert "systemctl restart sysbox" in result.event.remediation
        assert Msg.SYSBOX_MISSING.remediation not in result.event.remediation
        assert "off the listing" in result.event.impact


@pytest.mark.asyncio
async def test_a_sysbox_start_that_never_answers_keeps_the_verdict_and_its_reset(
    context_factory, mock_ssh_client, monkeypatch
):
    monkeypatch.setattr("neurons.validators.src.services.task.checks.sysbox_required.START_SYSBOX_SECONDS", 0.05)

    async def never_answers(*args, **kwargs):  # the node keeps the connection and never opens the channel
        await asyncio.Event().wait()

    mock_ssh_client.run.side_effect = never_answers
    error = "failed to get sysbox-fs mountpoint: dial unix /run/sysbox/sysfs.sock: connect: connection refused"
    state = build_state(
        sysbox_runtime=False,
        specs={"sysbox_runtime_scrape_error": error},
        rented_data=RentedExecutorsResponse(executors={}),
    )

    async with asyncio.timeout(5):
        result = await SysboxRequiredCheck().run(context_factory(state=state, ssh=mock_ssh_client))

    mock_ssh_client.run.assert_awaited_once()
    assert result.passed is False
    assert result.updates == {"clear_verified_job_info": True, "clear_verified_job_unrented_only": True}


def test_the_dry_run_starts_no_sysbox():
    from neurons.validators.src.services.task.pipeline_factory import PipelineFactory

    [check] = [c for c in PipelineFactory.build_dry_run_checks() if type(c).__name__ == "SysboxRequiredCheck"]
    assert check.write is False


@pytest.mark.asyncio
async def test_unreadable_spec_in_the_nodes_own_sysbox_test_gets_its_own_code_not_sysbox_missing(context_factory):
    """The node's own sysbox GPU test was refused by the NVIDIA hook because it cannot read config.json: sysbox
    and the GPUs are there, so the event names the spec read, not "install sysbox" nor "make nvidia-smi work"."""
    error = (
        "Sysbox runtime does not support GPU access. docker: Error response from daemon: failed to create task for "
        "container: failed to create shim task: OCI runtime create failed: container_linux.go:439: starting container "
        "process caused: process_linux.go:608: container init caused: Running hook #0:: error running hook: exit "
        'status 1, stdout: , stderr: time="2026-01-01T00:00:00Z" level=error msg="failed to determined container '
        'root: failed to open OCI spec file: open /run/example/task/0000/config.json: permission denied"\n\n'
        "Run 'docker run --help' for more information"
    )
    ctx = context_factory(state=build_state(sysbox_runtime=False, specs={"sysbox_runtime_scrape_error": error}))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == "NVIDIA_HOOK_SPEC_UNREADABLE"
    assert result.event.what_we_saw["sysbox_scrape_error"] == error
    assert "failed to open OCI spec file" in result.event.remediation
    assert "Install the sysbox runtime" not in result.event.remediation
    assert "nvidia-smi" not in result.event.remediation
    # the current script, whatever directory or age the checkout on the node has
    assert "lium-io/main/neurons/executor/nvidia_docker_sysbox_setup.sh | sudo bash`" in result.event.remediation


@pytest.mark.asyncio
async def test_other_hook_line_in_the_nodes_own_sysbox_test_keeps_the_hook_failed_code(context_factory):
    error = (
        "Sysbox runtime does not support GPU access. docker: Error response from daemon: OCI runtime create failed: "
        "error running prestart hook #0: exit status 1, stdout: , stderr: nvidia-container-cli: initialization "
        "error: load library failed: libnvidia-ml.so.1: cannot open shared object file: no such file or directory"
    )
    ctx = context_factory(state=build_state(sysbox_runtime=False, specs={"sysbox_runtime_scrape_error": error}))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.event.reason_code == "NVIDIA_CONTAINER_HOOK_FAILED"
    assert "load library failed" in result.event.remediation


# DAH-3634 — the probe's `docker run` was refused by the NVIDIA container hook.

# the hook's stderr verbatim from the validator log (`DinD creation failed`, 10 to 17 Sep 2026)
NVIDIA_MISMATCH_STDERR = (
    "docker: Error response from daemon: failed to create task for container: failed to create shim task: "
    "OCI runtime create failed: runc create failed: unable to start container process: error during container "
    "init: error running prestart hook #0: exit status 1, stdout: , stderr: Auto-detected mode as 'legacy'\n"
    "nvidia-container-cli: initialization error: nvml error: driver/library version mismatch\n\n"
    "Run 'docker run --help' for more information"
)
NVIDIA_GPU_RESET_STDERR = (
    "docker: Error response from daemon: failed to create task for container: failed to create shim task: "
    "OCI runtime create failed: container_linux.go:439: starting container process caused: process_linux.go:608: "
    "container init caused: Running hook #0:: error running hook: exit status 1, stdout: , stderr: Using requested "
    "mode 'legacy'\nnvidia-container-cli: detection error: nvml error: gpu requires reset\n\n"
    "Run 'docker run --help' for more information"
)


def _cause(stderr: str) -> DindLogCause:
    """The cause exactly as dind_probe writes it into DindProbeResult.error / ContextState.dind_probe_error."""
    cause = diagnose_docker_run_error(stderr)
    assert cause is not None
    return cause


def test_every_docker_run_cause_has_a_template_and_no_template_lacks_a_cause():
    """A rename on either side would route every hook refusal back to SYSBOX_REQUIRED_MISSING in silence."""
    assert {cause.code for _, cause in DOCKER_RUN_CAUSES} == set(_NVIDIA_HOOK_TEMPLATE_BY_REASON_CODE)
    for code, template in _NVIDIA_HOOK_TEMPLATE_BY_REASON_CODE.items():
        assert template.reason == code


@pytest.mark.asyncio
async def test_nvidia_driver_mismatch_gets_its_own_reason_code_not_sysbox_missing(context_factory):
    """The hook refused the probe: the node cannot start any GPU container and "install sysbox"
    cannot fix it. Scoring is unchanged: the check still fails."""
    cause = _cause(NVIDIA_MISMATCH_STDERR)
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=cause))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == "NVIDIA_RUNTIME_MISMATCH"
    assert result.event.reason_code != Msg.SYSBOX_MISSING.reason
    assert result.event.what_we_saw["dind_probe_error"] == cause.text
    assert "Reboot the host after the NVIDIA driver update" in result.event.remediation
    assert "Sysbox was not measured" in result.event.remediation
    assert "reinstall the NVIDIA container toolkit" in result.event.remediation
    assert "nvml error: driver/library version mismatch" in result.event.remediation
    assert "Install the sysbox runtime" not in result.event.remediation
    assert "clear_verified_job_info" not in result.updates


@pytest.mark.asyncio
async def test_other_nvml_failure_gets_the_generic_hook_code(context_factory):
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=_cause(NVIDIA_GPU_RESET_STDERR)))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == "NVIDIA_CONTAINER_HOOK_FAILED"
    assert "gpu requires reset" in result.event.remediation
    assert "sysbox check runs again" in result.event.remediation
    assert "Install the sysbox runtime" not in result.event.remediation


@pytest.mark.asyncio
async def test_cdi_mode_toolkit_gets_its_own_code_and_the_config_fix(context_factory):
    stderr = (
        "docker: Error response from daemon: failed to create task for container: failed to create shim task: "
        "OCI runtime create failed: container_linux.go:439: starting container process caused: process_linux.go:608: "
        "container init caused: Running hook #0:: error running hook: exit status 1, stdout: , stderr: Using requested "
        "mode 'cdi'\ninvoking the NVIDIA Container Runtime Hook directly (e.g. specifying the docker --gpus flag) is "
        "not supported. Please use the NVIDIA Container Runtime (e.g. specify the --runtime=nvidia flag) instead: unknown"
    )
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=_cause(stderr)))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == "NVIDIA_TOOLKIT_CDI_MODE"
    assert "docker said: invoking the NVIDIA Container Runtime Hook directly" in result.event.remediation
    assert 'mode = "auto"' in result.event.remediation
    assert "Install the sysbox runtime" not in result.event.remediation


@pytest.mark.asyncio
async def test_load_library_hook_error_gets_the_hook_code_not_sysbox_missing(context_factory):
    stderr = (
        "docker: Error response from daemon: OCI runtime create failed: error running prestart hook #0: exit status 1, "
        "stdout: , stderr: nvidia-container-cli: initialization error: load library failed: "
        "libnvidia-ml.so.1: cannot open shared object file: no such file or directory: unknown"
    )
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=_cause(stderr)))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.event.reason_code == "NVIDIA_CONTAINER_HOOK_FAILED"
    assert "load library failed" in result.event.remediation
    assert "Install the sysbox runtime" not in result.event.remediation


@pytest.mark.asyncio
async def test_sysbox_mount_error_keeps_sysbox_required_missing(context_factory):
    """sysbox's shiftfs fallback breaks the hook's mount step: that is a sysbox problem."""
    stderr = (
        "docker: Error response from daemon: OCI runtime create failed: error running hook #0: exit status 1, "
        "stdout: , stderr: nvidia-container-cli: mount error: file lookup failed: "
        "/var/lib/sysbox/shiftfs/0a1b2c3d/merged/proc/driver/nvidia: no such file or directory"
    )
    cause = diagnose_docker_run_error(stderr)
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=cause))

    result = await SysboxRequiredCheck().run(ctx)

    assert cause is None
    assert result.event.reason_code == Msg.SYSBOX_MISSING.reason
    assert result.event.remediation == Msg.SYSBOX_MISSING.remediation


@pytest.mark.asyncio
async def test_nvidia_hook_refusal_on_a_rented_executor_still_passes(context_factory):
    """Live rentals are never disrupted, whatever the probe's cause."""
    ctx = context_factory(
        state=build_state(
            sysbox_runtime=False, rented_data=_rented_data(), dind_probe_error=_cause(NVIDIA_MISMATCH_STDERR)
        )
    )

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SYSBOX_OK.reason


@pytest.mark.asyncio
async def test_measured_no_sysbox_keeps_sysbox_required_missing(context_factory):
    """The probe ran, `docker run --rm hello-world` failed under sysbox, no cause was carried: the
    real no-sysbox case keeps its code and its install advice."""
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=None))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.SYSBOX_MISSING.reason
    assert result.event.remediation == Msg.SYSBOX_MISSING.remediation


@pytest.mark.asyncio
async def test_dind_cause_from_the_container_log_keeps_sysbox_required_missing(context_factory):
    """DAH-2856's causes are not ours: the code stays SYSBOX_REQUIRED_MISSING and the cause is quoted."""
    cause = DindLogCause("DIND_INNER_DOCKERD_IPTABLES", "the inner dockerd cannot use legacy iptables")
    ctx = context_factory(state=build_state(sysbox_runtime=False, dind_probe_error=cause))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.event.reason_code == Msg.SYSBOX_MISSING.reason
    assert cause.text in result.event.remediation


@pytest.mark.asyncio
async def test_no_sysbox_under_another_miners_rental_on_a_different_endpoint_fails(context_factory):
    # DAH-4263: another miner's rental on a different endpoint is not this node's rental.
    rented_data = _rented_data(miner_hotkey="other-miner-hotkey", port="2222")
    ctx = context_factory(state=build_state(sysbox_runtime=False, rented_data=rented_data))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.SYSBOX_MISSING.reason


def _sysbox_state(version, **overrides):
    return build_state(sysbox_runtime=True, specs={"sysbox_version": version}, **overrides)


@pytest.mark.asyncio
async def test_unrented_node_below_the_minimum_sysbox_fails_when_enforced(context_factory, monkeypatch):
    monkeypatch.setattr(settings, "SYSBOX_MIN_VERSION_ENFORCE", "on")
    ctx = context_factory(state=_sysbox_state("0.7.1"))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.SYSBOX_OUTDATED.reason
    assert settings.SYSBOX_MIN_VERSION in result.event.remediation


@pytest.mark.asyncio
async def test_rented_node_below_the_minimum_sysbox_takes_no_new_rentals_when_on(context_factory, monkeypatch):
    """The rented host's free GPUs are hidden from new rentals; the running rental runs on (not fatal)."""
    monkeypatch.setattr(settings, "SYSBOX_MIN_VERSION_ENFORCE", "on")
    ctx = context_factory(state=_sysbox_state("0.7.1", rented_data=_rented_data()))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.fatal is False
    assert result.event.is_availability_error
    assert result.event.reason_code == AvailabilityErrorCode.SYSBOX_BELOW_MINIMUM_VERSION
    assert result.event.what_we_saw["sysbox_below_minimum"] == "0.7.1"
    assert settings.SYSBOX_MIN_VERSION in result.event.remediation


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["log", "off"])
async def test_rented_node_below_the_minimum_sysbox_passes_unless_on(context_factory, monkeypatch, mode):
    monkeypatch.setattr(settings, "SYSBOX_MIN_VERSION_ENFORCE", mode)
    ctx = context_factory(state=_sysbox_state("0.7.1", rented_data=_rented_data()))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SYSBOX_OK.reason
    assert "sysbox_below_minimum" not in result.event.what_we_saw


def test_sysbox_below_minimum_is_the_nodes_own_fault():
    """Read off the node's own report, so never silenced as our own outage."""
    assert AvailabilityErrorCode.SYSBOX_BELOW_MINIMUM_VERSION in NODE_GPU_FAULT_CODES


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["0.7.2", "0.10.0", "1.0.0"])
async def test_node_at_or_above_the_minimum_sysbox_passes_when_enforced(context_factory, monkeypatch, version):
    monkeypatch.setattr(settings, "SYSBOX_MIN_VERSION_ENFORCE", "on")
    ctx = context_factory(state=_sysbox_state(version))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is True
    assert "sysbox_below_minimum" not in result.event.what_we_saw


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [None, "", "unknown"])
async def test_node_with_an_unreadable_sysbox_version_passes_when_enforced(context_factory, monkeypatch, version):
    monkeypatch.setattr(settings, "SYSBOX_MIN_VERSION_ENFORCE", "on")
    ctx = context_factory(state=_sysbox_state(version))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is True


@pytest.mark.asyncio
async def test_log_mode_passes_a_node_below_the_minimum_sysbox_and_records_it(context_factory, monkeypatch):
    monkeypatch.setattr(settings, "SYSBOX_MIN_VERSION_ENFORCE", "log")
    ctx = context_factory(state=_sysbox_state("0.6.6"))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is True
    assert result.event.what_we_saw["sysbox_below_minimum"] == "0.6.6"


@pytest.mark.asyncio
async def test_off_mode_ignores_the_sysbox_version(context_factory, monkeypatch):
    monkeypatch.setattr(settings, "SYSBOX_MIN_VERSION_ENFORCE", "off")
    ctx = context_factory(state=_sysbox_state("0.6.6"))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is True
    assert "sysbox_below_minimum" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_a_version_with_a_prefix_is_still_compared(context_factory, monkeypatch):
    monkeypatch.setattr(settings, "SYSBOX_MIN_VERSION_ENFORCE", "on")
    ctx = context_factory(state=_sysbox_state("v0.7.1"))

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False


def test_a_malformed_minimum_version_is_refused_at_startup():
    with pytest.raises(ValueError):
        type(settings)(SYSBOX_MIN_VERSION="0.7.x")


# docker's stderr on node ad2382f9, 24 Dec: `docker run` was killed after 180 s, still downloading
UNFINISHED_PULL_STDERR = (
    "Unable to find image 'daturaai/dind:0.0.3' locally\n0.0.3: Pulling from daturaai/dind\n"
    "2726e237d1a3: Pulling fs layer\n264470917669: Waiting\n2726e237d1a3: Pull complete"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("specs", [{}, {"sysbox_runtime_scrape_error": "Test command timed out."}])
async def test_unfinished_image_download_gets_its_own_code_and_the_pull_command(context_factory, specs):
    ctx = context_factory(
        state=build_state(specs=specs, sysbox_runtime=False, dind_probe_error=_cause(UNFINISHED_PULL_STDERR))
    )

    result = await SysboxRequiredCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == "DIND_IMAGE_PULL_UNFINISHED"
    assert "`docker pull daturaai/dind:0.0.3`" in result.event.remediation
    assert "Install the sysbox runtime" not in result.event.remediation


@pytest.mark.asyncio
async def test_a_sysbox_failure_the_node_measured_itself_comes_before_the_unfinished_download(context_factory):
    scrape_error = "Sysbox runtime does not support GPU access. unknown or invalid runtime name: sysbox-runc"
    ctx = context_factory(
        state=build_state(
            specs={"sysbox_runtime_scrape_error": scrape_error},
            sysbox_runtime=False,
            dind_probe_error=_cause(UNFINISHED_PULL_STDERR),
        )
    )

    result = await SysboxRequiredCheck().run(ctx)

    assert result.event.reason_code == "SYSBOX_REQUIRED_MISSING"
    assert scrape_error in result.event.remediation
    assert "docker pull" not in result.event.remediation


@pytest.mark.parametrize(
    "stderr",
    [
        UNFINISHED_PULL_STDERR + "\nStatus: Downloaded newer image for daturaai/dind:0.0.3",
        UNFINISHED_PULL_STDERR + "\ndocker: Error response from daemon: toomanyrequests: rate limit",
        UNFINISHED_PULL_STDERR.replace("daturaai/dind:0.0.3", "someone/else:1"),
    ],
)
def test_a_finished_or_refused_download_is_not_called_unfinished(stderr):
    assert diagnose_docker_run_error(stderr) is None
