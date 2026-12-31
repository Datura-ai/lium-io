"""DAH-5283: a delete that lands while its create is still pulling stops the pull.

The delete only flagged the create, and the create read the flag after the pull, so a slow pull kept
streaming up to its 1 h deadline after the renter deleted the pod.
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from payload_models.payloads import ContainerDeleteRequest, FailedContainerRequest, WorkloadKind
from services.docker_service import _WATCH_KEPT_PULL, DockerService, executor_key, inflight_creates
from services.executor_payload import END_KEPT_PULL, KEPT_PULL, KEPT_PULL_LOG, PULL_NOT_ENDED
from services.liumd_exec_client import liumd_command
from services.redis_service import kept_pull_key
from services.task.checks.container_download_speed import download_speed_command
from services.verifyx_validation_service import SSHCapture, VerifyXValidationService
from test_deploy_optimizations import _docker_client, _patch_happy, _payload, _run, _ssh_client


@pytest.fixture
def svc():
    redis_service = Mock(get=AsyncMock(return_value=None), mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)), set=AsyncMock(), write_atomically=AsyncMock(), get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True))
    service = DockerService(ssh_service=Mock(), redis_service=redis_service, attestation_service=Mock())
    service._read_host_pid_max = AsyncMock(return_value=4_194_304)
    return service


@pytest.mark.asyncio
async def test_a_delete_mid_pull_stops_the_pull_and_closes_the_docker_client(svc, monkeypatch):
    payload = _payload()
    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=1))
    docker = _docker_client(svc)
    pull_started, pull_cancelled = asyncio.Event(), asyncio.Event()

    async def endless_pull(*, image):
        pull_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            pull_cancelled.set()
            raise

    docker.pull = endless_pull
    docker.aclose = AsyncMock()

    async def tracked_create():
        with inflight_creates.track(payload.pod_id, executor_key(payload)):
            return await _run(svc, payload)

    create = asyncio.create_task(tracked_create())
    await asyncio.wait_for(pull_started.wait(), 10)
    assert inflight_creates.cancel(payload.pod_id, executor_key(payload))
    result = await asyncio.wait_for(create, 10)

    assert isinstance(result, FailedContainerRequest)
    assert pull_cancelled.is_set()
    docker.aclose.assert_awaited()
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("over", "disk_low", "joins"),
    [
        ({}, False, True),
        ({}, True, True),  # ended once the disk is read, after ours has left
        ({"docker_username": "u", "docker_password": "p"}, False, False),  # the detached pull has no login
        ({"workload_kind": WorkloadKind.FILLER}, False, False),
    ],
)
async def test_a_deleted_pods_download_goes_on_until_a_start_with_another_image(svc, monkeypatch, over, disk_low, joins):
    """DAH-8833: dockerd drops all layers of a pull its last client leaves, so each new try began at zero."""
    payload = _payload(**over)
    ssh_client = _ssh_client(inspect_exit=1)
    read = AsyncMock(side_effect=lambda _: commands.append("disk read") or disk_low)
    monkeypatch.setattr("services.docker_service._image_disk_is_low", read)
    docker = Mock(aclose=AsyncMock(side_effect=lambda: commands.append("ours left")))
    commands: list[str] = []
    run = ssh_client.run.side_effect
    ssh_client.run.side_effect = lambda command, *a, **kw: commands.append(command) or run(command)

    await svc._leave_pull(ssh_client, docker, payload)

    assert [f"/usr/bin/docker pull {payload.docker_image} & p=$!; while" in c for c in commands[:joins]] == [True] * joins
    noted = [c for c in svc.redis_service.set.await_args_list if c.args[0] == kept_pull_key(*executor_key(payload))]
    assert len(noted) == joins
    # DAH-8833 review: nothing slow comes before ours leaves, so a speed check never samples beside it
    logs = set(re.findall(rf"{re.escape(KEPT_PULL_LOG)}\w+", " ".join(commands)))
    assert len(logs) == joins
    after = [f"rm -f {''.join(logs)}", "disk read"] + [END_KEPT_PULL] * disk_low
    assert commands[joins:] == ["ours left"] + after * joins

    _patch_happy(svc, monkeypatch, ssh_client)
    for image, ended in ((payload.docker_image, False), ("renter/other:1", joins)):
        await svc._leave_pull(ssh_client, docker, payload)
        commands.clear()
        start = _payload(executor_id=payload.executor_id, docker_image=image)
        assert not isinstance(await _run(svc, start), FailedContainerRequest)
        assert any("pkill -f" in c and "docker pull" in c for c in commands) == ended

    await svc._leave_pull(ssh_client, docker, payload)
    assert logs.isdisjoint(re.findall(rf"{re.escape(KEPT_PULL_LOG)}\w+", " ".join(commands)))  # each has its own log
    commands.clear()
    # a custom build pulls its own base image, whatever image its request names
    build = AsyncMock(side_effect=lambda **_: commands.append("build") or (False, "docker_build", ""))
    monkeypatch.setattr(svc, "_custom_build_image", build)
    await _run(svc, _payload(executor_id=payload.executor_id, dockerfile_content="FROM alpine\n"))
    assert (END_KEPT_PULL in commands[: commands.index("build")]) == joins


@pytest.mark.asyncio
async def test_a_node_too_busy_to_answer_keeps_the_download(svc, monkeypatch):
    """DAH-8833: the disk read outlasted the handoff's time, and the download it had just saved was ended."""
    timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda _: timeout(0.1))
    monkeypatch.setattr("services.docker_service._image_disk_is_low", lambda _: asyncio.sleep(30))
    ssh_client, docker = Mock(run=AsyncMock()), Mock(aclose=AsyncMock())

    with pytest.raises(TimeoutError):
        await svc._leave_pull(ssh_client, docker, _payload())

    docker.aclose.assert_awaited_once()
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert commands[-1].startswith(f"rm -f {KEPT_PULL_LOG}")
    assert END_KEPT_PULL not in commands


@pytest.mark.asyncio
async def test_a_stalled_handoff_still_ends_the_download_on_a_full_disk(svc, monkeypatch):
    """DAH-8833 review: the handoff ran out of time after the disk had already been read as low."""
    timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda _: timeout(0.1))
    monkeypatch.setattr("services.docker_service._image_disk_is_low", AsyncMock(return_value=True))
    ssh_client = Mock(run=AsyncMock(side_effect=_stalls_unless_it_ends_the_pull))

    with pytest.raises(TimeoutError):
        await svc._leave_pull(ssh_client, Mock(aclose=AsyncMock()), _payload())

    assert ssh_client.run.await_args.args[0] == END_KEPT_PULL


async def _stalls_unless_it_ends_the_pull(command, **_):
    if command != END_KEPT_PULL:
        await asyncio.sleep(30)


@pytest.mark.parametrize(
    ("running", "free_gb", "used_gb", "goes_on"),
    [
        (_WATCH_KEPT_PULL, 101, 900, True),  # its own shell is no speed check
        (f"{KEPT_PULL} renter/lium_dl_net:verifyx-worker", 101, 900, True),  # nor is an image's name
        ("python /root/app/src/verifyx_executor.py --seed 1", 101, 900, False),
        ("/usr/local/bin/liumd run", 101, 900, True),  # reads facts every cycle; its VerifyX step has the worker below
        ("/usr/local/bin/liumd verifyx-worker", 101, 900, False),
        (download_speed_command(False), 101, 900, False),
        ("sshd", 99, 100, False),
        ("sshd", 900, 9000, False),
    ],
)
def test_a_kept_download_ends_when_a_speed_check_starts_or_the_disk_is_low(tmp_path, running, free_gb, used_gb, goes_on):
    """DAH-8833: a node stored at 150 Mbps that samples 40 beside the download would average 95, under the 100 it needs."""
    disk = f"/dev/sda 0 {used_gb * 1024**3} {free_gb * 1024**3} 1% /"
    for name, body in (("pgrep", 'echo "$RUNNING" | grep -qE -- "$2"'), ("df", f"echo Filesystem; echo '{disk}'")):
        (tmp_path / name).write_text(f"#!/bin/sh\n{body}\n")
        (tmp_path / name).chmod(0o755)

    done = subprocess.run(
        ["sh", "-c", f"(sleep 0.5; echo downloaded) & p=$!; {_WATCH_KEPT_PULL}"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "RUNNING": running},
        capture_output=True, text=True, timeout=20,
    )

    assert done.stdout == ("downloaded\n" if goes_on else "")


@pytest.mark.asyncio
async def test_a_pod_deleted_while_a_speed_check_runs_leaves_its_pull_at_once(svc, tmp_path, monkeypatch):
    """DAH-8833: VerifyX already runs, so the kept download ends before it lists a layer; ours waited 8 s for that."""
    monkeypatch.setattr("services.docker_service._image_disk_is_low", AsyncMock(return_value=False))
    payload, ssh_client = _payload(), Mock(run=AsyncMock())
    await svc._leave_pull(ssh_client, Mock(aclose=AsyncMock()), payload)
    command = ssh_client.run.await_args_list[0].args[0].replace(f"/usr/bin/docker pull {payload.docker_image}", "sleep 30")
    assert "900 sleep 30 & p=$!" in command
    (tmp_path / "pgrep").write_text("#!/bin/sh\nexit 0\n")
    (tmp_path / "pgrep").chmod(0o755)

    subprocess.run(
        ["sh", "-c", command.replace("/tmp/", f"{tmp_path}/")],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}, check=True, timeout=5,
    )


def test_a_speed_check_samples_only_once_the_kept_download_has_ended(tmp_path):
    """DAH-8833: the download looks for a check once a second; one that starts right after a look sampled beside it."""
    verifyx = VerifyXValidationService()._verifyx_command(None, SimpleNamespace(seed=1, cipher_text="c"), "lib", ".vx")
    for check in (verifyx, liumd_command(), download_speed_command(False)):
        assert check.startswith(END_KEPT_PULL)

    slow_to_end = "trap 'trap : TERM; sleep 0.5; exit' TERM; echo up; while :; do sleep 0.1; done"
    pull = subprocess.Popen(
        ["bash", "-c", f'exec -a "{KEPT_PULL} renter/app:1" bash -c "$0"', slow_to_end], stdout=subprocess.PIPE
    )
    try:
        assert pull.stdout.readline() == b"up\n"
        subprocess.run(["sh", "-c", END_KEPT_PULL], check=True, timeout=10)
        assert pull.poll() is not None
    finally:
        pull.kill()

    # the check starts while the deleted pod's own pull has not left yet: no kept download to see, it waits all the same
    logs = [tmp_path / f"lium-kept-pull.{n}" for n in "ab"]
    for log in logs:
        log.touch()
    check = subprocess.Popen(["sh", "-c", END_KEPT_PULL.replace("/tmp/", f"{tmp_path}/")])
    for log in logs:
        time.sleep(0.6)
        assert check.poll() is None
        log.unlink()
    assert check.wait(timeout=3) == 0


@pytest.mark.asyncio
async def test_a_speed_check_measures_nothing_while_the_deleted_pods_pull_outlasts_its_wait(tmp_path, monkeypatch):
    """DAH-8833 review: after 5 s the check removed the handoff's log itself and sampled beside the pod's own pull."""
    log = tmp_path / "lium-kept-pull.a"
    log.touch()
    check = END_KEPT_PULL.replace("/tmp/", f"{tmp_path}/").replace("sleep 0.2", "sleep 0.01") + "echo sampled"

    async def run(*_):
        done = subprocess.run(["sh", "-c", check], capture_output=True, text=True, timeout=20)
        return SSHCapture(stdout=done.stdout, stderr=done.stderr, exit_status=done.returncode)

    verifyx = VerifyXValidationService()
    module = "services.verifyx_validation_service"
    monkeypatch.setattr(f"{module}.executor_arch", AsyncMock(return_value="x86_64"))
    monkeypatch.setattr(f"{module}.sha256_from_executor", AsyncMock(return_value="same"))
    monkeypatch.setattr(verifyx, "lib_sha256", lambda source: "same")
    monkeypatch.setattr(verifyx, "prepare_verifyx_challenge", lambda *a, **k: Mock(log_extra={}, seed=1, cipher_text="c"))
    monkeypatch.setattr(verifyx, "_run_ssh_command", run)

    # None is no verdict, not a failed check; and the log is still there for the next check
    assert await verifyx.validate_verifyx_and_process_job(None, None, {}, {}, run_dir=".vx") is None
    assert await run() == SSHCapture(stdout="", stderr="", exit_status=PULL_NOT_ENDED)

    # a handoff that broke off 17 minutes ago: its log goes, but only once no SDK connection of that age is left
    os.utime(log, (time.time() - 17 * 60,) * 2)
    check = check.replace("-O 900", "-O 0")  # the test's connection has just started
    sdk = subprocess.Popen(
        ["bash", "-c", 'exec -a "docker system dial-stdio" cat'], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        sdk.stdin.write(b"up\n")
        sdk.stdin.flush()
        assert sdk.stdout.readline() == b"up\n"
        assert (await run()).exit_status == PULL_NOT_ENDED
    finally:
        sdk.kill()
        sdk.wait()
    assert (await run()).stdout == "sampled\n"


@pytest.mark.asyncio
async def test_a_pull_without_a_delete_runs_to_the_end(svc, monkeypatch):
    payload = _payload()
    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=1))

    with inflight_creates.track(payload.pod_id, executor_key(payload)):
        result = await _run(svc, payload)

    assert not isinstance(result, FailedContainerRequest)
    assert _docker_client(svc).pulled_images == [payload.docker_image]
    svc._run_rental_docker_create_with_port_retry.assert_awaited()


@pytest.mark.asyncio
async def test_wait_cancelled_returns_only_after_the_cancel():
    with inflight_creates.track("pod-5283", ("miner", "exec")):
        waiter = asyncio.create_task(inflight_creates.wait_cancelled("pod-5283"))
        await asyncio.sleep(0)
        assert not waiter.done()
        inflight_creates.cancel("pod-5283", ("miner", "exec"))
        await asyncio.wait_for(waiter, 1)


@pytest.mark.asyncio
async def test_a_delete_mid_custom_build_stops_the_build_before_its_export_and_tears_the_dind_down(svc, monkeypatch):
    """A deleted pod's build loaded its image onto the host after the delete and filled the disk under the
    renter's retry on the same node."""
    from services.docker_service import _CreateCancelledByDelete
    from test_custom_dockerfile_build import _base_payload, _make_dind_ssh

    ssh_client = _make_dind_ssh()
    build_started, build_cancelled, seen = asyncio.Event(), asyncio.Event(), []

    async def esl(**kwargs):
        seen.append(kwargs["command"])
        if "docker build" in kwargs["command"]:
            build_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                build_cancelled.set()
                raise
        return True, ""

    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    monkeypatch.setattr(svc, "cleanup_failed_container_creation", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\n")

    async def tracked_build():
        with inflight_creates.track(payload.pod_id, executor_key(payload)):
            return await svc._custom_build_image(
                ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
            )

    build = asyncio.create_task(tracked_build())
    await asyncio.wait_for(build_started.wait(), 10)
    assert inflight_creates.cancel(payload.pod_id, executor_key(payload))
    with pytest.raises(_CreateCancelledByDelete):
        await asyncio.wait_for(build, 10)

    assert build_cancelled.is_set()
    assert not any("docker save" in c for c in seen)
    assert any("rm -f" in c and "lium-dind-build-" in c for c in ssh_client.calls)


@pytest.mark.asyncio
async def test_a_step_failing_after_the_delete_is_the_renters_cancel_and_holds_no_node(svc, monkeypatch):
    """DAH-6410: a step that ends in an error after the renter's delete flagged the create (a long node
    wait, then a failure) is the renter's cancel, not the provider's failure."""
    payload = _payload()
    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=1))
    hold = AsyncMock()
    monkeypatch.setattr(svc, "hold_node_until_probe_passes", hold)

    async def deleted_then_failed(*args, **kwargs):
        inflight_creates.cancel(payload.pod_id, executor_key(payload))
        raise RuntimeError("volume plugin refused")

    svc.create_local_volume = AsyncMock(side_effect=deleted_then_failed)

    with inflight_creates.track(payload.pod_id, executor_key(payload)):
        result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "cancelled_by_delete"
    assert hold.await_args.args[1] == "cancelled_by_delete"
    from services.docker_service import is_host_fault_create_failure

    assert not is_host_fault_create_failure(hold.await_args.args[1], hold.await_args.kwargs["error"])


@pytest.mark.asyncio
async def test_a_delete_while_dockerd_runs_the_create_removes_the_container_once_it_exists(svc, monkeypatch):
    """lium-io#2406 review: a delete acknowledged while dockerd still ran `containers/create` must not leave
    that container behind. The Docker thread cannot be cancelled, so the create waits for dockerd's answer
    and then removes the container and its volume; a cleanup run before the container existed removed
    nothing and the container then started holding the pod volume. The delete itself does not wait for
    dockerd: the create's run step removes its own container, so the delete answers while it is pending."""
    payload = _payload()
    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=1))
    events: list[str] = []
    run_started, released = asyncio.Event(), asyncio.Event()

    async def dockerd():
        await released.wait()
        events.append("created")
        return "cid"

    dockerd_task: list[asyncio.Task] = []

    async def blocked_create(**kwargs):
        run_started.set()
        dockerd_task.append(asyncio.ensure_future(dockerd()))
        # like the Docker thread: cancelling the caller does not stop dockerd's create
        return await asyncio.shield(dockerd_task[0])

    async def cleanup(**kwargs):
        events.append("cleanup")
        return True

    svc._run_rental_docker_create_with_port_retry = blocked_create
    monkeypatch.setattr(svc, "cleanup_failed_container_creation", cleanup)

    async def tracked_create():
        with inflight_creates.track(payload.pod_id, executor_key(payload)):
            return await _run(svc, payload)

    create = asyncio.create_task(tracked_create())
    await asyncio.wait_for(run_started.wait(), 10)
    delete = ContainerDeleteRequest(
        miner_hotkey=payload.miner_hotkey,
        executor_id=payload.executor_id,
        pod_id=payload.pod_id,
        container_name=svc.get_container_name(payload),
    )
    # the delete's own wait for the create, well inside its 30 s bound, while dockerd still runs the create
    assert await asyncio.wait_for(svc._stop_create_before_delete(delete, Mock()), 5) is None
    assert inflight_creates.is_cancelled(payload.pod_id, executor_key(payload)) and events == []
    released.set()
    result = await asyncio.wait_for(create, 10)
    await asyncio.wait_for(dockerd_task[0], 10)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "cancelled_by_delete"
    assert events[0] == "created" and "cleanup" in events


@pytest.mark.asyncio
async def test_a_delete_during_the_resume_wait_keeps_waiting_and_never_starts_dockerds_container(svc, monkeypatch):
    """lium-io#2406 review: the resume after a lost `containers/create` answer waits while dockerd holds the
    name (409, inspect 404). A delete during that wait must not end it: the first create registers later,
    and is adopted but never started, so the create's cleanup removes it and its volume."""
    import requests
    import services.rental_docker_sdk as sdk
    from docker.errors import APIError
    from services.docker_service import _CreateCancelledByDelete
    from services.rental_docker_sdk import RentalDockerSdkClient
    from test_docker_transport_retry import _FakeAdapter, _FakeApiClient, _not_found

    payload = _payload()
    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=1))
    monkeypatch.setattr(sdk, "_INFLIGHT_CREATE_POLL_SECONDS", 0)
    with inflight_creates.track(payload.pod_id, executor_key(payload)):
        await _run(svc, payload)
        # the run spec the create hands the SDK, with its own `before_create`
        spec = svc._run_rental_docker_create_with_port_retry.await_args.kwargs["run_spec"]
        held = APIError(
            "Conflict",
            response=Mock(status_code=409, url="containers/create", reason="Conflict"),
            explanation=f'Conflict. The container name "/{spec.name}" is already in use by container "abc".',
        )
        api = _FakeApiClient(adapter=_FakeAdapter())
        api.create_container_errors = [requests.exceptions.ReadTimeout("Read timed out. (read timeout=60)"), held, held]
        inspects = iter([_not_found(), "delete"])

        def inspect_container(name):
            api.calls.append("inspect_container")
            step = next(inspects, None)
            if step == "delete":  # the renter deletes while dockerd still runs the first create
                assert inflight_creates.cancel(payload.pod_id, executor_key(payload))
                raise _not_found()
            if step is not None:
                raise step
            # the first create's container, carrying the labels that create stamped
            return {"Id": "first", "Config": {"Image": spec.image, "Labels": {sdk.RENTAL_CREATE_TOKEN_LABEL: spec.create_token}}}

        api.inspect_container = inspect_container
        with pytest.raises(_CreateCancelledByDelete):
            await RentalDockerSdkClient(api).run_container(spec)
    assert api.calls[-1] == "inspect_container" and "start" not in api.calls
    assert api.calls.count("create_container") == 3
