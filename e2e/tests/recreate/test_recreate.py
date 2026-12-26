"""A recreate that keeps the pod's container layer (DAH-8672), with the validator killed at each step and with a delete, a
start, a sweep and a taken port in the middle of it. After each one the renter's files are complete, one container is the
pod and the renter's key opens it; after a delete nothing is left.

A host with Sysbox runs the pods as in production: Sysbox, an encrypted volume and, on XFS, a disk limit.
"""

import asyncio
import json
import shlex
import subprocess
import sys
import time
import uuid
from types import SimpleNamespace

import asyncssh
import pytest
from clients.compute_client import CONNECTOR_LEAD_LOCK_KEY
from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import (
    ContainerCreated,
    ContainerDeleted,
    ContainerDeleteOnNodeLeftRequest,
    ContainerStartRequest,
    CustomOptions,
    FailedContainerRequest,
    VolumeEncryptionStatus,
)
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from services.container_cleanup import ContainerCleanup
from services.ioc import ioc
from services.pod_layer_keep import LayerSession
from services.task.checks import rented_machine, stale_container_cleanup

from tests import lib
from tests.rental.test_rental import _create_request, _delete_request, _renter_can_ssh

pytestmark = pytest.mark.timeout(900)

JOURNAL = "/proc/1/root/var/lib/lium-pod-layer-swap/{}.json"
KILLED = [
    (when, step) for step in ("prepare", "park", "create", "exchange", "start", "commit") for when in ("during", "after")
] + [("before", "commit")]  # the replacement is up with its volume and sshd
ANSWERED = ["prepare", "park", "create", "exchange", "start"]
FILL = """set -e
mkdir -p /opt/renter/many; cd /opt/renter
for d in $(seq 1 20); do mkdir many/$d; for f in $(seq 1 50); do echo $d-$f > many/$d/$f; done; done
head -c 20000000 /dev/urandom > big; ln big hard; ln -s big soft; mkfifo pipe
echo 'echo suid' > suid; chown 1000:1000 many/1 suid; chmod 4755 suid
rm /etc/issue.net; echo renter > /etc/issue; echo renter > /root/in-the-volume"""
MANIFEST = """set -e
cd /; find opt/renter etc/issue root/in-the-volume -printf '%p %y %m %U %G %n %l\\n' | sort
find opt/renter etc/issue root/in-the-volume -type f -print0 | sort -z | xargs -0 sha256sum
stat -c '%n %u %g %a' / /usr/bin/passwd /etc/shadow; test ! -e /etc/issue.net"""


def on_node(command, timeout=120):
    rc, out = lib.executor_sh(command, timeout=timeout)
    assert rc == 0, (command, out)
    return out.strip()


@pytest.fixture(scope="module")
def host():
    lib.run(ioc["RedisService"].replace_rented_machines([]))
    info = json.loads(on_node("docker info -f '{{json .}}'"))
    xfs = ["Backing Filesystem", "xfs"] in info["DriverStatus"]
    return SimpleNamespace(sysbox="sysbox-runc" in info["Runtimes"], storage_gb=2 if xfs else None)


class Pod:
    def __init__(self, host, sysbox=True):
        self.id, self.name, self.round = str(uuid.uuid4()), "", 0
        self.host, self.sysbox = host, host.sysbox and sysbox
        self.private_key, self.public_key = lib.ssh_keypair()
        self.created = None
        self.took(self.send(self.request()))
        self.name, self.volume = self.created.container_name, self.created.volume_name
        self.sh(FILL)
        self.manifest = self.sh(MANIFEST)

    def request(self, **changes):
        self.round += 1
        request = _create_request(self.id, self.public_key)
        request.is_sysbox = request.enable_volume_encryption = self.sysbox
        request.storage_limit_gb = self.host.storage_gb
        request.custom_options = CustomOptions(environment={"ROUND": str(self.round)})
        request.command_id = f"{self.id}-{self.round}"
        return request.model_copy(update=changes)

    def keeping(self):
        return self.request(local_volume=self.volume, keep_container_layer=True)

    def send(self, request):
        return lib.run(ioc["ContainerService"].handle_container(request))

    def took(self, created):
        assert isinstance(created, ContainerCreated), created
        assert (created.volume_encryption_status == VolumeEncryptionStatus.ENABLED) == self.sysbox, created
        self.created = created
        lib.run(self.recorded())

    async def recorded(self):
        """The platform has the reply; or the next connector found the create its killed predecessor was running."""
        await ioc["RedisService"].remove_pending_pod(lib.MINER_HOTKEY, lib.EXECUTOR_UUID, self.id)
        # these creates run without a connector: no create id, and the lead a starting connector would hold
        lead = (CONNECTOR_LEAD_LOCK_KEY, "recreate-test")
        await ioc["RedisService"].redis.set(*lead, ex=60)
        await ioc["RedisService"].release_cut_off_create_lock(lib.EXECUTOR_UUID, self.id, "", *lead)

    def sh(self, script):
        return on_node(f"docker exec {self.name} bash -c {shlex.quote(script)}")

    def containers(self):
        return on_node(f"docker ps -a --format '{{{{.Names}}}} {{{{.State}}}}' | grep {self.id} || true").splitlines()

    def journal(self):
        return on_node(f"if [ -e {JOURNAL.format(self.id)} ]; then echo yes; fi")

    def check(self, env=None):
        assert self.containers() == [f"{self.name} running"]
        assert not self.journal()
        found = self.sh(MANIFEST)
        assert found == self.manifest, "\n".join(sorted(set(found.splitlines()) ^ set(self.manifest.splitlines()))[:20])
        if env:
            assert self.sh("echo $ROUND") == env
        port = int(on_node(f"docker port {self.name} 22/tcp | head -1").rpartition(":")[2])
        _renter_can_ssh(SimpleNamespace(port_maps=[(22, port)]), self.private_key)

    def killed(self, when, step):
        """One recreate by a validator process that dies at `step`, and the next connector's start."""
        run = subprocess.run(
            [sys.executable, "-m", "tests.recreate.crash", when, step, self.keeping().model_dump_json()],
            cwd="/e2e", capture_output=True, text=True, timeout=600,
        )
        lib.write_artifact(f"recreate-killed-{when}-{step}.log", run.stdout[-200_000:] + run.stderr[-200_000:])
        assert run.returncode == -9, run.stdout[-3000:] + run.stderr[-3000:]
        lib.run(self.recorded())

    def recreate(self):
        self.took(self.send(self.keeping()))
        self.check(env=str(self.round))

    async def deleted(self):
        """The platform repeats a delete until it is confirmed."""
        deadline = time.monotonic() + 600
        while True:
            answer = await ioc["ContainerService"].handle_container(_delete_request(self.id, self.name, self.volume))
            if isinstance(answer, ContainerDeleted) or time.monotonic() > deadline:
                return answer
            await asyncio.sleep(3)

    def delete(self):
        answer = lib.run(self.deleted())
        assert isinstance(answer, ContainerDeleted), answer
        self.is_gone()

    def is_gone(self):
        assert not self.containers() and not self.journal()
        assert not on_node(f"docker volume ls -q | grep -x {self.volume} || true")

    def remove(self):
        on_node(f"docker ps -aq --filter name={self.id} | xargs -r docker rm -fv; docker volume rm {self.volume}; true")
        on_node(f"rm -f {JOURNAL.format(self.id)}")
        lib.run(self.recorded())


@pytest.fixture(scope="module")
def kept(host):
    """One pod through many recreates: each case must leave it as it found it."""
    pods = []

    def get():
        if not pods or pods[-1].containers() != [f"{pods[-1].name} running"]:
            get.clear()
            pods.append(Pod(host))
        return pods[-1]

    def clear():
        while pods:
            pods.pop().remove()

    get.clear = clear
    yield get
    clear()


@pytest.fixture
def pod(host, kept):
    kept.clear()  # the stack advertises ports for one pod at a time
    pod = Pod(host)
    yield pod
    pod.remove()


def node_check(pod, rental_over=False):
    """The two steps of the validation cycle that meet a cut-off recreate, until it is finished."""
    private_key, public_key = lib.ssh_keypair()
    keys = lib.miner_keypair(), lib.validator_keypair(), public_key
    reply = lib.http("POST", f"{lib.EXECUTOR_URL}/upload_ssh_key", json=lib.upload_ssh_key_payload(*keys))
    executor = ExecutorSSHInfo(
        uuid=lib.EXECUTOR_UUID, address=lib.EXECUTOR_IP, port=lib.EXECUTOR_PORT, **reply.json()
    )

    async def over(name):
        return rental_over

    async def cycle():
        async with asyncssh.connect(
            executor.address, port=executor.ssh_port, username=executor.ssh_username, known_hosts=None,
            client_keys=[asyncssh.import_private_key(private_key)],
        ) as ssh:
            services = SimpleNamespace(
                redis=ioc["RedisService"], pod_recovery=ioc["DockerService"], container_cleanup=ContainerCleanup()
            )
            ctx = SimpleNamespace(
                executor=executor, miner_hotkey=lib.MINER_HOTKEY, executor_ssh_private_key=private_key, services=services,
                ssh=ssh, default_extra={}, started_at_monotonic=time.monotonic(), deadline_monotonic=None,
            )
            if await stale_container_cleanup._finish_layer_swaps(ctx, ssh, over) != frozenset():
                return False
            down = await ssh.run(f"docker inspect -f '{{{{.State.Running}}}}' {pod.name}")
            return rental_over or down.stdout.strip() == "true" or await rented_machine._recover_parked_pod_container(
                ctx, pod.name, pod.id, "RUNNING", {}, pod.created.local_volume_path or "/root"
            )

    try:
        # twice, as the platform repeats it: a cut-off `prepare` can write its journal after the first check has looked
        for pause in (3, 0):
            lib.wait_for(lambda: lib.run(cycle()), timeout=300, interval=5, what="the node check finished the recreate")
            time.sleep(pause)
    finally:
        lib.http("POST", f"{lib.EXECUTOR_URL}/remove_ssh_key", json=lib.remove_ssh_key_payload(*keys))


def during(monkeypatch, step, action, wait=False):
    """Starts `action` once, as soon as `step` of the next recreate is answered; with `wait` the recreate waits for it."""
    ask, started = LayerSession.ask, []

    async def ask_then_act(session, do, **arguments):
        answer = await ask(session, do, **arguments)
        if do == step and not started:
            started.append(asyncio.ensure_future(action()))
            if wait:
                await started[0]
        return answer

    monkeypatch.setattr(LayerSession, "ask", ask_then_act)
    return started


async def both(pod, started):
    created = await ioc["ContainerService"].handle_container(pod.keeping())
    await pod.recorded()
    return created, await started[0]


@pytest.mark.parametrize("sysbox", [True, False])
def test_two_recreates_in_a_row_keep_the_files(host, sysbox):
    pod = Pod(host, sysbox)
    try:
        pod.recreate()
        pod.recreate()
        pod.delete()
    finally:
        pod.remove()


@pytest.mark.parametrize("when,step", KILLED)
def test_killed_validator_then_the_next_recreate(kept, when, step):
    pod = kept()
    pod.killed(when, step)
    pod.recreate()


@pytest.mark.parametrize("when,step", KILLED)
def test_killed_validator_then_the_node_check(kept, when, step):
    pod = kept()
    pod.killed(when, step)
    node_check(pod)
    pod.check()


@pytest.mark.parametrize("when,step", KILLED)
def test_killed_validator_then_a_delete(pod, when, step):
    pod.killed(when, step)
    pod.delete()


@pytest.mark.parametrize("when,step", [("after", "create"), ("after", "start"), ("during", "commit")])
def test_killed_validator_and_the_rental_ended_meanwhile(pod, when, step):
    pod.killed(when, step)
    node_check(pod, rental_over=True)
    assert not pod.journal()
    if step == "commit" and pod.containers():
        # the node finished the recreate by itself: an ordinary pod is left, which a delete ends like any other
        pod.delete()
    assert not pod.containers()


@pytest.mark.parametrize("step", ANSWERED)
def test_delete_during_a_recreate(pod, monkeypatch, step):
    started = during(monkeypatch, step, pod.deleted)
    created, deleted = lib.run(both(pod, started))
    assert isinstance(deleted, ContainerDeleted), (created, deleted)
    pod.is_gone()


@pytest.mark.parametrize("step", ANSWERED)
def test_separate_start_during_a_recreate(kept, monkeypatch, step):
    pod = kept()
    start = ContainerStartRequest(
        miner_hotkey=lib.MINER_HOTKEY, miner_address=lib.MINER_IP, miner_port=lib.MINER_PORT, executor_id=lib.EXECUTOR_UUID,
        pod_id=pod.id, container_name=pod.name, local_volume_path=pod.created.local_volume_path or "/root",
    )
    started = during(monkeypatch, step, lambda: ioc["ContainerService"].handle_container(start))
    created, _ = lib.run(both(pod, started))
    pod.took(created)
    pod.check(env=str(pod.round))


def test_port_taken_after_the_exchange(kept, monkeypatch):
    pod = kept()
    port = on_node(f"docker port {pod.name} 22/tcp | head -1").rpartition(":")[2]
    blocker = f"blocker-{port}"

    def take():
        asyncio.set_event_loop(asyncio.new_event_loop())  # this thread's own
        on_node(f"docker run -d --name {blocker} -p {port}:22 --entrypoint sleep {lib.ENV['E2E_POD_IMAGE']} infinity")

    try:
        during(monkeypatch, "exchange", lambda: asyncio.to_thread(take), wait=True)
        created = pod.send(pod.keeping())
        assert on_node(f"docker inspect -f '{{{{.State.Running}}}}' {blocker}") == "true"
    finally:
        on_node(f"docker rm -f {blocker} || true")
    lib.run(pod.recorded())
    if isinstance(created, ContainerCreated):  # on another port
        pod.took(created)
        pod.check(env=str(pod.round))
    else:
        assert isinstance(created, FailedContainerRequest), created
        assert not pod.journal() and [c.split()[0] for c in pod.containers()] == [pod.name], pod.containers()
    monkeypatch.undo()
    pod.recreate()


def test_sweep_that_decided_before_the_exchange_and_removes_after_it(kept, monkeypatch):
    """The sweep read the pod's container as one to remove, then hung. It removes what it saw, by ID: the old container,
    which no longer has the files."""
    pod = kept()
    old = on_node(f"docker inspect -f '{{{{.Id}}}}' {pod.name}")[:12]  # the sweep's listing has short ids
    private_key, public_key = lib.ssh_keypair()
    keys = lib.miner_keypair(), lib.validator_keypair(), public_key
    reply = lib.http("POST", f"{lib.EXECUTOR_URL}/upload_ssh_key", json=lib.upload_ssh_key_payload(*keys)).json()
    elsewhere = RentedExecutor(
        miner_hotkey=lib.MINER_HOTKEY, executor_ip_address=lib.EXECUTOR_IP, executor_ip_port="1",
        pods=[RentedPod(pod_id=str(uuid.uuid4()), container_name="pod_elsewhere")],
    )
    decided, exchanged, removals = asyncio.Event(), asyncio.Event(), []

    async def ended(name):
        return pod.id in name

    async def sweep():
        async with asyncssh.connect(
            lib.EXECUTOR_IP, port=reply["ssh_port"], username=reply["ssh_username"], known_hosts=None,
            client_keys=[asyncssh.import_private_key(private_key)],
        ) as ssh:

            async def run(command, *args, **kwargs):
                if "docker rm" in command and (old in command or pod.id in command):
                    removals.append(command)
                    decided.set()
                    await exchanged.wait()
                return await ssh.run(command, *args, **kwargs)

            await ContainerCleanup(stale_threshold_minutes=0).cleanup(
                SimpleNamespace(run=run), RentedExecutorsResponse(executors={str(uuid.uuid4()): elsewhere}),
                lib.EXECUTOR_UUID, lium_workload_ended=ended,
            )

    async def race():
        sweeping = asyncio.ensure_future(sweep())
        await asyncio.wait_for(decided.wait(), 60)

        async def go():
            exchanged.set()
            await sweeping

        during(monkeypatch, "exchange", go, wait=True)
        return await ioc["ContainerService"].handle_container(pod.keeping())

    try:
        created = lib.run(race())
    finally:
        lib.http("POST", f"{lib.EXECUTOR_URL}/remove_ssh_key", json=lib.remove_ssh_key_payload(*keys))
    assert removals and all(pod.name not in command for command in removals), removals
    pod.took(created)
    pod.check(env=str(pod.round))


@pytest.mark.parametrize("step", ["exchange", "start"])
def test_late_delete_of_an_older_placement_meets_a_cut_off_recreate(kept, step):
    pod = kept()
    pod.killed("after", step)
    late = ContainerDeleteOnNodeLeftRequest(
        **_delete_request(pod.id, pod.name, pod.volume).model_dump(exclude={"message_type"}),
        create_command_id=f"{pod.id}-{pod.round}",
    )
    answer = pod.send(late)
    assert isinstance(answer, FailedContainerRequest), answer
    assert pod.journal() == "yes" and len(pod.containers()) == 2, pod.containers()
    pod.recreate()
