"""The security collection-parity shadow: field statuses, log-only, sampled, off by default."""

from __future__ import annotations

import json
import logging

import pytest
import services.task.checks.liumd_security_shadow as security_shadow
from services.executor_api_client import LiumdUnavailable
from services.liumd_exec_client import LiumdCollectSnapshot, LiumdRefusal
from services.task.checks.liumd_security_shadow import (
    LiumdSecurityShadowCheck,
    compare_security_snapshot,
)

from core.config import settings
from tests.helpers import build_context_config, build_services, build_state, make_context

HOST_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIB0jVQ0f0hK1mGW8dY2l4i1m3N0vK6f1b2J8wQ9xYzAb"
RSA_KEY = "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABgQDkZj0l"

SNAPSHOT = {
    "ssh_host_keys": [
        {
            "key_type": "ssh-ed25519",
            "key_base64": HOST_KEY.split()[1],
            "sha256_hex": "ab" * 32,
            "comment": "root@lium-gpu-01",
            "path": "/etc/ssh/ssh_host_ed25519_key.pub",
        },
        {
            "key_type": "ssh-rsa",
            "key_base64": RSA_KEY.split()[1],
            "sha256_hex": "cd" * 32,
            "comment": "root@lium-gpu-01",
            "path": "/etc/ssh/ssh_host_rsa_key.pub",
        },
    ],
    "sshd": {
        "sources": ["/etc/ssh/sshd_config", "/etc/ssh/sshd_config.d/50-cloud-init.conf"],
        "unreadable": [],
        "ports": [22, 2022],
        "listen_addresses": ["0.0.0.0"],
        "permit_root_login": "prohibit-password",
        "password_authentication": "no",
        "pubkey_authentication": "yes",
        "permit_empty_passwords": "no",
        "max_auth_tries": 4,
        "allow_users": ["lium", "root"],
        "deny_users": ["baduser"],
        "use_pam": "yes",
        "match_blocks": 1,
    },
    "accounts": {
        "passwd_readable": True,
        "shadow_readable": True,
        "entries": 5,
        "uid0_users": [
            {
                "name": "root",
                "uid": 0,
                "gid": 0,
                "home": "/root",
                "shell": "/bin/bash",
                "login_shell": True,
                "password": "locked",
            },
            {
                "name": "backup",
                "uid": 0,
                "gid": 0,
                "home": "/var/backup",
                "shell": "/usr/sbin/nologin",
                "login_shell": False,
                "password": "locked",
            },
        ],
        "login_users": [
            {
                "name": "lium",
                "uid": 1000,
                "gid": 1000,
                "home": "/home/lium",
                "shell": "/bin/bash",
                "login_shell": True,
                "password": "empty",
            }
        ],
        "root_shell": "/bin/bash",
        "errors": [],
    },
    "root_authorized_keys": {
        "path": "/root/.ssh/authorized_keys",
        "present": True,
        "count": 2,
        "keys": [
            {
                "options": 'from="10.20.30.40",no-port-forwarding',
                "key_type": "ssh-ed25519",
                "key_base64": HOST_KEY.split()[1],
                "sha256_hex": "ab" * 32,
                "comment": "validator@lium",
            },
            {
                "options": None,
                "key_type": "ssh-rsa",
                "key_base64": RSA_KEY.split()[1],
                "sha256_hex": "cd" * 32,
                "comment": "backup@lium",
            },
        ],
        "malformed": 0,
        "error": None,
    },
    "kernel_modules": {
        "readable": True,
        "loaded_count": 6,
        "modules": [
            {"name": "nvidia", "loaded": True, "size_bytes": 12345678, "refcount": 12},
            {"name": "nf_tables", "loaded": True, "size_bytes": 234567, "refcount": 1},
            {"name": "iptable_nat", "loaded": True, "size_bytes": 16384, "refcount": 1},
            {"name": "iptable_filter", "loaded": True, "size_bytes": 16384, "refcount": 1},
            {"name": "vfio", "loaded": False, "size_bytes": None, "refcount": None},
            {"name": "kvm", "loaded": True, "size_bytes": 1234567, "refcount": 0},
            {"name": "kvm_intel", "loaded": True, "size_bytes": 345678, "refcount": 0},
            {"name": "kvm_amd", "loaded": False, "size_bytes": None, "refcount": None},
        ],
        "proc_driver_present": True,
        "nvidia_params": {"ResmanDebugLevel": "4294967295", "RmProfilingAdminOnly": "0"},
        "profiling_access": "unrestricted",
        "profiling_error": None,
        "errors": [],
    },
    "dmi": {
        "product_uuid": "4c4c4544-0042-3510-8051-b4c04f4e4d32",
        "board_serial": "CN12345678",
        "sys_vendor": "Supermicro",
        "product_name": "SYS-420GP-TNR",
        "bios_version": "2.1",
    },
    "dmi_overlay": {
        "mountinfo": [
            "22 1 0:21 / /sys sysfs rw,relatime - sysfs sysfs rw",
            "23 22 0:50 / /sys/class/dmi/id tmpfs rw,relatime - tmpfs tmpfs rw",
        ],
        "files": [
            {
                "path": "/sys/class/dmi/id/product_uuid",
                "kind": "symlink",
                "symlink_target": "../../../devices/virtual/dmi/id/product_uuid",
                "mount_point": "/sys/class/dmi/id",
                "fstype": "tmpfs",
            },
            {
                "path": "/sys/class/dmi/id/board_serial",
                "kind": "file",
                "symlink_target": None,
                "mount_point": "/sys/class/dmi/id/board_serial",
                "fstype": "ext4",
            },
        ],
        "fstype": "tmpfs",
    },
    "boot": {
        "boot_id": "0f8fad5b-d9cb-469f-a165-70867728950e",
        "secure_boot": {
            "path": "/sys/firmware/efi/efivars/SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c",
            "enabled": True,
            "error": None,
        },
    },
    "errors": [],
    "raw": {"sshd": {"directives": []}},
}

SPECS = {
    "ncu_profiling_access": "unrestricted",
    "boot_id": "0f8fad5b-d9cb-469f-a165-70867728950e",
    "dmi": {
        "sys_vendor": "Supermicro",
        "product_name": "SYS-420GP-TNR",
        "product_uuid": "4c4c4544-0042-3510-8051-b4c04f4e4d32",
        "board_serial": "CN12345678",
        "bios_version": "2.1",
    },
}

GPU_IDENTITY = {
    "nvidia_module_present": True,
    "proc_driver_present": True,
    "cards": [],
}


class _Redis:
    def __init__(self, counter: int = 1, stamp=None):
        self.counter = counter
        self.stamp = stamp

    async def incr(self, key, ex=None):
        return self.counter

    async def get(self, key):
        return self.stamp


class _HostKey:
    def __init__(self, body: str):
        self.body = body

    def export_public_key(self, fmt: str) -> bytes:
        return f"{self.body}\n".encode()


class _SSH:
    def __init__(self, body: str = HOST_KEY):
        self.body = body

    def get_server_host_key(self):
        return _HostKey(self.body) if self.body else None


class _Client:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    async def collect_security(self, ssh, intent):
        self.calls.append(intent)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _collected(snapshot=None) -> LiumdCollectSnapshot:
    return LiumdCollectSnapshot(
        nonce="0123456789abcdef0123456789abcdef",
        executor_uuid="executor-123",
        collected_at=1_800_000_000,
        elapsed_ms=4,
        snapshot=json.loads(json.dumps(snapshot or SNAPSHOT)),
        build_sha="abc1234",
        round_trip_ms=380,
    )


def _context(*, redis=None, specs=SPECS, state=None, ssh=None, **extra):
    base = build_state(specs=specs, gpu_identity=GPU_IDENTITY)
    if state:
        base = build_state(specs=specs, **state)
    return make_context(
        services=build_services(redis=redis or _Redis()),
        config=build_context_config(validator_keypair=object()),
        state=base,
        ssh=ssh or _SSH(),
        **extra,
    )


def _check(answer) -> tuple[LiumdSecurityShadowCheck, _Client]:
    client = _Client(answer)
    return LiumdSecurityShadowCheck(client_factory=lambda ctx, timeout: client), client


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_SECURITY_SHADOW_ENABLED", True)
    monkeypatch.setattr(settings, "LIUMD_SECURITY_SHADOW_EVERY_N_CYCLES", 1)
    monkeypatch.setattr(settings, "LIUMD_SECURITY_SHADOW_TIMEOUT_SECONDS", 60)


def _records(caplog) -> list[dict]:
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == security_shadow.__name__ and record.getMessage().startswith("{")
    ]


def _fields(caplog) -> dict[str, dict]:
    return {record["field"]: record for record in _records(caplog) if "field" in record}


@pytest.mark.asyncio
async def test_a_matching_snapshot_logs_one_line_per_field_and_never_fails(caplog):
    caplog.set_level(logging.INFO, logger=security_shadow.__name__)
    check, client = _check(_collected())
    result = await check.run(_context())
    assert result.passed is True
    assert result.updates == {}
    assert client.calls and client.calls[0]["domain"] == "security"
    fields = _fields(caplog)
    assert fields["dmi.sys_vendor"]["status"] == "match"
    assert fields["ncu.profiling_access"]["status"] == "match"
    assert fields["ncu.profiling_error"]["status"] == "match"
    assert fields["boot.boot_id"]["status"] == "match"
    assert fields["kernel_modules.nvidia.loaded"]["status"] == "match"
    assert fields["kernel_modules.proc_driver_present"]["status"] == "match"
    assert fields["ssh_host_keys.presented"]["status"] == "match"
    assert fields["login.username"]["status"] == "match"
    assert fields["login.uid"]["status"] == "match"
    assert fields["sshd.ports"]["scope"] == "new"
    assert fields["sshd.ports"]["status"] == "missing_old"
    assert fields["sshd.ports"]["new"] == [22, 2022]
    assert fields["accounts.uid0"]["new"] == ["backup", "root"]
    assert fields["accounts.users.lium.password"]["new"] == "empty"
    assert fields["root_authorized_keys.count"]["new"] == 2
    assert fields["kernel_modules.modules"]["new"]["nvidia"] is True
    assert fields["dmi_overlay.fstype"]["new"] == "tmpfs"
    assert fields["boot.secure_boot.enabled"]["new"] is True
    summary = [record for record in _records(caplog) if "summary" in record][0]
    assert summary["summary"]["parity"]["different"] == 0
    assert summary["summary"]["parity"]["missing_new"] == 0
    assert summary["summary"]["new"]["total"] > 0
    assert summary["summary"]["uncollected"]["total"] >= 4


@pytest.mark.asyncio
async def test_a_foreign_host_key_is_logged_and_never_fails_the_node(caplog):
    caplog.set_level(logging.INFO, logger=security_shadow.__name__)
    other = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOtherKeyOtherKeyOtherKeyOtherKeyOther"
    check, _ = _check(_collected())
    result = await check.run(_context(ssh=_SSH(other)))
    assert result.passed is True
    fields = _fields(caplog)
    assert fields["ssh_host_keys.presented"]["status"] == "different"
    assert fields["ssh_host_keys.presented"]["old"] == other
    assert HOST_KEY in fields["ssh_host_keys.presented"]["new"]


@pytest.mark.asyncio
async def test_an_overlaid_dmi_value_is_logged_as_different(caplog):
    caplog.set_level(logging.INFO, logger=security_shadow.__name__)
    specs = json.loads(json.dumps(SPECS))
    specs["dmi"]["sys_vendor"] = "QEMU"
    check, _ = _check(_collected())
    await check.run(_context(specs=specs))
    fields = _fields(caplog)
    assert fields["dmi.sys_vendor"]["status"] == "different"
    assert fields["dmi.sys_vendor"]["old"] == "QEMU"
    assert fields["dmi.sys_vendor"]["new"] == "Supermicro"


@pytest.mark.asyncio
async def test_a_changed_profiling_flag_is_logged_as_different(caplog):
    caplog.set_level(logging.INFO, logger=security_shadow.__name__)
    specs = {**SPECS, "ncu_profiling_access": "restricted"}
    check, _ = _check(_collected())
    await check.run(_context(specs=specs))
    fields = _fields(caplog)
    assert fields["ncu.profiling_access"]["status"] == "different"
    assert fields["ncu.profiling_access"]["old"] == "restricted"
    assert fields["ncu.profiling_access"]["new"] == "unrestricted"


@pytest.mark.asyncio
async def test_an_account_missing_from_the_snapshot_is_missing_new(caplog):
    caplog.set_level(logging.INFO, logger=security_shadow.__name__)
    snapshot = json.loads(json.dumps(SNAPSHOT))
    snapshot["accounts"]["uid0_users"] = [
        row for row in snapshot["accounts"]["uid0_users"] if row["name"] != "root"
    ]
    snapshot["accounts"]["login_users"] = []
    check, _ = _check(_collected(snapshot))
    result = await check.run(_context())
    assert result.passed is True
    fields = _fields(caplog)
    assert fields["ssh_host_keys.presented"]["status"] == "match"
    assert fields["login.uid"]["status"] == "missing_new"


@pytest.mark.asyncio
async def test_the_kernel_gpu_view_and_the_checks_own_state_are_uncollected(caplog):
    caplog.set_level(logging.INFO, logger=security_shadow.__name__)
    check, _ = _check(_collected())
    state = {
        "gpu_identity": GPU_IDENTITY,
        "kernel_gpu_uuids": ["GPU-1111"],
        "kernel_gpu_view_source": "container",
        "kernel_gpu_foreign_mounts": ["/proc/driver/nvidia/gpus/0000:01:00.0 tmpfs"],
    }
    await check.run(
        _context(
            state=state,
            redis=_Redis(stamp='{"image":"x","sysbox":false}'),
            node_account_passed=False,
        )
    )
    fields = _fields(caplog)
    assert fields["kernel_gpu.uuids"]["scope"] == "uncollected"
    assert fields["kernel_gpu.uuids"]["status"] == "missing_new"
    assert fields["kernel_gpu.uuids"]["old"] == ["GPU-1111"]
    assert "container" in fields["kernel_gpu.view_source"]["note"]
    assert fields["node_account.passed"]["scope"] == "uncollected"
    assert fields["node_account.passed"]["old"] is False
    assert fields["sshd_bootstrap.failed"]["scope"] == "uncollected"
    assert fields["sshd_bootstrap.failed"]["old"] is True
    assert "filler container" in fields["sshd_bootstrap.failed"]["note"]


@pytest.mark.asyncio
async def test_the_dmi_block_is_new_scope_when_the_scrape_carries_none(caplog):
    caplog.set_level(logging.INFO, logger=security_shadow.__name__)
    specs = {key: value for key, value in SPECS.items() if key != "dmi"}
    check, _ = _check(_collected())
    await check.run(_context(specs=specs))
    fields = _fields(caplog)
    assert fields["dmi.sys_vendor"]["scope"] == "new"
    assert fields["dmi.sys_vendor"]["status"] == "missing_old"
    assert fields["dmi.sys_vendor"]["new"] == "Supermicro"


@pytest.mark.asyncio
async def test_no_snapshot_logs_a_skip_and_never_fails():
    check, _ = _check(LiumdUnavailable("timeout", "no exit status"))
    result = await check.run(_context())
    assert result.passed is True
    assert result.updates == {}


@pytest.mark.asyncio
async def test_a_refused_intent_is_a_skip_and_never_fails():
    check, _ = _check(
        LiumdRefusal(
            exit_status=2,
            error="invalid_intent",
            detail="unknown domain",
            echoed=True,
            round_trip_ms=3,
        )
    )
    result = await check.run(_context())
    assert result.passed is True
    assert result.updates == {}


@pytest.mark.asyncio
async def test_an_unsampled_cycle_makes_no_record(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=security_shadow.__name__)
    monkeypatch.setattr(settings, "LIUMD_SECURITY_SHADOW_EVERY_N_CYCLES", 4)
    check, client = _check(_collected())
    result = await check.run(_context(redis=_Redis(counter=3)))
    assert result.passed is True
    assert _records(caplog) == []
    assert client.calls == []


@pytest.mark.asyncio
async def test_no_scraped_specs_is_a_skip():
    check, client = _check(_collected())
    result = await check.run(_context(specs={}))
    assert result.passed is True
    assert client.calls == []


def test_the_comparison_is_pure_over_its_arguments():
    snapshot = json.loads(json.dumps(SNAPSHOT))
    by_field = {
        comparison.field: comparison
        for comparison in compare_security_snapshot(
            snapshot, specs=SPECS, gpu_identity=GPU_IDENTITY, presented_key=HOST_KEY
        )
    }
    assert by_field["kernel_modules.nvidia.loaded"].status == "match"
    assert by_field["ssh_host_keys.presented"].status == "match"
    assert by_field["login.uid"].status == "match"


def test_the_flag_is_the_only_gate(monkeypatch):
    from services.task.pipeline_factory import _security_shadow_checks

    monkeypatch.setattr(settings, "LIUMD_SECURITY_SHADOW_ENABLED", False)
    assert _security_shadow_checks() == []
    monkeypatch.setattr(settings, "LIUMD_SECURITY_SHADOW_ENABLED", True)
    assert len(_security_shadow_checks()) == 1


def test_the_sample_sits_after_sshd_bootstrap_and_before_the_rented_halt():
    from services.task.pipeline_factory import PipelineFactory

    for build in (PipelineFactory.build_checks, PipelineFactory.build_fast_path_checks):
        names = [type(check).__name__ for check in build()]
        assert (
            names.index("SshdBootstrapCheck")
            < names.index("LiumdSecurityShadowCheck")
            < names.index("TenantEnforcementCheck")
        )
    dry_run = [type(check).__name__ for check in PipelineFactory.build_dry_run_checks()]
    assert "LiumdSecurityShadowCheck" not in dry_run
