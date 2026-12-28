import asyncio
import logging
import os
import re
import secrets
import shutil
import string
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from core.config import settings
from fastapi import Depends
from payload_models.payloads import MinerJobEnryptedFiles

from services.ssh_service import SSHService

logger = logging.getLogger(__name__)

# Where each cycle's job files (the frozen scrape) are written: one `cycle-*` directory per cycle.
JOB_FILES_ROOT = Path(__file__).parent / "temp"
_rng = secrets.SystemRandom()

# machine_scrape's VLOOPBACK_CHECK_SWITCH: the scrape runs its vloopback mount test only while it ends in ":on"
VLOOPBACK_CHECK_SWITCH_ON = "lium-vloopback-check:on"
VLOOPBACK_CHECK_SWITCH_OFF = "lium-vloopback-check:off"


def with_vloopback_check_switch(scrape_source: str, enabled: bool) -> str:
    """The scrape source with its vloopback mount test on or off (VLOOPBACK_SCRAPE_CHECK_ENABLED)."""
    if enabled:
        return scrape_source
    return scrape_source.replace(VLOOPBACK_CHECK_SWITCH_ON, VLOOPBACK_CHECK_SWITCH_OFF)

# ORDER IS LOAD-BEARING: machine_scrape derives its encryption key from the literal key order of
# gpu_details[0], so this list must stay an exact mirror of that dict — same members, same order.
KEYS_FOR_ENCRYPTION_KEY_GENERATION = [
    "gpu.name",
    "gpu.uuid",
    "gpu.capacity",
    "gpu.memory_used_mb",
    "gpu.cuda",
    "gpu.power_limit",
    "gpu.power_default_limit",
    "gpu.power_min_limit",
    "gpu.power_max_limit",
    "gpu.graphics_speed",
    "gpu.memory_speed",
    "gpu.pcie",
    "gpu.speed_pcie",
    "gpu.utilization",
    "gpu.memory_utilization",
    "gpu.temperature",
    "gpu.max_graphics_speed",
    "gpu.clocks_event_reasons",
]

ORIGINAL_KEYS = {
    "gpu.name": "name",
    "gpu.uuid": "uuid",
    "gpu.capacity": "capacity",
    "gpu.cuda": "cuda",
    "gpu.power_limit": "power_limit",
    "gpu.power_default_limit": "power_default_limit",
    "gpu.power_min_limit": "power_min_limit",
    "gpu.power_max_limit": "power_max_limit",
    "gpu.graphics_speed": "graphics_speed",
    "gpu.memory_speed": "memory_speed",
    "gpu.pcie": "pcie",
    "gpu.speed_pcie": "pcie_speed",
    "gpu.utilization": "gpu_utilization",
    "gpu.memory_utilization": "memory_utilization",
    "gpu.memory_used_mb": "memory_used_mb",
    "gpu.temperature": "temperature",
    "gpu.max_graphics_speed": "max_graphics_speed",
    "gpu.clocks_event_reasons": "clocks_event_reasons",
    # DAH-7289: liumd only; the PCI ids identify a card whose driver name is generic
    "gpu.pci_device_id": "pci_device_id",
    "gpu.pci_sub_device_id": "pci_sub_device_id",
    '<default>': "<default>",
    'c_nvmlMemory_t_total': "total",
    'c_nvmlMemory_t_free': "free",
    'c_nvmlMemory_t_used': "used",
    'c_nvmlMemory_v2_t_version': "version",
    'c_nvmlMemory_v2_t_total': "total",
    'c_nvmlMemory_v2_t_reserved': "reserved",
    'c_nvmlMemory_v2_t_free': "free",
    'c_nvmlMemory_v2_t_used': "used",
    'c_nvmlUtilization_t_gpu': "gpu",
    'c_nvmlUtilization_t_memory': "memory",
    'gpu_count': "count",
    'gpu_driver': "driver",
    'gpu_cuda_driver': "cuda_driver",
    'gpu_details': "details",
    'gpu_scrape_error': "gpu_scrape_error",
    "data_gpu": "gpu",
    "data_processes": "gpu_processes",
    "data_cpu": "cpu",
    "data_nvidia_cfg": "nvidia_cfg",
    "nvidia_cfg_scrape_error": "nvidia_cfg_scrape_error",
    "cpu_count": "count",
    "cpu_model": "model",
    "cpu_clocks": "clocks",
    "cpu_utilization": "utilization",
    "cpu_scrape_error": "cpu_scrape_error",
    "ram_total": "total",
    "ram_free": "free",
    "ram_used": "used",
    "ram_available": "available",
    "ram_utilization": "utilization",
    "ram_scrape_error": "ram_scrape_error",
    "processes_pid": "pid",
    "processes_info": "info",
    "processes_container_name": "container_name",
    "processes_cmdline": "cmdline",
    'hard_disk_total': "total",
    'hard_disk_used': "used",
    'hard_disk_free': "free",
    'hard_disk_utilization': "utilization",
    'hard_disk_images': "images",
    'hard_disk_containers': "containers",
    'hard_disk_volumes': "volumes",
    'hard_disk_scrape_error': "hard_disk_scrape_error",
    'hard_disk_docker_scrape_error': "hard_disk_docker_scrape_error",
    'hard_disk_content_scrape_error': "hard_disk_content_scrape_error",
    # DAH-3674: nvme | ssd | hdd | unknown for the disk under docker's data root
    'hard_disk_disk_type': "disk_type",
    # DAH-5045: used size of the engy_cache_* volumes, in GB
    'hard_disk_engy_cache_used_gb': "engy_cache_used_gb",
    # the part of that cache counted as free disk (a non-filler container's mount stays used)
    'hard_disk_engy_cache_released_gb': "engy_cache_released_gb",
    # the part of the dphn_cache_* volumes counted as free disk, in GB
    'hard_disk_dphn_cache_released_gb': "dphn_cache_released_gb",
    # data-root's own used kB: the docker breakdown is measured there, whatever disk the reading above folds in
    'hard_disk_data_root_used': "data_root_used",
    # the part of the docker breakdown on data-root's filesystem: all of it, or volumes only when the store is apart
    'hard_disk_data_root_docker_used': "data_root_docker_used",
    # data-root's own free kB, only when a store apart folds in: a volume grow takes from data-root alone
    'hard_disk_data_root_free': "data_root_free",
    # DAH-5059: kB per container name (writable layer + its anonymous volumes) and per volume name
    'hard_disk_by_container': "by_container",
    'hard_disk_by_volume': "by_volume",
    # DAH-8014: kB each mounted volume's own filesystem stores (liumd); by_volume is the host-held size
    'hard_disk_stored_by_volume': "stored_by_volume",
    # DAH-6981: containers with a volume no read could size this scrape (their size is unknown, not partial)
    'hard_disk_unsized_containers': "unsized_containers",
    'data_os': "os",
    'data_kernel': "kernel",
    'kernel_scrape_error': "kernel_scrape_error",
    'data_machine_arch': "machine_arch",
    'data_ram': "ram",
    'data_hard_disk': "hard_disk",
    "data_docker_cfg_scrape_error": "docker_cfg_scrape_error",
    "data_docker_cfg": "docker_cfg",
    'os_scrape_error': "os_scrape_error",
    'data_network': "network",
    'data_md5_checksums': "md5_checksums",
    'md5_checksums_nvidia_smi': "nvidia_smi",
    'md5_checksums_libnvidia_ml': "libnvidia_ml",
    'md5_checksums_docker': "docker",
    'c_nvmlProcessInfo_v2_t_pid': "pid",
    'c_nvmlProcessInfo_v2_t_usedGpuMemory': "usedGpuMemory",
    'c_nvmlProcessInfo_v2_t_gpuInstanceId': "gpuInstanceId",
    'c_nvmlProcessInfo_v2_t_computeInstanceId': "computeInstanceId",
    '_fmt_usedGpuMemory': "usedGpuMemory",
    'docker_version': "version",
    'docker_container_id': "container_id",
    'docker_containers': "containers",
    'docker_host_cpu_percent': "host_cpu_percent",
    'data_docker': "docker",
    'each_container_id': "container_id",
    'each_digest': "digest",
    'each_name': "name",
    'each_repository': "repository",
    'each_cpu_percent': "cpu_percent",
    'each_net_rx_bytes': "net_rx_bytes",
    'each_net_tx_bytes': "net_tx_bytes",
    # liumd only: the pod bridge's SSH bytes, from the executor's LIUM-SSH-COUNT chain
    'each_ssh_rx_bytes': "ssh_rx_bytes",
    'each_ssh_tx_bytes': "ssh_tx_bytes",
    # liumd only: new outbound connections the pod bridge opened, from the same chain (DAH-8584)
    'each_new_connections': "new_connections",
    'each_over_limit_connections': "over_limit_connections",
    'data_sysbox_runtime': "sysbox_runtime",
    'data_sysbox_runtime_scrape_error': "sysbox_runtime_scrape_error",
    'data_sysbox_version': "sysbox_version",
    # liumd only: `docker info` Driver (overlay2, or overlayfs on the containerd image store), which sets the disk a
    # many-layer image's one-layer copy takes on a Sysbox node. Prefixed so no existing key is a substring of it.
    'data_store_driver': "docker_storage_driver",
    'data_storage_limit_supported': "storage_limit_supported",
    'data_storage_limit_scrape_error': "storage_limit_scrape_error",
    # ticket-0331: the vloopback mount test. Prefixed so no existing key is a substring of them
    # (ecrypt_miner_job_files renames by sequential str.replace).
    'data_vloopback_check': "vloopback_check",
    'vc_verdict': "verdict",
    'vc_reason_code': "reason_code",
    'vc_detail': "detail",
    'vc_runtime': "runtime",
    'data_ncu_profiling_access': "ncu_profiling_access",
    'data_ncu_profiling_scrape_error': "ncu_profiling_scrape_error",
    'data_infiniband_ports': "infiniband_ports",
    'data_infiniband_scrape_error': "infiniband_scrape_error",
    'ib_device': "device",
    'ib_port': "port",
    'ib_node_guid': "node_guid",
    'ib_link_layer': "link_layer",
    'ib_state': "state",
    'ib_phys_state': "phys_state",
    'ib_rate': "rate",
    'ib_lid': "lid",
    'ib_sm_lid': "sm_lid",
    'ib_sm_guid': "sm_guid",
    'ib_sys_image_guid': "sys_image_guid",
    'ib_pkey': "pkey",
    'ib_gids': "gids",
    'ib_driver': "driver",
    'data_boot_id': "boot_id",
    'data_egress_ip': "egress_ip",
    'data_container_cap_eff': "container_cap_eff",
    'data_executor_pid_mode_scrape_error': "executor_pid_mode_scrape_error",
    'data_executor_pid_mode': "executor_pid_mode",
    'data_needrestart_guard_scrape_error': "needrestart_guard_scrape_error",
    'data_needrestart_guard_unguarded': "needrestart_guard_unguarded",
    'data_needrestart_guard_reason': "needrestart_guard_reason",
    'data_needrestart_guard': "needrestart_guard",
    'data_sysbox_layer_reset_version': "sysbox_layer_reset_version",
    'data_sysbox_layer_reset_scrape_error': "sysbox_layer_reset_scrape_error",
    'data_nvidiactl_owner_uid': "nvidiactl_owner_uid",
    'data_power_cap_probe_error': "power_cap_probe_error",
    # DAH-2922: GPU interconnect summary (nvidia-smi topo). The scrape
    # keys are prefixed so no existing key is a substring of them (ecrypt_miner_job_files renames by
    # sequential str.replace); the backend names are what MachineSpecs declares.
    'data_interconnect_scrape_error': "interconnect_scrape_error",
    'data_interconnect': "interconnect",
    'ic_devices': "gpu_count",
    'ic_gpu_pairs': "gpu_pairs",
    'ic_nvlink_active_links': "nvlink_active_links",
    'ic_nvlink_links': "nvlink_links",
    'ic_nvlink_pairs': "nvlink_pairs",
    'ic_nvlink': "nvlink",
    'ic_pcie_class': "pcie_class",
    'ic_p2p_ok_pairs': "p2p_ok_pairs",
    'ic_p2p_pairs': "p2p_pairs",
    'ic_p2p': "p2p",
    'ic_matrix': "matrix",
    # DAH-2928: disk health. Prefixed so no existing key is a substring (ecrypt_miner_job_files
    # renames by sequential str.replace); the longer of two keys sharing a prefix comes first.
    'data_disk_health_scrape_error': "disk_health_scrape_error",
    'data_disk_health': "disk_health",
    'dh_docker_root_dir': "docker_root_dir",
    'dh_read_only_mounts': "read_only_mounts",
    'dh_write_probe_error': "write_probe_error",
    'dh_write_probe': "write_probe",
    # DAH-6379: host memory facts, same prefix rule (longer key first)
    'data_host_memory_scrape_error': "host_memory_scrape_error",
    'data_host_memory': "host_memory",
    'hm_errors': "errors",
    'hm_mem_total_kb': "mem_total_kb",
    'hm_mem_available_kb': "mem_available_kb",
    'hm_swap_total_kb': "swap_total_kb",
    'hm_swap_used_kb': "swap_used_kb",
    'hm_shmem_kb': "shmem_kb",
    'hm_page_cache_kb': "page_cache_kb",
    'hm_hugepages_total': "hugepages_total",
    'hm_hugepages_free': "hugepages_free",
    'hm_hugepage_size_kb': "hugepage_size_kb",
    'hm_mapped_outside_workloads_kb': "mapped_outside_workloads_kb",
    'hm_mapped_kb': "mapped_kb",
    'hm_workload_containers': "workload_containers",
    'hm_outside_workloads_no_cache_kb': "outside_workloads_no_cache_kb",
    'hm_outside_workloads_kb': "outside_workloads_kb",
    'hm_oom_kills_since_boot': "oom_kills_since_boot",
    'hm_last_oom_kind': "last_oom_kind",
    'hm_last_oom_at': "last_oom_at",
    # reported by liumd only; machine_scrape.py does not emit them
    'hm_kreclaimable_kb': "kreclaimable_kb",
    'hm_sunreclaim_kb': "sunreclaim_kb",
    'hm_anon_pages_kb': "anon_pages_kb",
    'hm_page_tables_kb': "page_tables_kb",
    'hm_kernel_stack_kb': "kernel_stack_kb",
    'hm_zfs_arc_evictable_kb': "zfs_arc_evictable_kb",
    'hm_zfs_arc_kb': "zfs_arc_kb",
    'hm_outside_workloads_unreclaimable_kb': "outside_workloads_unreclaimable_kb",
    'hm_last_oom_constraint': "last_oom_constraint",
    'hm_last_oom_victim_cgroup': "last_oom_victim_cgroup",
    'hm_last_oom_victim_in_workload': "last_oom_victim_in_workload",
}



@dataclass(frozen=True)
class ObfuscatedScrape:
    source: str
    all_keys: dict[str, str]
    encryption_key: str

class FileEncryptService:
    def __init__(
        self,
        ssh_service: Annotated[SSHService, Depends(SSHService)],
    ):
        self.ssh_service = ssh_service

    def make_obfuscated_file(self, tmp_directory: str, file_path: str):
        subprocess.run(
            ["pyarmor", "gen", "-O", tmp_directory, file_path],
            capture_output=True,
        )
        return os.path.basename(file_path)

    def make_binary_file(self, tmp_directory: str, file_path: str):
        file_name = os.path.basename(file_path)
        with tempfile.TemporaryDirectory() as work:
            subprocess.run(_pyinstaller_command(file_path, tmp_directory, work, file_name), check=True)
        return file_name

    def make_binary_file_with_nuitka(self, tmp_directory: str, file_path: str):
        file_name = os.path.basename(file_path)

        subprocess.run(
            [
                "nuitka",
                "--standalone",
                "--onefile",
                f"--output-dir={tmp_directory}",
                "--remove-output",
                "--quiet",
                "--no-progress",
                f"--output-filename={file_name}",
                file_path,
            ]
        )

        return file_name

    def generate_random_name(self):
        length = _rng.randint(3, 15)
        return "_" + "".join(_rng.choices(string.ascii_letters, k=length))

    def generate_key_mappings(self):
        # Order is load-bearing: ecrypt_miner_job_files() substitutes these keys with a sequential
        # str.replace in dict order, so no key may be a strict prefix of a LATER one.
        all_keys = {
            "gpu.name": "",
            "gpu.uuid": "",
            "gpu.capacity": "",
            "gpu.cuda": "",
            "gpu.power_limit": "",
            "gpu.power_default_limit": "",
            "gpu.power_min_limit": "",
            "gpu.power_max_limit": "",
            "gpu.graphics_speed": "",
            "gpu.memory_speed": "",
            "gpu.pcie": "",
            "gpu.speed_pcie": "",
            "gpu.utilization": "",
            "gpu.memory_utilization": "",
            "gpu.memory_used_mb": "",
            "gpu.temperature": "",
            "gpu.max_graphics_speed": "",
            "gpu.clocks_event_reasons": "",
            "gpu.pci_device_id": "",
            "gpu.pci_sub_device_id": "",
            "gpu_count": "",
            "gpu_driver": "",
            "gpu_cuda_driver": "",
            "gpu_details": "",
            "data_gpu": "",
            "data_docker_cfg_scrape_error": "",
            "data_docker_cfg": "",
            "data_processes": "",
            "data_cpu": "",
            "cpu_count": "",
            "cpu_model": "",
            "cpu_clocks": "",
            "cpu_utilization": "",
            "cpu_scrape_error": "",
            "ram_total": "",
            "ram_free": "",
            "ram_used": "",
            "ram_available": "",
            "ram_utilization": "",
            "ram_scrape_error": "",
            '<default>': "",
            'c_nvmlMemory_t_total': "",
            'c_nvmlMemory_t_free': "",
            'c_nvmlMemory_t_used': "",
            'c_nvmlMemory_v2_t_version': "",
            'c_nvmlMemory_v2_t_total': "",
            'c_nvmlMemory_v2_t_reserved': "",
            'c_nvmlMemory_v2_t_free': "",
            'c_nvmlMemory_v2_t_used': "",
            'c_nvmlUtilization_t_gpu': "",
            'c_nvmlUtilization_t_memory': "",
            'hard_disk_total': "",
            'hard_disk_used': "",
            'hard_disk_free': "",
            'hard_disk_utilization': "",
            'hard_disk_images': "",
            'hard_disk_containers': "",
            'hard_disk_volumes': "",
            'hard_disk_scrape_error': "",
            'hard_disk_docker_scrape_error': "",
            'hard_disk_content_scrape_error': "",
            'hard_disk_disk_type': "",
            'hard_disk_engy_cache_used_gb': "",
            'hard_disk_engy_cache_released_gb': "",
            'hard_disk_dphn_cache_released_gb': "",
            'hard_disk_data_root_used': "",
            'hard_disk_data_root_docker_used': "",
            'hard_disk_data_root_free': "",
            'hard_disk_by_container': "",
            'hard_disk_by_volume': "",
            'hard_disk_stored_by_volume': "",
            'hard_disk_unsized_containers': "",
            'data_os': "",
            'data_kernel': "",
            'kernel_scrape_error': "",
            'data_machine_arch': "",
            'os_scrape_error': "",
            'data_network': "",
            'data_hard_disk': "",
            'data_nvidia_cfg': "",
            "processes_pid": "",
            "processes_info": "",
            "gpu_scrape_error": "",
            "processes_container_name": "",
            "processes_cmdline": "",
            'nvidia_cfg_scrape_error': "",
            'data_md5_checksums': "",
            'md5_checksums_nvidia_smi': "",
            'md5_checksums_libnvidia_ml': "",
            'md5_checksums_docker': "",
            'c_nvmlProcessInfo_v2_t_pid': "",
            'c_nvmlProcessInfo_v2_t_usedGpuMemory': "",
            'c_nvmlProcessInfo_v2_t_gpuInstanceId': "",
            'c_nvmlProcessInfo_v2_t_computeInstanceId': "",
            '_fmt_usedGpuMemory': "",
            'docker_version': "",
            'docker_container_id': "",
            'docker_containers': "",
            'docker_host_cpu_percent': "",
            'data_docker': "",
            'data_ram': "",
            'each_container_id': "",
            'each_digest': "",
            'each_name': "",
            'each_repository': "",
            'each_cpu_percent': "",
            'each_net_rx_bytes': "",
            'each_net_tx_bytes': "",
            'each_ssh_rx_bytes': "",
            'each_ssh_tx_bytes': "",
            'each_new_connections': "",
            'each_over_limit_connections': "",
            'machine_specs': "",
            'data_sysbox_runtime_scrape_error': "",
            'data_sysbox_runtime': "",
            'data_sysbox_version': "",
            'data_store_driver': "",
            'data_storage_limit_scrape_error': "",
            'data_storage_limit_supported': "",
            'data_vloopback_check': "",
            'vc_verdict': "",
            'vc_reason_code': "",
            'vc_detail': "",
            'vc_runtime': "",
            'data_ncu_profiling_scrape_error': "",
            'data_ncu_profiling_access': "",
            'data_infiniband_ports': "",
            'data_infiniband_scrape_error': "",
            'ib_device': "",
            'ib_port': "",
            'ib_node_guid': "",
            'ib_link_layer': "",
            'ib_state': "",
            'ib_phys_state': "",
            'ib_rate': "",
            'ib_lid': "",
            'ib_sm_lid': "",
            'ib_sm_guid': "",
            'ib_sys_image_guid': "",
            'ib_pkey': "",
            'ib_gids': "",
            'ib_driver': "",
            'data_boot_id': "",
            'data_egress_ip': "",
            'data_container_cap_eff': "",
            'data_executor_pid_mode_scrape_error': "",
            'data_executor_pid_mode': "",
            'data_needrestart_guard_scrape_error': "",
            'data_needrestart_guard_unguarded': "",
            'data_needrestart_guard_reason': "",
            'data_needrestart_guard': "",
            'data_sysbox_layer_reset_version': "",
            'data_sysbox_layer_reset_scrape_error': "",
            'data_nvidiactl_owner_uid': "",
            'data_power_cap_probe_error': "",
            # DAH-2922 - longer keys before the key they extend (prefix rule above)
            'data_interconnect_scrape_error': "",
            'data_interconnect': "",
            'ic_devices': "",
            'ic_gpu_pairs': "",
            'ic_nvlink_active_links': "",
            'ic_nvlink_links': "",
            'ic_nvlink_pairs': "",
            'ic_nvlink': "",
            'ic_pcie_class': "",
            'ic_p2p_ok_pairs': "",
            'ic_p2p_pairs': "",
            'ic_p2p': "",
            'ic_matrix': "",
            # DAH-2928 - longer keys before the key they extend (prefix rule above)
            'data_disk_health_scrape_error': "",
            'data_disk_health': "",
            'dh_docker_root_dir': "",
            'dh_read_only_mounts': "",
            'dh_write_probe_error': "",
            'dh_write_probe': "",
            # DAH-6379 - longer keys before the key they extend (prefix rule above)
            'data_host_memory_scrape_error': "",
            'data_host_memory': "",
            'hm_errors': "",
            'hm_mem_total_kb': "",
            'hm_mem_available_kb': "",
            'hm_swap_total_kb': "",
            'hm_swap_used_kb': "",
            'hm_shmem_kb': "",
            'hm_page_cache_kb': "",
            'hm_hugepages_total': "",
            'hm_hugepages_free': "",
            'hm_hugepage_size_kb': "",
            'hm_mapped_outside_workloads_kb': "",
            'hm_mapped_kb': "",
            'hm_workload_containers': "",
            'hm_outside_workloads_no_cache_kb': "",
            'hm_outside_workloads_kb': "",
            'hm_oom_kills_since_boot': "",
            'hm_last_oom_kind': "",
            'hm_last_oom_at': "",
            'hm_kreclaimable_kb': "",
            'hm_sunreclaim_kb': "",
            'hm_anon_pages_kb': "",
            'hm_page_tables_kb': "",
            'hm_kernel_stack_kb': "",
            'hm_zfs_arc_evictable_kb': "",
            'hm_zfs_arc_kb': "",
            'hm_outside_workloads_unreclaimable_kb': "",
            'hm_last_oom_constraint': "",
            'hm_last_oom_victim_cgroup': "",
            'hm_last_oom_victim_in_workload': "",
        }

        # Names must be unique: the validator reverses this map, so a shared name loses a key.
        # No key fits "_" + letters (tested), so a later str.replace never matches inside a name.
        used_names: set[str] = set()
        for key in all_keys:
            name = self.generate_random_name()
            while name in used_names:
                name = self.generate_random_name()
            used_names.add(name)
            all_keys[key] = name

        encryption_key = "".join([all_keys[key] for key in KEYS_FOR_ENCRYPTION_KEY_GENERATION])
        return all_keys, encryption_key

    @staticmethod
    def fresh_job_files_directory(keep: Iterable[str] = ()) -> Path:
        """A new, empty directory for this cycle's job files under JOB_FILES_ROOT; every earlier
        cycle's directory is removed unless its path is in `keep`.

        DAH-2958: an express verification reads the job files of the cycle that prepared them
        (UploadFilesCheck, the scrape's binary fallback) and may still be running when the next
        cycle starts, so the validator passes the lane's directories in use and they survive
        until the first cycle that starts after those verifications ended.
        """
        root = JOB_FILES_ROOT
        root.mkdir(exist_ok=True)
        kept = {Path(path).resolve() for path in keep}
        for entry in root.iterdir():
            if entry.resolve() in kept:
                continue
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        return Path(tempfile.mkdtemp(prefix="cycle-", dir=root))

    def prepare_cycle_job_files(self, keep_directories: Callable[[], Iterable[str]]) -> MinerJobEnryptedFiles:
        """DAH-5899: this cycle's keys and obfuscated source, with the frozen scrape left unbuilt. A normal cycle
        delivers the source over stdin and never needs the binary; `machine_scrape_binary_build` freezes it on the first failed
        stdin scrape. Earlier cycles' directories go only once that build is done (empty ones go now)."""
        # first: a failed obfuscator run leaves the earlier cycles' directories as they are
        scrape = self._obfuscated_scrape()
        root = JOB_FILES_ROOT
        root.mkdir(exist_ok=True)
        kept = {Path(path).resolve() for path in keep_directories()}
        for entry in root.iterdir():
            try:
                if entry.is_dir() and entry.resolve() not in kept and not any(entry.iterdir()):
                    entry.rmdir()
            except FileNotFoundError:  # a build's cleanup removed it first
                continue
        directory = Path(tempfile.mkdtemp(prefix=f"cycle-{time.time_ns():020d}-", dir=root))
        file_name = f"tmp{secrets.token_hex(4)}"
        return MinerJobEnryptedFiles(
            encrypt_key=scrape.encryption_key,
            all_keys=scrape.all_keys,
            tmp_directory=str(directory),
            machine_scrape_file_name=file_name,
            machine_scrape_source=scrape.source,
            machine_scrape_binary_build=ScrapeBinaryBuild(directory, file_name, scrape.source, keep_directories),
        )

    def _obfuscated_scrape(self) -> ObfuscatedScrape:
        """The obfuscated scrape source, its key mapping and its encryption key."""
        machine_scrape_file_path = str(Path(__file__).parent / ".." / "miner_jobs/machine_scrape.py")
        obfuscator_machine_scrape_file_path = str(Path(__file__).parent / ".." / "miner_jobs/obfuscator.py")
        obfuscated_machine_scrape_file_path = str(
            Path(__file__).parent / ".." / "miner_jobs/obfuscated_machine_scrape.py"
        )
        command = [sys.executable, obfuscator_machine_scrape_file_path, machine_scrape_file_path]
        # a failed run must not leave the previous build's output to be read below
        Path(obfuscated_machine_scrape_file_path).unlink(missing_ok=True)
        subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)  # noqa
        with open(obfuscated_machine_scrape_file_path) as file:
            obfuscated_content = file.read()
        all_keys, encryption_key = self.generate_key_mappings()
        for key, value in all_keys.items():
            obfuscated_content = obfuscated_content.replace(key, value)
        obfuscated_content = with_vloopback_check_switch(
            obfuscated_content, settings.VLOOPBACK_SCRAPE_CHECK_ENABLED
        )
        return ObfuscatedScrape(source=obfuscated_content, all_keys=all_keys, encryption_key=encryption_key)

    def ecrypt_miner_job_files(self, keep_directories: Iterable[str] = ()):
        """
        Builds this cycle's job files: the scrape source with its names replaced, and the binary frozen from it.

        This function performs the following steps:
        1. Makes a fresh directory for this cycle's files and removes the earlier cycles' directories
           (except `keep_directories`, still read by an express verification — DAH-2958).
        2. Defines file paths for the machine scrape script and its obfuscator.
        3. Runs the obfuscator script to generate an obfuscated version of the machine scrape script.
        4. Replaces dictionary keys in the obfuscated script with randomly generated names.
        5. Freezes the obfuscated script into one binary with PyInstaller.

        Returns: MinerJobEnryptedFiles
        """
        scrape = self._obfuscated_scrape()
        # after the run: a failed one leaves the previous cycle's directory in place
        tmp_directory = self.fresh_job_files_directory(keep_directories)

        # build binary with nuitka
        with tempfile.NamedTemporaryFile(delete=True) as machine_scrape_file:
            machine_scrape_file.write(scrape.source.encode("utf-8"))
            machine_scrape_file.flush()
            os.fsync(machine_scrape_file.fileno())
            
            machine_scrape_file_name = self.make_binary_file(
                str(tmp_directory), machine_scrape_file.name
            )

            # if random.choice([True, False]):
            #     machine_scrape_file_name = self.make_binary_file_with_nuitka(
            #         str(tmp_directory), machine_scrape_file.name
            #     )
            # else:
            #     machine_scrape_file_name = self.make_binary_file(
            #         str(tmp_directory), machine_scrape_file.name
            #     )

        return MinerJobEnryptedFiles(
            encrypt_key=scrape.encryption_key,
            all_keys=scrape.all_keys,
            tmp_directory=str(tmp_directory),
            machine_scrape_file_name=machine_scrape_file_name,
            machine_scrape_source=scrape.source,
        )


def _pyinstaller_command(source_path: str, dist_directory: str, work_directory: str, name: str) -> list[str]:
    # a child process: an in-process PyInstaller run held the event loop for the whole build (DAH-5899)
    return [
        sys.executable, "-m", "PyInstaller", source_path, "--onefile", "--noconsole", "--log-level=ERROR",
        "--distpath", dist_directory, "--workpath", work_directory, "--specpath", work_directory, "--name", name,
    ]


def _cycle_started_ns(path: Path) -> int:
    """The creation time in a `cycle-<ns>-*` name; 0 for any other entry (an older name format)."""
    match = re.match(r"cycle-(\d{20})-", path.name)
    return int(match.group(1)) if match else 0


class ScrapeBinaryBuild:
    """DAH-5899: one cycle's frozen scrape, built at most once, on the first call to `ensure`."""

    def __init__(self, directory: Path, file_name: str, source: str, keep_directories: Callable[[], Iterable[str]]):
        self.directory = directory
        self.file_name = file_name
        self.source = source
        self.keep_directories = keep_directories
        self._build: asyncio.Task | None = None

    async def ensure(self, wait_seconds: float) -> None:
        """Returns once the binary is in `directory`; concurrent callers wait on the same build, and a failed
        build fails every caller of this cycle: a failure that repeats (a broken source, a full disk) would
        otherwise cost one PyInstaller run per node. Raises TimeoutError after `wait_seconds`; the build goes on."""
        if self._build is None:
            self._build = asyncio.create_task(self._run())
            self._build.add_done_callback(self._log_failure)
        # shielded: one verification giving up must not cancel the build the others wait on
        await asyncio.wait_for(asyncio.shield(self._build), wait_seconds)

    def _log_failure(self, build: asyncio.Task) -> None:
        # the build owns its failure: every waiter may have timed out and left before it ended
        if not build.cancelled() and build.exception() is not None:
            logger.error("[job-files] scrape binary build failed for %s: %r", self.directory.name, build.exception())

    async def _run(self) -> None:
        started = asyncio.get_running_loop().time()
        with tempfile.TemporaryDirectory() as work:
            source_path = os.path.join(work, f"{self.file_name}.py")
            with open(source_path, "w") as file:
                file.write(self.source)
            process = await asyncio.create_subprocess_exec(
                *_pyinstaller_command(source_path, str(self.directory), work, self.file_name),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await process.communicate()
        if process.returncode != 0:
            raise RuntimeError(f"scrape build exited {process.returncode}: {stderr.decode(errors='replace')[-400:]}")
        kept = {Path(path).resolve() for path in self.keep_directories()}
        await asyncio.to_thread(self._remove_earlier_directories, kept)
        logger.info(
            "[job-files] scrape binary built in %.1fs for %s",
            asyncio.get_running_loop().time() - started,
            self.directory.name,
        )

    def _remove_earlier_directories(self, kept: set[Path]) -> None:
        # only older cycles: a late build of the last cycle must not remove the new cycle's directory
        own_cycle_started_ns = _cycle_started_ns(self.directory)
        for entry in JOB_FILES_ROOT.iterdir():
            if entry.resolve() in kept or _cycle_started_ns(entry) >= own_cycle_started_ns:
                continue
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
