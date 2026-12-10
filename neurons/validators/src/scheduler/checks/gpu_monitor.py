from core.config import settings
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.gpu_monitor import ReadGpuMonitor
from scheduler.targets import Node
from services import executor_payload
from services.task.messages import StartGpuMonitorMessages as Msg


class StartGPUMonitorCheck(Check):
    name = "gpu_monitor"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadGpuMonitor()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # The wave reuses a process only when its identity and validator-shipped files still match.
        if not settings.COMPUTE_REST_API_URL:
            return Decision(Verdict.FAILED, reason=Msg.CONFIG_MISSING.reason)
        snapshot = check_input.readings[ReadGpuMonitor]
        if snapshot.legacy_process_present:
            return Decision(Verdict.UNKNOWN, reason="requires_monitor_reconciliation")
        manifest = executor_payload.digests(executor_payload.GPU_MONITOR)
        for process in snapshot.monitors:
            if (process.recorded_pid == process.current_pid and process.recorded_start_ticks == process.current_start_ticks
                    and process.same_mount_namespace and all(process.files_sha256.get(name) == digest
                        for digest, name in (line.split("  ", 1) for line in manifest.splitlines()))):
                return Decision(Verdict.OK, reason=Msg.ALREADY_RUNNING.reason)
        return Decision(Verdict.UNKNOWN, reason="requires_monitor_start")
