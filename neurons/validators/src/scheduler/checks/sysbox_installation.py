from core.config import settings
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.sysbox_installation import ReadSysboxInstallation
from scheduler.targets import Node
from services.task.checks import sysbox_layer_reset, sysbox_runtime_wrapper, sysbox_upgrade
from services.task.messages import SysboxLayerResetMessages, SysboxRuntimeWrapperMessages, SysboxUpgradeMessages


class SysboxLayerResetCheck(Check):
    name = "sysbox_layer_reset"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadSysboxInstallation()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # A shadow report describes the installed program even when the wave would replace it.
        reading = check_input.readings[ReadSysboxInstallation]
        version = reading.layer_reset_version
        shipped = sysbox_layer_reset.setup_script()
        if version is None or shipped is None:
            return Decision(Verdict.UNKNOWN, reason=SysboxLayerResetMessages.UNKNOWN.reason)
        fields = {"sysbox_layer_reset_version": version}
        if settings.SYSBOX_LAYER_RESET_INSTALL == "remove":
            reason = SysboxLayerResetMessages.REMOVE_PENDING if version else SysboxLayerResetMessages.OK
        elif version == shipped[1] and (not reading.layer_reset_sha256 or not sysbox_layer_reset.shipped_program_sha256()):
            return Decision(Verdict.UNKNOWN, reason="program_digest_unavailable", evidence=fields)
        elif version > shipped[1] or (version == shipped[1] and reading.layer_reset_sha256 == sysbox_layer_reset.shipped_program_sha256()):
            reason = SysboxLayerResetMessages.OK
        else:
            reason = SysboxLayerResetMessages.OUTDATED
        return Decision(Verdict.OK, reason=reason.reason, spec_values=fields)


class SysboxRuntimeWrapperCheck(Check):
    name = "sysbox_runtime_wrapper"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadSysboxInstallation()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        reading = check_input.readings[ReadSysboxInstallation]
        installed = reading.runtime_wrapper_version
        shipped = sysbox_runtime_wrapper.setup_script()
        if reading.layer_reset_version is None or installed is None or shipped is None:
            return Decision(Verdict.UNKNOWN, reason=SysboxRuntimeWrapperMessages.UNKNOWN.reason)
        if settings.SYSBOX_RUNTIME_WRAPPER_INSTALL == "remove":
            reason = SysboxRuntimeWrapperMessages.REMOVE_PENDING if installed else SysboxRuntimeWrapperMessages.OK
        else:
            reason = SysboxRuntimeWrapperMessages.OK if installed >= shipped[1] else SysboxRuntimeWrapperMessages.OUTDATED
        return Decision(Verdict.OK, reason=reason.reason, evidence={"installed": installed})


class SysboxUpgradeCheck(Check):
    name = "sysbox_upgrade"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadSysboxInstallation()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        raw = check_input.readings[ReadSysboxInstallation].sysbox_version
        installed, pinned = sysbox_upgrade._version(raw), sysbox_upgrade.pinned_sysbox_version(sysbox_upgrade.setup_script())
        if installed is None or pinned is None:
            return Decision(Verdict.UNKNOWN, reason="version_unavailable")
        reason = SysboxUpgradeMessages.OK if installed >= pinned else SysboxUpgradeMessages.OUTDATED
        return Decision(Verdict.OK, reason=reason.reason, spec_values={"sysbox_version": raw})
