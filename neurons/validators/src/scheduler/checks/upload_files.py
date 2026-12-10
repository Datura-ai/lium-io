from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.cycle_preparation import ReadCyclePreparation
from scheduler.targets import Node
from services.task.messages import UploadFilesMessages


class UploadFilesCheck(Check):
    name = "upload_files"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, preparation: ReadCyclePreparation) -> None:
        self.preparation = preparation

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [self.preparation]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        preparation = check_input.readings[ReadCyclePreparation]
        if preparation is None:
            return Decision(Verdict.UNKNOWN, reason="cycle_preparation_unavailable")
        if preparation.has_scrape_source:
            return Decision(Verdict.OK, reason=UploadFilesMessages.UPLOAD_SKIPPED.reason)
        if not preparation.has_upload_directory:
            return Decision(Verdict.FAILED, reason=UploadFilesMessages.CONFIG_MISSING.reason)
        return Decision(Verdict.UNKNOWN, reason="requires_upload_receipt")
