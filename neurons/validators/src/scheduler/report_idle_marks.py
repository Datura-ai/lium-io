"""Reconstruct each producer of idle_checks_passed from one scheduler pass."""
from dataclasses import dataclass

from services.task.checks.node_account import CHECK_ID, HOST_KEY_PART
from services.task.checks.rental_probe import RentalProbeCheck
from services.task.checks.rental_verification import RentalVerificationCheck
from services.task.messages import RentalProbeMessages, RentalVerificationMessages


@dataclass(frozen=True)
class IdleMarkEvidence:
    marks_by_producer: dict[str, tuple[str, ...] | None]

    def complete_marks(self, reached: tuple[str, ...] | None) -> list[str] | None:
        # An empty ordered prefix is meaningful only when the terminal step is independently known.
        if reached is None or reached != tuple(self.marks_by_producer)[:len(reached)]:
            return None
        if any(self.marks_by_producer[name] is None for name in reached):
            return None
        return list(dict.fromkeys(mark for name in reached for mark in self.marks_by_producer[name]))


def observed_idle_marks(record: dict, registrations: list[dict]) -> IdleMarkEvidence:
    # Multiple SSH exchanges within one pass must agree on which part of the account check was proved.
    marks = {name: None for name in (CHECK_ID, RentalVerificationCheck.check_id, RentalProbeCheck.check_id)}
    if record.get("rental_unchanged") is not True:
        return IdleMarkEvidence(marks)
    if registrations and all("account_host_key_matches" in entry
                             and type(entry["account_host_key_matches"]) in (bool, type(None))
                             and type(entry.get("account_binding_required")) is bool for entry in registrations):
        accounts = {(entry["account_host_key_matches"], entry["account_binding_required"]) for entry in registrations}
    else:
        accounts = set()
    if len(accounts) == 1:
        matching, binding_required = next(iter(accounts))
        if matching is False or binding_required is False:
            marks[CHECK_ID] = (HOST_KEY_PART,) if matching is True else ()
    reasons = {"rental_probe": (RentalProbeCheck.check_id, RentalProbeMessages.SKIPPED.reason),
               "rental_verification": (RentalVerificationCheck.check_id, RentalVerificationMessages.FILLER_VERIFIED.reason)}
    for name, (check_id, reason) in reasons.items():
        decisions = [check.get("decision") for check in record.get("checks", ())
                     if check.get("check") == name and check.get("target") == record["executor_uuid"]]
        if len(decisions) == 1 and decisions[0] and decisions[0]["verdict"] == "ok" and decisions[0]["reason"] == reason:
            if name == "rental_verification" or (decisions[0].get("evidence") or {}).get("reason") == "rented":
                marks[check_id] = ()
    return IdleMarkEvidence(marks)
