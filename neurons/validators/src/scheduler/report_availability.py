"""Compare individual availability contributions before the full ordered run is known."""
from services.task.availability import run_availability_errors
from services.task.checks.login_user import LoginUserCheck
from services.task.messages import LoginUserMessages, render_message


def login_availability_contribution(record: dict) -> list[dict] | None:
    # This is the contribution of the login check if reached, before rental and GPU holds.
    if record.get("rental_unchanged") is not True:
        return None
    decisions = [check.get("decision") for check in record["checks"]
                 if check["check"] == "login_user" and check["target"] == record["executor_uuid"]]
    if len(decisions) != 1 or not decisions[0]:
        return None
    decision = decisions[0]
    uid = (decision.get("evidence") or {}).get("login_uid")
    if type(uid) is not int or uid < 0:
        return None
    passed = uid == 0
    if decision["verdict"] != ("ok" if passed else "failed") or not passed and decision.get("reason") != "not_root":
        return None
    template = LoginUserMessages.ROOT if passed else LoginUserMessages.NOT_ROOT
    event = render_message(template, ctx=None, check_id=LoginUserCheck.check_id)
    return run_availability_errors(passed, [event])
