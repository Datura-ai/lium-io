"""One machine earns under one miner hotkey per cycle.

One executor process can sign for two miner hotkeys (MINER_HOTKEY_SS58_ADDRESS plus
DEFAULT_MINER_HOTKEY), so both hotkeys list the same machine and both were scored for it in the
same cycle. DuplicateExecutorCheck cannot see it: its Redis set comes from the backend, keyed per
hotkey, and the backend keeps one row for the shared executor UUID.

Copies the validator reached on one SSH endpoint are one machine and one hotkey keeps the score;
matches on node-reported values (executor UUID, listed ip:port, GPU UUID) are logged only.
"""

import logging

import pytest
from core import validator as validator_module
from core.validator import settle_cycle_results
from core.wave_publisher import specs_to_publish
from datura.requests.miner_requests import ExecutorSSHInfo
from incentive.miner_incentive_log import MinerLogLine
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse
from services.task.checks.duplicate_executor import (
    ACROSS_MINERS_OUTCOME,
    MATCH_EXECUTOR_UUID,
    MATCH_GPU_UUID,
    MATCH_IP_PORT,
    MATCH_SSH_ENDPOINT,
    MATCH_SSH_HOST_KEY,
    keep_one_executor_per_gpu,
    keep_one_miner_per_executor,
)
from services.task.models import JobResult

# Substrate dev keys; in SS58 string order BOB < CHARLIE < ALICE.
ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
BOB = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
CHARLIE = "5FLSigC9HGRKVhB9FiEo4Y3koPsNmBmLJbpXg2mp1hXcS59Y"
H200 = "NVIDIA H200"
REASON = "EXECUTOR_DUPLICATE_ACROSS_MINERS"


def _result(
    executor_uuid: str,
    *,
    address: str = "198.51.100.7",
    port: int = 8001,
    ssh_port: int = 2200,
    gpu_uuids: tuple[str, ...] = (),
    score: float = 1.0,
    is_rented: bool = False,
) -> JobResult:
    return JobResult(
        spec={"gpu": {"count": 8, "details": [{"name": H200, "uuid": u} for u in gpu_uuids]}},
        executor_info=ExecutorSSHInfo(
            uuid=executor_uuid,
            address=address,
            port=port,
            ssh_username="root",
            ssh_port=ssh_port,
            python_path="/usr/bin/python3",
            root_dir="/root/app",
        ),
        score=score,
        job_score=score,
        job_batch_id="2026-10-06 15:00:00",
        log_status="info",
        log_text="Validation task completed",
        gpu_model=H200,
        gpu_count=8,
        is_rented=is_rented,
    )


def _assert_zeroed(result: JobResult, kept_by: str) -> None:
    assert (result.score, result.job_score) == (0, 0)
    assert not result.is_successful
    assert result.duplicate_kept_by == kept_by
    assert result.failure_reason_code == REASON
    assert result.validation_event.reason_code == REASON
    assert MinerLogLine.validation_failure_code(result) == REASON


def _assert_untouched(result: JobResult) -> None:
    assert (result.score, result.job_score) == (1.0, 1.0)
    assert result.duplicate_kept_by is None
    assert result.failure_reason_code is None


def _across_miner_logs(caplog) -> list:
    return [r.msg for r in caplog.records if getattr(r.msg, "extra", {}).get("outcome") == ACROSS_MINERS_OUTCOME]


@pytest.mark.parametrize("order", [(BOB, ALICE), (ALICE, BOB)], ids=["keeper-first", "keeper-last"])
def test_one_executor_under_two_hotkeys_is_scored_once_under_the_first_hotkey(order):
    copies = {BOB: _result("0ec12c01-5f62"), ALICE: _result("0EC12C01-5f62")}

    duplicates = keep_one_miner_per_executor({hotkey: [copies[hotkey]] for hotkey in order})

    _assert_untouched(copies[BOB])
    _assert_zeroed(copies[ALICE], kept_by=BOB)
    assert copies[ALICE].duplicate_shares_kept_row
    assert [(d.hotkey, d.kept_by, d.matched_on, d.enforced) for d in duplicates] == [
        (ALICE, BOB, MATCH_SSH_ENDPOINT, True)
    ]


def test_two_executor_uuids_on_one_ssh_endpoint_are_one_machine():
    kept, dropped = _result("uuid-a"), _result("uuid-b")

    keep_one_miner_per_executor({ALICE: [dropped], BOB: [kept]})

    _assert_untouched(kept)
    _assert_zeroed(dropped, kept_by=BOB)
    assert not dropped.duplicate_shares_kept_row


def test_a_rented_copy_keeps_the_score():
    idle, rented = _result("uuid-a"), _result("uuid-b", is_rented=True)

    keep_one_miner_per_executor({BOB: [idle], ALICE: [rented]})

    _assert_untouched(rented)
    _assert_zeroed(idle, kept_by=ALICE)


def test_the_hotkey_the_rental_names_keeps_a_shared_rented_executor():
    # both copies read as rented: the rented list is keyed by executor UUID alone
    holder, other = _result("uuid-a", is_rented=True), _result("uuid-a", is_rented=True)
    rented = RentedExecutorsResponse(
        executors={
            "UUID-A": RentedExecutor(
                miner_hotkey=ALICE, executor_ip_address="198.51.100.7", executor_ip_port="8001", pods=[]
            )
        }
    )

    settle_cycle_results({BOB: [other], ALICE: [holder]}, {}, rented)

    _assert_untouched(holder)
    _assert_zeroed(other, kept_by=ALICE)


def test_a_forced_pass_the_validator_did_not_log_in_for_proves_no_endpoint():
    first = _result("uuid-a", ssh_port=0, is_rented=True)
    second = _result("uuid-b", ssh_port=0, is_rented=True)

    keep_one_miner_per_executor({BOB: [first], ALICE: [second]})

    _assert_untouched(first)
    _assert_untouched(second)


def test_every_other_hotkey_on_the_endpoint_loses_its_copy():
    a, b, c = _result("uuid-a"), _result("uuid-b"), _result("uuid-c")

    duplicates = keep_one_miner_per_executor({ALICE: [a], BOB: [b], CHARLIE: [c]})

    _assert_untouched(b)
    _assert_zeroed(a, kept_by=BOB)
    _assert_zeroed(c, kept_by=BOB)
    assert sorted(d.hotkey for d in duplicates) == sorted([ALICE, CHARLIE])


@pytest.mark.parametrize(
    "first, second, matched_on",
    [
        (_result("uuid-a", address="198.51.100.7"), _result("uuid-a", address="203.0.113.9"), MATCH_EXECUTOR_UUID),
        (_result("uuid-a", ssh_port=2200), _result("uuid-b", ssh_port=2201), MATCH_IP_PORT),
        (
            _result("uuid-a", address="198.51.100.7", gpu_uuids=("GPU-1", "GPU-2")),
            _result("uuid-b", address="203.0.113.9", gpu_uuids=("GPU-2",)),
            MATCH_GPU_UUID,
        ),
    ],
    ids=["executor-uuid", "listed-ip-port", "gpu-uuid"],
)
def test_a_node_reported_match_on_another_endpoint_is_logged_and_never_zeroed(caplog, first, second, matched_on):
    with caplog.at_level(logging.WARNING):
        duplicates = keep_one_miner_per_executor({BOB: [first], ALICE: [second]})

    _assert_untouched(first)
    _assert_untouched(second)
    assert sorted((d.hotkey, d.matched_on, d.kept_by, d.enforced) for d in duplicates) == sorted(
        [(BOB, matched_on, None, False), (ALICE, matched_on, None, False)]
    )
    assert {log.extra["miner_hotkey"] for log in _across_miner_logs(caplog)} == {BOB, ALICE}


FAR = "203.0.113.9"
NODE = "0ec12c01-5f62-4c1e-9a55-0d1f2b3c4d5e"


def _settle(results: dict[str, list[JobResult]], owners: dict[str, str]) -> None:
    settle_cycle_results(results, {}, RentedExecutorsResponse(executors={}, executor_owner_hotkeys=owners))


@pytest.mark.parametrize("spelling", [NODE, NODE.upper(), NODE.replace("-", "")])
def test_a_uuid_scores_under_its_listed_hotkey_on_any_endpoint(caplog, spelling):
    other, listed = _result(spelling, address=FAR), _result(NODE)

    with caplog.at_level(logging.WARNING):
        _settle({BOB: [other], ALICE: [listed]}, {NODE: ALICE})

    _assert_untouched(listed)
    _assert_zeroed(other, kept_by=ALICE)
    assert specs_to_publish([other]) == []
    enforced = [log.extra["miner_hotkey"] for log in _across_miner_logs(caplog) if log.extra["enforced"]]
    assert enforced == [BOB]


def test_the_listed_hotkey_keeps_the_score_on_one_endpoint():
    # BOB sorts first, so without the list BOB would keep it
    other, listed = _result(NODE), _result(NODE)

    _settle({BOB: [other], ALICE: [listed]}, {NODE: ALICE})

    _assert_untouched(listed)
    _assert_zeroed(other, kept_by=ALICE)


@pytest.mark.parametrize(
    "owners, listed_scores",
    [({}, True), ({"uuid-z": CHARLIE}, True), ({NODE: ALICE}, False), ({NODE: CHARLIE}, True)],
    ids=["no-list", "not-in-the-list", "listed-copy-failed", "listed-hotkey-not-in-the-cycle"],
)
def test_without_a_scored_listed_copy_the_scores_stay(owners, listed_scores):
    first, second = _result(NODE, address=FAR), _result(NODE, score=1.0 if listed_scores else 0.0)

    _settle({BOB: [first], ALICE: [second]}, owners)

    _assert_untouched(first)
    assert second.score == (1.0 if listed_scores else 0)


def test_one_machine_whose_uuid_is_listed_under_a_third_hotkey_still_scores_once():
    first, second = _result(NODE), _result(NODE)

    _settle({BOB: [first], ALICE: [second]}, {NODE: CHARLIE})

    _assert_untouched(first)
    _assert_zeroed(second, kept_by=BOB)


def test_a_listed_copy_that_lost_its_endpoint_takes_no_score_from_the_other_copy():
    # ALICE's listed copy shares a machine with CHARLIE's rented one and loses there; BOB's copy must then stay
    listed, rented, far = _result(NODE), _result("uuid-b", is_rented=True), _result(NODE, address=FAR)

    _settle({ALICE: [listed], CHARLIE: [rented], BOB: [far]}, {NODE: ALICE})

    _assert_zeroed(listed, kept_by=CHARLIE)
    _assert_untouched(rented)
    _assert_untouched(far)


def test_a_listed_copy_that_loses_its_gpu_to_a_sibling_takes_no_score_from_the_other_copy():
    listed = _result(NODE, gpu_uuids=("GPU-1",))
    sibling = _result("uuid-b", address="192.0.2.4", gpu_uuids=("GPU-1",), is_rented=True)
    far = _result(NODE, address=FAR)

    _settle({ALICE: [listed, sibling], BOB: [far]}, {NODE: ALICE})

    assert (listed.score, listed.failure_reason_code) == (0, GPU_ALIAS_REASON)
    _assert_untouched(sibling)
    _assert_untouched(far)


def test_a_listed_copy_that_loses_its_gpu_to_a_sibling_does_not_win_a_shared_endpoint():
    listed = _result(NODE, gpu_uuids=("GPU-1",))
    sibling = _result("uuid-b", address="192.0.2.4", gpu_uuids=("GPU-1",), is_rented=True)
    other = _result(NODE)

    _settle({ALICE: [listed, sibling], BOB: [other]}, {NODE: ALICE})

    assert listed.score == 0
    _assert_untouched(sibling)
    _assert_untouched(other)


def test_one_endpoint_with_a_rented_and_an_idle_node():
    rented, idle = _result(NODE, is_rented=True), _result("uuid-b")

    _settle({ALICE: [rented], BOB: [idle]}, {NODE: CHARLIE})

    _assert_untouched(rented)
    _assert_zeroed(idle, kept_by=ALICE)


def test_an_endpoint_goes_to_the_copy_whose_uuid_did_not_score_elsewhere():
    # BOB sorts first, but its UUID scores under ALICE on another endpoint
    listed, copy, own = _result(NODE), _result(NODE, address=FAR), _result("uuid-b", address=FAR)

    _settle({ALICE: [listed], BOB: [copy], CHARLIE: [own]}, {NODE: ALICE})

    _assert_untouched(listed)
    _assert_untouched(own)
    _assert_zeroed(copy, kept_by=CHARLIE)
    assert specs_to_publish([copy]) == []


def test_a_single_hotkey_is_unaffected():
    own_repeat = [_result("uuid-a"), _result("uuid-b")]
    other = [_result("uuid-x", address="203.0.113.9", gpu_uuids=("GPU-7",))]

    assert keep_one_miner_per_executor({BOB: own_repeat, ALICE: other}) == []
    for result in own_repeat + other:
        _assert_untouched(result)


def test_an_unscored_copy_takes_no_part():
    scored, failed = _result("uuid-a"), _result("uuid-a", score=0)

    assert keep_one_miner_per_executor({BOB: [failed], ALICE: [scored]}) == []
    _assert_untouched(scored)


def test_enforce_logs_both_hotkeys(caplog):
    with caplog.at_level(logging.WARNING):
        keep_one_miner_per_executor({BOB: [_result("uuid-a")], ALICE: [_result("uuid-a")]})

    logged = _across_miner_logs(caplog)
    assert [(log.extra["miner_hotkey"], log.extra["kept_by_hotkey"], log.extra["enforced"]) for log in logged] == [
        (ALICE, BOB, True)
    ]


def test_the_tier_counts_a_shared_machine_once():
    results = {BOB: [_result("uuid-a")], ALICE: [_result("uuid-a")]}

    assert settle_cycle_results(results, {}) == {H200: 8}


def test_a_failing_duplicate_pass_leaves_the_cycle_scoring(monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(validator_module, "keep_one_miner_per_executor", broken)
    results = {BOB: [_result("uuid-a")], ALICE: [_result("uuid-a")]}

    assert settle_cycle_results(results, {}) == {H200: 16}


def test_only_a_zeroed_copy_of_the_keepers_own_row_is_not_published():
    same_row = {BOB: [_result("uuid-a")], ALICE: [_result("uuid-a")]}
    own_row = {BOB: [_result("uuid-a")], ALICE: [_result("uuid-b")]}
    keep_one_miner_per_executor(same_row)
    keep_one_miner_per_executor(own_row)

    assert specs_to_publish(same_row[ALICE]) == []
    assert specs_to_publish(own_row[ALICE]) == own_row[ALICE]
    assert specs_to_publish(same_row[BOB]) == same_row[BOB]


HOST_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIexamplehostkeyexamplehostkeyexamplehostk"


def _verified(result: JobResult, host_key: str = HOST_KEY) -> JobResult:
    result.executor_info.ssh_host_key = host_key
    result.ssh_host_key_verified = True
    return result


def _host_key_matches(duplicates) -> list[tuple[str, str]]:
    return sorted((d.hotkey, d.executor_uuid) for d in duplicates if d.matched_on == MATCH_SSH_HOST_KEY)


def test_one_host_key_on_two_endpoints_under_two_hotkeys_is_logged_and_never_zeroed():
    direct = _verified(_result("uuid-a", address="198.51.100.7"))
    relayed = _verified(_result("uuid-b", address="203.0.113.9", port=8002))

    duplicates = keep_one_miner_per_executor({BOB: [direct], ALICE: [relayed]})

    _assert_untouched(direct)
    _assert_untouched(relayed)
    assert _host_key_matches(duplicates) == sorted([(BOB, "uuid-a"), (ALICE, "uuid-b")])
    assert all(d.kept_by is None and not d.enforced for d in duplicates)


def test_one_host_key_on_two_ports_under_one_hotkey_is_logged():
    first = _verified(_result("uuid-a", ssh_port=2200))
    second = _verified(_result("uuid-b", port=8002, ssh_port=2201))

    duplicates = keep_one_miner_per_executor({BOB: [first, second]})

    _assert_untouched(first)
    _assert_untouched(second)
    assert _host_key_matches(duplicates) == [(BOB, "uuid-a"), (BOB, "uuid-b")]


def test_a_host_key_the_validator_did_not_verify_matches_nothing():
    first = _verified(_result("uuid-a", ssh_port=2200))
    unverified = _result("uuid-b", port=8002, ssh_port=2201)
    unverified.executor_info.ssh_host_key = HOST_KEY

    assert _host_key_matches(keep_one_miner_per_executor({BOB: [first, unverified]})) == []


def test_two_nodes_with_their_own_host_keys_match_nothing():
    first = _verified(_result("uuid-a", ssh_port=2200))
    second = _verified(_result("uuid-b", port=8002, ssh_port=2201), host_key=HOST_KEY + "2")

    assert _host_key_matches(keep_one_miner_per_executor({BOB: [first, second]})) == []


GPU_ALIAS_REASON = "EXECUTOR_GPU_ALIAS"


def test_one_miners_executors_sharing_a_gpu_uuid_score_once():
    kept = _result("uuid-a", gpu_uuids=("GPU-1", "GPU-2"))
    alias = _result("uuid-b", address="203.0.113.9", gpu_uuids=("GPU-2", "GPU-3"))
    other = _result("uuid-c", gpu_uuids=("GPU-9",))

    aliases = keep_one_executor_per_gpu({BOB: [alias, kept, other]})

    assert aliases == [(BOB, alias)]
    _assert_untouched(kept)
    _assert_untouched(other)
    assert (alias.score, alias.job_score) == (0, 0)
    assert alias.failure_reason_code == GPU_ALIAS_REASON
    assert alias.validation_event.reason_code == GPU_ALIAS_REASON


def test_two_spellings_of_one_gpu_uuid_are_one_card():
    kept = _result("uuid-a", gpu_uuids=("GPU-ABC-1",))
    alias = _result("uuid-b", address="203.0.113.9", gpu_uuids=(" gpu-abc-1 ",))

    assert keep_one_executor_per_gpu({BOB: [alias, kept]}) == [(BOB, alias)]
    _assert_untouched(kept)


def test_gpu_alias_keeps_the_rented_copy_and_ignores_other_miners():
    idle = _result("uuid-a", gpu_uuids=("GPU-1",))
    rented = _result("uuid-b", gpu_uuids=("GPU-1",), is_rented=True)
    # another miner reporting the same card is not this pass's business
    other = _result("uuid-c", gpu_uuids=("GPU-1",))

    aliases = keep_one_executor_per_gpu({BOB: [idle, rented], ALICE: [other]})

    assert aliases == [(BOB, idle)]
    assert (idle.score, idle.job_score) == (0, 0)
    _assert_untouched(rented)
    _assert_untouched(other)


def test_gpu_alias_ignores_one_executors_repeat_and_unscored_copies():
    first = _result("uuid-a", gpu_uuids=("GPU-1",))
    repeat = _result("UUID-A", gpu_uuids=("GPU-1",))
    failed = _result("uuid-b", gpu_uuids=("GPU-1",), score=0.0)

    assert keep_one_executor_per_gpu({BOB: [first, repeat, failed]}) == []
    _assert_untouched(first)
    _assert_untouched(repeat)
