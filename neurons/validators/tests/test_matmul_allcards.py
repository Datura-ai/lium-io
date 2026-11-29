"""DAH-2671 item 3 — full-matmul-all-cards work-proof.

RED→GREEN: before this change the work-proof ran ONE process with no device selection, so cards
1..N-1 were never touched and a 1-GPU host advertising 8 passed. Now every claimed card gets its
own challenge, pinned with CUDA_VISIBLE_DEVICES=<card UUID>, timed in aggregate on the validator:
  - a 1-real-card host under an 8-GPU claim fails device selection → fails under enforcement;
  - a claimed card CUDA cannot see exits 0 with `UUID:  None` → that card fails (no exit-status pass);
  - an honest 8-card host passes;
  - an aggregate wall-clock over threshold fails under enforcement, only emits under shadow;
  - a single-card (legacy) executor is never judged by the all-cards path (probe returns None);
  - a multi-card claim the probe cannot run (unsized model, no details, our cipher) fails closed.
"""
import re
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import services.matrix_validation_service as mvs


@pytest.fixture
def svc(monkeypatch):
    """Real ValidationService with a fully mocked native wrapper (no .so on the test host)."""
    wrapper = MagicMock(name="DMCompVerifyWrapper")
    wrapper.DMCompVerify_new.return_value = "ptr"
    wrapper.getCipherText.return_value = "deadbeef"
    monkeypatch.setattr(mvs, "DMCompVerifyWrapper", lambda *a, **k: wrapper)
    service = mvs.ValidationService()
    real_evaluate = service.evaluate_matmul_output

    def evaluate(challenge, *, stdout, stderr=""):
        # a real card's right answer to its own challenge; anything else is judged for real
        if stdout == ANSWER:
            return mvs.ValidationResult(success=True, sealed=True)
        return real_evaluate(challenge, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(service, "evaluate_matmul_output", evaluate)
    return service


ANSWER = "RIGHT_ANSWER"


def _executor():
    return SimpleNamespace(root_dir="/root/app", python_path="/usr/bin/python")


def _spec(count, model="NVIDIA H100 80GB HBM3"):
    return {
        "gpu": {
            "count": count,
            "details": [
                {"name": model, "uuid": f"GPU-{i}", "capacity": 81920} for i in range(count)
            ],
        }
    }


def _card_index(cmd: str) -> int:
    # each card is pinned by its UUID (GPU-<i> in _spec), or by its index when it has none
    pin = cmd.split("CUDA_VISIBLE_DEVICES=")[1].split(" ")[0]
    return int(pin.removeprefix("GPU-"))


def _ssh(real_cards: int):
    # a host with `real_cards` genuine GPUs: indices past that fail device selection (invalid ordinal)
    async def run(cmd, *args, **kwargs):
        if "CUDA_VISIBLE_DEVICES=" in cmd:
            if _card_index(cmd) < real_cards:
                return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")
            return SimpleNamespace(exit_status=1, stdout="", stderr="invalid device ordinal")
        # single-card fallback path (no device prefix) — benign output.
        return SimpleNamespace(exit_status=0, stdout="UUID: x", stderr="")

    return SimpleNamespace(run=run)


def _flags(monkeypatch, *, enforce):
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_CHECK_ENABLED", True, raising=False)
    monkeypatch.setattr(
        mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", enforce, raising=False
    )


@pytest.mark.asyncio
async def test_spoof_one_card_under_eight_claim_fails_under_enforcement(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=_ssh(real_cards=1),
        executor_info=_executor(),
        default_extra={},
        machine_spec=_spec(8),
    )
    assert result.success is False
    assert result.error_message.startswith("All-cards GPU work-proof failed")


@pytest.mark.asyncio
async def test_a_filler_sample_skips_the_all_cards_probe(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=_ssh(real_cards=1),
        executor_info=_executor(),
        default_extra={},
        machine_spec=_spec(8),
        probe_all_cards=False,
    )
    assert not result.error_message.startswith("All-cards GPU work-proof failed")


@pytest.mark.parametrize(
    ("model", "capacity", "challenge_vram_mb"),
    [
        ("NVIDIA H100 80GB HBM3", 81920, 73728),
        # memory-modded cards arrive under the base card's raw name; each card is sized to the modded memory
        ("NVIDIA GeForce RTX 4090", 49140, 44237),
        ("NVIDIA GeForce RTX 4080", 32760, 29491),
        ("NVIDIA GeForce RTX 4080 SUPER", 32760, 29491),
    ],
)
@pytest.mark.asyncio
async def test_honest_eight_cards_probe_passes(svc, monkeypatch, model, capacity, challenge_vram_mb):
    spec = _spec(8, model)
    for detail in spec["gpu"]["details"]:
        detail["capacity"] = capacity
    calls = MagicMock(wraps=svc._card_challenge)
    monkeypatch.setattr(svc, "_card_challenge", calls)

    probe = await svc.probe_all_claimed_cards(_ssh(real_cards=8), _executor(), {}, spec)

    assert probe is not None
    assert probe.passed is True
    assert len(probe.per_card) == 8
    assert all(card["ok"] for card in probe.per_card)
    assert [call.args[1] for call in calls.call_args_list] == [challenge_vram_mb] * 8




@pytest.mark.asyncio
async def test_each_card_answers_a_challenge_keyed_to_it_alone_and_its_sealed_metrics_come_back(
    svc, monkeypatch
):
    # DAH-6241: every card's own cc and SM count, read from its own sealed answer
    _flags(monkeypatch, enforce=False)
    keyed_to: list[str] = []
    svc.wrapper.generateChallenge.side_effect = lambda ptr, seed, machine_info, uuid: keyed_to.append(
        machine_info
    )

    def sealed_answer(challenge, *, stdout, stderr=""):
        card = challenge.log_extra.get("card_uuid")  # None: the capability run itself
        sm_count = 108 if card == "GPU-3" else 132
        return mvs.ValidationResult(
            success=True, sealed=True, metrics={"cc": "9.0", "sm_count": sm_count, "card": card}
        )

    monkeypatch.setattr(svc, "evaluate_matmul_output", sealed_answer)

    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=_ssh(real_cards=8),
        executor_info=_executor(),
        default_extra={},
        machine_spec=_spec(8),
    )

    assert sorted(result.card_metrics) == list(range(8))
    assert result.card_metrics[3]["sm_count"] == 108
    assert all(result.card_metrics[i]["card"] == f"GPU-{i}" for i in range(8))
    per_card_keys = [json.loads(info) for info in keyed_to if json.loads(info)["gpu_count"] == 1]
    assert [key["uuids"] for key in per_card_keys] == [f"GPU-{i}" for i in range(8)]


@pytest.mark.asyncio
async def test_a_card_whose_answer_is_not_sealed_gives_no_metrics_and_still_passes_the_work_proof(
    svc, monkeypatch
):
    _flags(monkeypatch, enforce=True)
    monkeypatch.setattr(
        svc,
        "evaluate_matmul_output",
        lambda challenge, *, stdout, stderr="": mvs.ValidationResult(
            success=True, sealed=False, metrics={"cc": "8.0", "sm_count": 108}
        ),
    )

    probe = await svc.probe_all_claimed_cards(_ssh(real_cards=8), _executor(), {}, _spec(8))

    assert probe.passed is True
    assert all(card["seal_ok"] is False and "metrics" not in card for card in probe.per_card)


def _ssh_cuda_blind(real_cards: int):
    # a run pinned to a card CUDA cannot see still exits 0 and prints `UUID:  None`
    async def run(cmd, *args, **kwargs):
        if "CUDA_VISIBLE_DEVICES=" in cmd and _card_index(cmd) < real_cards:
            return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")
        return SimpleNamespace(
            exit_status=0, stdout="UUID:  None", stderr="CUDA error: no CUDA-capable device is detected"
        )

    return SimpleNamespace(run=run)


@pytest.mark.asyncio
async def test_a_claimed_card_cuda_cannot_see_fails_even_though_its_run_exits_zero(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)

    probe = await svc.probe_all_claimed_cards(_ssh_cuda_blind(real_cards=1), _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.failure_reason == "7/8 card(s) failed device work-proof"
    assert [c["reason"] for c in probe.per_card] == [""] + ["no_answer"] * 7
    # card 0 answered, so the others' silence is theirs: no live-workload waiver (lio#2305 review)
    assert probe.no_card_answered is False

    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=_ssh_cuda_blind(real_cards=1), executor_info=_executor(), default_extra={}, machine_spec=_spec(8)
    )
    assert result.success is False
    assert result.error_message.startswith("All-cards GPU work-proof failed")
    assert result.all_cards_no_answer is False
    assert result.all_cards_wrong_answer is False  # DAH-6332: no card answered wrong


@pytest.mark.asyncio
async def test_a_wrong_answer_on_one_card_is_never_a_no_answer(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)

    async def run(cmd, *args, **kwargs):
        if _card_index(cmd) == 5:
            return SimpleNamespace(exit_status=0, stdout="UUID: someone-elses", stderr="")
        return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")

    probe = await svc.probe_all_claimed_cards(SimpleNamespace(run=run), _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.per_card[5]["reason"] == "wrong_answer"
    assert probe.no_card_answered is False

    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=SimpleNamespace(run=run), executor_info=_executor(), default_extra={}, machine_spec=_spec(8)
    )
    assert result.all_cards_wrong_answer is True  # DAH-6332


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        (_spec(8, model="NVIDIA Imaginary 9000"), "no work-proof size"),
        ({"gpu": {"count": 8, "details": []}}, "no card details"),
    ],
)
@pytest.mark.asyncio
async def test_a_multi_card_claim_the_probe_cannot_run_fails_closed(svc, monkeypatch, spec, reason):
    _flags(monkeypatch, enforce=True)
    for detail in spec["gpu"]["details"]:
        detail["capacity"] = 1

    probe = await svc.probe_all_claimed_cards(_ssh(real_cards=8), _executor(), {}, spec)

    assert probe is not None and probe.passed is False
    assert reason in probe.failure_reason
    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=_ssh(real_cards=8), executor_info=_executor(), default_extra={}, machine_spec=spec
    )
    assert result.error_message.startswith("All-cards GPU work-proof failed: not probed")


@pytest.mark.asyncio
async def test_our_own_cipher_failure_fails_the_probe_rather_than_skipping_it(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    svc.wrapper.getCipherText.return_value = ""

    probe = await svc.probe_all_claimed_cards(_ssh(real_cards=8), _executor(), {}, _spec(8))

    assert probe.passed is False
    assert "cipher" in probe.failure_reason


@pytest.mark.asyncio
async def test_a_single_card_host_is_proven_by_the_single_card_run(svc):
    assert await svc.probe_all_claimed_cards(_ssh(real_cards=1), _executor(), {}, _spec(1)) is None


@pytest.mark.parametrize(("cards", "threshold"), [(8, 90), (12, 180), (14, 180)])
@pytest.mark.parametrize("over", [False, True])
@pytest.mark.asyncio
async def test_the_wall_clock_is_the_wave_bound_times_the_waves(svc, monkeypatch, cards, threshold, over):
    _flags(monkeypatch, enforce=True)
    monkeypatch.setattr(mvs, "allcards_wall_clock_seconds", lambda *_: 90)  # one wave's bound; its value is tested below
    # over: the first run and its retry are both over the limit
    elapsed = threshold + (1.0 if over else -1.0)
    ticks = iter([0.0, elapsed, 0.0, elapsed])
    monkeypatch.setattr(mvs.time, "perf_counter", lambda: next(ticks))

    probe = await svc.probe_all_claimed_cards(_ssh(real_cards=cards), _executor(), {}, _spec(cards))

    assert probe.over_wall_clock is over
    assert probe.passed is not over


@pytest.mark.parametrize(
    ("model", "cards", "elapsed", "over"),
    [
        # B300 runs ~84.5 s for its sized work: the slowest honest pass seen (89.98 s) no longer sits on a 90 s line
        ("NVIDIA B300 SXM6 AC", 8, 89.98, False),
        ("NVIDIA B300 SXM6 AC", 8, 2 * 84.5, True),  # half the cards, two runs each
        ("NVIDIA B300 SXM6 AC", 12, 2 * 89.98, False),  # two waves
        # H200 runs ~29 s: the claim served by half its cards (~58 s) was inside 90 s and is now over
        ("NVIDIA H200", 8, 34.0, False),
        ("NVIDIA H200", 8, 2 * 28.8, True),
        # H100 runs ~22.9 s (median) with honest passes up to ~42.6 s: its rate covers the slowest one, and the
        # claim served by half its cards (2 x the median) is over
        ("NVIDIA H100 80GB HBM3", 8, 42.6, False),
        ("NVIDIA H100 80GB HBM3", 8, 2 * 22.9, True),
        # a model with no shadow run (H100 PCIe) is bounded by the slowest calibrated rate x its own sized work, not 90 s
        ("NVIDIA H100 PCIe", 8, 900.0, False),
        ("NVIDIA H100 PCIe", 8, 1000.0, True),
    ],
)
@pytest.mark.asyncio
async def test_the_wall_clock_follows_the_work_a_calibrated_model_is_sized_to(svc, monkeypatch, model, cards, elapsed, over):
    _flags(monkeypatch, enforce=True)
    ticks = iter([0.0, elapsed, 0.0, elapsed])
    monkeypatch.setattr(mvs.time, "perf_counter", lambda: next(ticks))

    probe = await svc.probe_all_claimed_cards(_ssh(real_cards=cards), _executor(), {}, _spec(cards, model))

    assert probe.over_wall_clock is over
    assert probe.passed is not over


def test_an_uncalibrated_model_gets_the_slowest_rate_with_90_s_only_as_a_floor():
    from services.gpu_spec_table import MATMUL_PROOF_SECONDS_PER_GB

    slowest = max(MATMUL_PROOF_SECONDS_PER_GB.values())
    h100_pcie = "NVIDIA H100 PCIe"
    assert h100_pcie not in MATMUL_PROOF_SECONDS_PER_GB
    sized = mvs.matmul_probe_vram_mb(h100_pcie)
    bound = mvs.allcards_wall_clock_seconds(h100_pcie, sized)
    assert bound == round(mvs.MATMUL_ALLCARDS_WALL_CLOCK_MARGIN * slowest * sized / 1024, 1) > 90
    assert "NVIDIA L4" not in MATMUL_PROOF_SECONDS_PER_GB
    assert mvs.allcards_wall_clock_seconds("NVIDIA L4", 1024) == mvs.MATMUL_ALLCARDS_WALL_CLOCK_SECONDS


@pytest.mark.parametrize(
    ("model", "arrives_after"),
    [
        # review case: an uncalibrated model's valid answer after the old fixed 120 s, still inside its allowance
        ("NVIDIA H100 PCIe", 130.0),
        # a fast model whose allowance is under 120 s keeps the 120 s transport floor
        ("NVIDIA H200", 110.0),
    ],
)
@pytest.mark.asyncio
async def test_each_cards_transport_deadline_is_its_waves_allowance(svc, monkeypatch, model, arrives_after):
    _flags(monkeypatch, enforce=True)
    deadlines = []

    async def run(cmd, *args, timeout=None, **kwargs):
        # the transport gives up at `timeout`; the card's answer is scheduled `arrives_after` seconds in
        deadlines.append(timeout)
        if arrives_after > timeout:
            raise TimeoutError
        return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")

    probe = await svc.probe_all_claimed_cards(SimpleNamespace(run=run), _executor(), {}, _spec(8, model))

    allowance = mvs.allcards_wall_clock_seconds(model, mvs.matmul_probe_vram_mb(model))
    assert set(deadlines) == {max(mvs.MATRIX_VERIFY_TIMEOUT_SECONDS, allowance)}
    assert probe.passed is True


def _recording(ssh, monkeypatch):
    # the per-card deadlines each matmul run was given, in order; a hung card uses up its whole deadline on the
    # validator's clock (cards run together, so card 0 hanging moves the clock once per run; card 0 hangs in each test)
    deadlines = []
    clock = [0.0]
    monkeypatch.setattr(mvs.time, "monotonic", lambda: clock[0])
    real_run = ssh.run

    async def run(cmd, *args, timeout=None, **kwargs):
        if "CUDA_VISIBLE_DEVICES=" in cmd:
            deadlines.append(timeout)
        try:
            return await real_run(cmd, *args, timeout=timeout, **kwargs)
        except TimeoutError:
            if _card_index(cmd) == 0:
                clock[0] += timeout
            raise

    return SimpleNamespace(run=run), deadlines


@pytest.mark.asyncio
async def test_a_hung_card_under_the_work_limit_fails_as_timeout_after_retry(svc, monkeypatch):
    # plenty of task time: the card's own work limit sets the deadline, so a hung card is the card's doing
    _flags(monkeypatch, enforce=True)
    scripted, _ = _ssh_scripted({0: ["timeout", "timeout"]})
    ssh, deadlines = _recording(scripted, monkeypatch)
    model = "NVIDIA H100 PCIe"

    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=ssh, executor_info=_executor(), default_extra={}, machine_spec=_spec(8, model), seconds_left=10_000
    )

    work = max(mvs.MATRIX_VERIFY_TIMEOUT_SECONDS, mvs.allcards_wall_clock_seconds(model, mvs.matmul_probe_vram_mb(model)))
    assert set(deadlines) == {work}
    assert result.success is False
    assert result.error_message.startswith("All-cards GPU work-proof failed")
    assert "1/8 card(s) failed" in result.error_message


_ALL_EIGHT_HUNG = {card: ["timeout", "timeout"] for card in range(8)}


@pytest.mark.asyncio
async def test_a_slower_card_cut_by_task_time_beside_answered_cards_gets_no_verdict(svc, monkeypatch):
    # review QA: an honest card can be slower than its peers, so the others answering in time does not make the
    # one our task time cut short a failure
    _flags(monkeypatch, enforce=True)
    scripted, _ = _ssh_scripted({0: ["timeout", "timeout"]})
    ssh, _ = _recording(scripted, monkeypatch)

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8, "NVIDIA H100 PCIe"), seconds_left=600.0)

    assert probe.out_of_task_time is True
    assert probe.per_card[0]["reason"] == mvs.ALLCARDS_TASK_TIME_REASON
    assert probe.passed is False and probe.failure_reason.startswith(f"not probed: {mvs.ALLCARDS_TASK_TIME_REASON}")


@pytest.mark.asyncio
async def test_another_cards_own_failure_beside_task_time_is_a_verdict(svc, monkeypatch):
    # review: a card's empty output is the node's failure even when the other cards ran out of our task time
    _flags(monkeypatch, enforce=True)
    scripted, _ = _ssh_scripted({**_ALL_EIGHT_HUNG, 1: ["", ""]})
    ssh, _ = _recording(scripted, monkeypatch)

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8, "NVIDIA H100 PCIe"), seconds_left=600.0)

    assert probe.per_card[1]["reason"] == "empty_output"
    assert probe.out_of_task_time is False
    assert probe.passed is False and probe.failure_reason.startswith("8/8 card(s) failed")


@pytest.mark.asyncio
async def test_a_hung_card_in_shadow_leaves_the_rental_probe_its_declared_time(svc, monkeypatch):
    # review QA: with the proof's cap kept back for the later checks, a hung card's first run and retry end before
    # the rental probe's declared time, so the probe still runs; the cut proof is no verdict
    from services.task.checks.rental_probe import _MIN_TASK_SECONDS_LEFT

    _flags(monkeypatch, enforce=False)
    scripted, _ = _ssh_scripted({0: ["timeout", "timeout"]})
    ssh, deadlines = _recording(scripted, monkeypatch)
    task_left = 900.0
    single_card = mvs.MATRIX_VERIFY_TIMEOUT_SECONDS
    # as capability passes it
    seconds_left = task_left - single_card - _MIN_TASK_SECONDS_LEFT - mvs.ALLCARDS_MIN_PROOF_SECONDS

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8, "NVIDIA H100 PCIe"), seconds_left=seconds_left)

    spent = deadlines[0] + deadlines[8]
    assert task_left - spent - single_card >= _MIN_TASK_SECONDS_LEFT
    assert probe.out_of_task_time is True


@pytest.mark.asyncio
async def test_the_recheck_with_little_time_left_still_proves_healthy_cards(svc, monkeypatch):
    # review QA: the recheck passes all that is left and the proof keeps nothing back for a single-card run that
    # does not follow it, so healthy cards are run and pass, and the hold can clear
    _flags(monkeypatch, enforce=False)
    scripted, calls = _ssh_scripted({})
    ssh, deadlines = _recording(scripted, monkeypatch)

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(2), seconds_left=465.0)

    assert len(calls["matmuls"]) == 2 and all(deadline > 0 for deadline in deadlines)
    assert probe.passed is True


@pytest.mark.asyncio
async def test_a_deadline_set_by_task_time_fails_as_our_budget_and_both_runs_fit_it(svc, monkeypatch):
    # an uncalibrated model's work limit is longer than the task has left: the task time sets the deadline,
    # both runs fit inside it, and when no card answers under it the timeouts are our budget, never the cards'
    _flags(monkeypatch, enforce=True)
    scripted, _ = _ssh_scripted(_ALL_EIGHT_HUNG)
    ssh, deadlines = _recording(scripted, monkeypatch)
    model = "NVIDIA H100 PCIe"
    seconds_left = 600.0
    assert mvs.allcards_wall_clock_seconds(model, mvs.matmul_probe_vram_mb(model)) > seconds_left

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8, model), seconds_left=seconds_left)

    first, retry = deadlines[0], deadlines[8]
    assert first + retry <= seconds_left
    assert probe.out_of_task_time is True
    assert probe.per_card[0]["reason"] == mvs.ALLCARDS_TASK_TIME_REASON
    assert probe.failure_reason.startswith(f"not probed: {mvs.ALLCARDS_TASK_TIME_REASON}")


@pytest.mark.asyncio
async def test_a_node_whose_only_failure_is_our_task_time_gets_no_verdict_under_enforcement(svc, monkeypatch, caplog):
    # no pass and no fail: the single-card run never stands in for the proof, the result says our task time cut
    # it, a per-node line is logged, and the next cycle runs the proof again
    _flags(monkeypatch, enforce=True)
    caplog.set_level(logging.WARNING, logger=mvs.logger.name)
    scripted, _ = _ssh_scripted(_ALL_EIGHT_HUNG)
    single_card_runs = []

    async def run(cmd, *args, **kwargs):
        if "CUDA_VISIBLE_DEVICES=" not in cmd and "pkill -9" not in cmd:
            single_card_runs.append(cmd)  # the single-card capability run, answered right
            return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")
        return await scripted.run(cmd, *args, **kwargs)

    ssh, _ = _recording(SimpleNamespace(run=run), monkeypatch)
    model = "NVIDIA H100 PCIe"

    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=ssh, executor_info=_executor(), default_extra={}, machine_spec=_spec(8, model), seconds_left=600.0
    )

    assert single_card_runs == []
    assert result.success is False
    assert result.all_cards_out_of_task_time is True
    assert result.all_cards_no_answer is False
    assert any(mvs.ALLCARDS_TASK_TIME_LOG in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_no_task_time_left_runs_no_card_and_is_our_budget(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    scripted, calls = _ssh_scripted({})

    probe = await svc.probe_all_claimed_cards(
        scripted, _executor(), {}, _spec(8), seconds_left=0.0
    )

    assert calls["matmuls"] == []
    assert probe.passed is False and probe.out_of_task_time is True


@pytest.mark.parametrize(
    ("reported", "canonical"),
    [
        # the names the shadow data holds, as the driver reports them, reach their model's rate
        ("NVIDIA H100 80GB HBM3", "NVIDIA H100 80GB HBM3"),
        ("Tesla V100-SXM2-32GB", "NVIDIA Tesla V100 Tensor Core GPU"),
        ("NVIDIA A100-SXM4-80GB", "NVIDIA A100-SXM4-80GB"),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA RTX PRO 6000 Blackwell Server Edition"),
    ],
)
def test_a_reported_name_gets_its_canonical_models_rate(reported, canonical):
    from services.gpu_spec_table import MATMUL_PROOF_SECONDS_PER_GB, matmul_proof_seconds_per_gb

    assert matmul_proof_seconds_per_gb(reported) == MATMUL_PROOF_SECONDS_PER_GB[canonical]


def test_every_calibrated_model_is_a_scored_model_with_a_work_proof_size():
    # a rate keyed under a name normalize_gpu_model never returns would silently leave that model on 90 s
    from services.const import GPU_MODEL_RATES
    from services.gpu_spec_table import MATMUL_PROOF_SECONDS_PER_GB

    assert [m for m in MATMUL_PROOF_SECONDS_PER_GB if m not in GPU_MODEL_RATES or not mvs.matmul_probe_vram_mb(m)] == []
    assert mvs.MATMUL_ALLCARDS_WALL_CLOCK_MARGIN < 2  # half the cards doubles the time: it must stay over the bound


def test_both_flags_default_off():
    # validators on the public image pull a release at once: they must not enforce before prod's shadow step
    from core.config import Settings

    fields = Settings.model_fields if hasattr(Settings, "model_fields") else Settings.__fields__
    assert fields["MATMUL_ALLCARDS_CHECK_ENABLED"].default is False
    assert fields["MATMUL_ALLCARDS_ENFORCEMENT_ENABLED"].default is False


def test_every_scored_model_has_a_work_proof_size():
    # an unsized model fails the probe closed, so a model added to the rates needs a size too
    from services.const import GPU_MODEL_RATES

    assert [m for m in GPU_MODEL_RATES if not mvs.matmul_probe_vram_mb(m)] == []


def test_only_an_all_cards_failure_with_no_card_answering_is_open_to_the_live_workload_waiver():
    from services.task.checks.capability import _probe_gave_no_answer

    failed = "All-cards GPU work-proof failed: 7/8 card(s) failed device work-proof"
    assert _probe_gave_no_answer(mvs.ValidationResult(success=False, error_message=failed, all_cards_no_answer=True))
    assert not _probe_gave_no_answer(mvs.ValidationResult(success=False, error_message=failed))


def _ssh_scripted(answers_by_card: dict[int, list[str]]):
    # each card in `answers_by_card` answers its pinned runs from its list in turn ("timeout" raises the
    # run's timeout); every other card answers right; kills are recorded
    calls = {"runs": {card: 0 for card in answers_by_card}, "kills": [], "matmuls": []}

    async def run(cmd, *args, **kwargs):
        if "CUDA_VISIBLE_DEVICES=" in cmd:
            calls["matmuls"].append(cmd)
        if "pkill -9" in cmd:   # the tagged kill (executor_payload.kill_runs)
            calls["kills"].append(cmd)
            return SimpleNamespace(exit_status=0, stdout="", stderr="")
        if "CUDA_VISIBLE_DEVICES=" in cmd and _card_index(cmd) in answers_by_card:
            card = _card_index(cmd)
            answer = answers_by_card[card][calls["runs"][card]]
            calls["runs"][card] += 1
            if answer == "timeout":
                raise TimeoutError()
            return SimpleNamespace(exit_status=0, stdout=answer, stderr="")
        if "CUDA_VISIBLE_DEVICES=" in cmd:
            return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")
        return SimpleNamespace(exit_status=0, stdout="UUID: x", stderr="")

    return SimpleNamespace(run=run), calls


@pytest.mark.asyncio
async def test_a_timeout_retries_every_card_together_and_a_right_answer_then_passes(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    ssh, calls = _ssh_scripted({0: ["timeout", ANSWER], 7: [ANSWER, ANSWER]})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.passed is True
    assert all(card["ok"] and card["retried"] for card in probe.per_card)
    # the whole run again (card 7 answered right the first time and still ran again), after one sweep
    assert calls["runs"] == {0: 2, 7: 2}
    assert len(calls["kills"]) == 1
    # the retry runs under a fresh tag: the kill's cancel marker would stop every run started under the first one
    killed = re.search(r"matrix\.([0-9a-f]{16})-cancelled", calls["kills"][0]).group(1)
    tags = [re.search(r"matrix\.([0-9a-f]{16})-cancelled", cmd).group(1) for cmd in calls["matmuls"]]
    assert len(set(tags[:8])) == 1 and len(set(tags[8:])) == 1 and tags[0] == killed and tags[8] != killed


@pytest.mark.asyncio
async def test_one_card_that_times_out_again_while_the_others_answer_fails_with_no_waiver(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    ssh, calls = _ssh_scripted({0: ["timeout", "timeout"]})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.per_card[0]["reason"] == "timeout_after_retry"
    assert probe.no_card_answered is False
    assert calls["runs"] == {0: 2}
    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=_ssh_scripted({0: ["timeout", "timeout"]})[0],
        executor_info=_executor(),
        default_extra={},
        machine_spec=_spec(8),
    )
    assert result.success is False
    assert result.error_message.startswith("All-cards GPU work-proof failed")
    assert result.all_cards_no_answer is False
    assert result.all_cards_wrong_answer is False  # DAH-6332: no card answered wrong


@pytest.mark.asyncio
async def test_every_card_timing_out_twice_is_no_answer_left_to_the_live_workload_waiver(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    ssh, _ = _ssh_scripted({card: ["timeout", "timeout"] for card in range(8)})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.passed is False
    assert {card["reason"] for card in probe.per_card} == {"timeout_after_retry"}
    assert probe.no_card_answered is True


@pytest.mark.asyncio
async def test_a_timeout_then_a_wrong_answer_fails(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    ssh, _ = _ssh_scripted({0: ["timeout", "UUID: someone-elses"]})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.per_card[0]["reason"] == "wrong_answer"
    assert probe.no_card_answered is False


@pytest.mark.asyncio
async def test_a_wrong_answer_anywhere_fails_with_no_retry_even_beside_a_timeout(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    ssh, calls = _ssh_scripted({0: ["UUID: someone-elses", ANSWER], 1: ["timeout", ANSWER]})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.per_card[0]["reason"] == "wrong_answer"
    assert "retried" not in probe.per_card[0]
    assert calls["runs"] == {0: 1, 1: 1}


@pytest.mark.asyncio
async def test_the_retry_run_is_timed_on_its_own_against_the_same_wall_clock(svc, monkeypatch):
    _flags(monkeypatch, enforce=True)
    monkeypatch.setattr(mvs, "allcards_wall_clock_seconds", lambda *_: 90)
    # first run 0 -> 130 s (timed out), retry 130 -> 221 s: 91 s, over the 90 s of one wave
    ticks = iter([0.0, 130.0, 130.0, 221.0])
    monkeypatch.setattr(mvs.time, "perf_counter", lambda: next(ticks))
    ssh, _ = _ssh_scripted({0: ["timeout", ANSWER]})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.over_wall_clock is True and probe.passed is False


@pytest.mark.parametrize(("retry_elapsed", "passed"), [(85.0, True), (91.0, False)])
@pytest.mark.asyncio
async def test_a_run_over_the_wall_clock_with_every_card_right_is_run_again_and_the_retry_decides(
    svc, monkeypatch, retry_elapsed, passed
):
    _flags(monkeypatch, enforce=True)
    monkeypatch.setattr(mvs, "allcards_wall_clock_seconds", lambda *_: 90)
    ticks = iter([0.0, 92.0, 0.0, retry_elapsed])
    monkeypatch.setattr(mvs.time, "perf_counter", lambda: next(ticks))
    ssh, calls = _ssh_scripted({0: [ANSWER, ANSWER]})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert calls["runs"] == {0: 2}
    assert all(card["ok"] and card["retried"] for card in probe.per_card)
    assert probe.passed is passed and probe.over_wall_clock is not passed


@pytest.mark.asyncio
async def test_a_cancelled_all_cards_run_kills_the_remote_matmuls_and_stays_cancelled(svc, monkeypatch):
    """Review (17 Nov): a cancel (cycle deadline, fast path) left every card's remote matmul running."""
    import asyncio

    _flags(monkeypatch, enforce=True)
    started, kills = asyncio.Event(), []

    async def run(cmd, *args, **kwargs):
        if "pkill -9" in cmd:   # the tagged kill (executor_payload.kill_runs)
            kills.append(cmd)
            return SimpleNamespace(exit_status=0, stdout="", stderr="")
        started.set()
        await asyncio.sleep(3600)

    task = asyncio.create_task(svc.probe_all_claimed_cards(SimpleNamespace(run=run), _executor(), {}, _spec(8)))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(kills) == 1
