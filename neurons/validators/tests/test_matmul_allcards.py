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
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import services.matrix_validation_service as mvs


@pytest.fixture(autouse=True)
def _enforced(monkeypatch):
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)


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


@pytest.mark.asyncio
async def test_spoof_one_card_under_eight_claim_fails_under_enforcement(svc, monkeypatch):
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
    probe = await svc.probe_all_claimed_cards(_ssh_cuda_blind(real_cards=1), _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.failure_reason == "7/8 card(s) failed device work-proof"
    assert [c["reason"] for c in probe.per_card] == [""] + ["no_answer"] * 7
    # card 0 answered: the others' silence is judged card by card (checks/capability.py judge_all_cards)
    assert probe.unanswered_cards == list(range(1, 8))
    assert probe.wrong_answer is False

    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=_ssh_cuda_blind(real_cards=1), executor_info=_executor(), default_extra={}, machine_spec=_spec(8)
    )
    assert result.success is False
    assert result.error_message.startswith("All-cards GPU work-proof failed")
    assert result.all_cards is not None and result.all_cards.passed is False
    assert result.all_cards.wrong_answer is False  # DAH-6332: no card answered wrong


@pytest.mark.parametrize(
    "answer",
    [
        SimpleNamespace(exit_status=0, stdout="UUID:  None", stderr="CUDA error: out of memory"),
        SimpleNamespace(exit_status=1, stdout="", stderr="cudaMalloc failed: out of memory"),
        # EXCLUSIVE_PROCESS compute mode with another process on the card (second review on lium-io#2515)
        SimpleNamespace(
            exit_status=1, stdout="", stderr="CUDA error: CUDA-capable device(s) is/are busy or unavailable"
        ),
        SimpleNamespace(
            exit_status=0, stdout="UUID:  None", stderr="CUDA-capable device(s) is/are busy or unavailable"
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_card_another_workload_holds_is_busy_and_still_refused(svc, monkeypatch, answer):
    # reviews on lium-io#2515: a busy card is named as such, and it is still a refusal
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", False)

    async def run(cmd, *args, **kwargs):
        if _card_index(cmd) == 3:
            return answer
        return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")

    probe = await svc.probe_all_claimed_cards(SimpleNamespace(run=run), _executor(), {}, _spec(8))

    assert probe.per_card[3]["reason"] == "vram_busy"
    assert probe.card_refused is True
    # a card CUDA cannot see is still a refusal
    blind = await svc.probe_all_claimed_cards(_ssh_cuda_blind(real_cards=1), _executor(), {}, _spec(8))
    assert blind.card_refused is True


@pytest.mark.asyncio
async def test_a_wrong_answer_on_one_card_is_never_a_no_answer(svc, monkeypatch):
    async def run(cmd, *args, **kwargs):
        if _card_index(cmd) == 5:
            return SimpleNamespace(exit_status=0, stdout="UUID: someone-elses", stderr="")
        return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")

    probe = await svc.probe_all_claimed_cards(SimpleNamespace(run=run), _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.per_card[5]["reason"] == "wrong_answer"
    assert probe.wrong_answer is True

    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=SimpleNamespace(run=run), executor_info=_executor(), default_extra={}, machine_spec=_spec(8)
    )
    assert result.all_cards.wrong_answer is True  # DAH-6332


@pytest.mark.asyncio
async def test_a_lost_connection_is_never_a_card_refusal_and_a_real_refusal_still_is(svc, monkeypatch):
    # DAH-7583: a run with no exit status is the transport only when the connection is actually closed
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", False)

    async def dropped(cmd, *args, **kwargs):
        return SimpleNamespace(exit_status=None, exit_signal=None, stdout="", stderr="")

    closed = SimpleNamespace(run=dropped, is_closed=lambda: True)
    probe = await svc.probe_all_claimed_cards(closed, _executor(), {}, _spec(8))
    assert all(c["reason"].startswith("ssh_error") for c in probe.per_card)
    assert probe.card_refused is False
    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=closed, executor_info=_executor(), default_extra={}, machine_spec=_spec(8)
    )
    assert result.all_cards.card_refused is False

    # connection still open: keeps the exit_status=None reason, as before
    still_open = SimpleNamespace(run=dropped, is_closed=lambda: False)
    probe = await svc.probe_all_claimed_cards(still_open, _executor(), {}, _spec(8))
    assert all(c["reason"] == "exit_status=None" for c in probe.per_card)

    async def one_card_refuses(cmd, *args, **kwargs):
        if "CUDA_VISIBLE_DEVICES=" not in cmd:
            return SimpleNamespace(exit_status=0, stdout="UUID: x", stderr="")
        if _card_index(cmd) == 2:
            return SimpleNamespace(exit_status=1, exit_signal=None, stdout="", stderr="invalid device ordinal")
        return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")

    refuser = SimpleNamespace(run=one_card_refuses, is_closed=lambda: False)
    refused = await svc.probe_all_claimed_cards(refuser, _executor(), {}, _spec(8))
    assert refused.card_refused is True
    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=refuser,
        executor_info=_executor(),
        default_extra={},
        machine_spec=_spec(8),
    )
    assert result.all_cards.card_refused is True


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        (_spec(8, model="NVIDIA Imaginary 9000"), "no work-proof size"),
        ({"gpu": {"count": 8, "details": []}}, "no card details"),
    ],
)
@pytest.mark.asyncio
async def test_a_multi_card_claim_the_probe_cannot_run_fails_closed(svc, monkeypatch, spec, reason):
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
    monkeypatch.setattr(mvs, "allcards_wall_clock_seconds", lambda *_: 90)  # one wave's bound; its value is tested below
    # over: the first run and its retry are both over the limit
    elapsed = threshold + (1.0 if over else -1.0)
    ticks = iter([0.0, elapsed, 0.0, elapsed])
    monkeypatch.setattr(mvs.time, "perf_counter", lambda: next(ticks))

    probe = await svc.probe_all_claimed_cards(_ssh(real_cards=cards), _executor(), {}, _spec(cards))

    assert probe.over_wall_clock is over
    assert probe.passed is not over


@pytest.mark.parametrize(
    ("model", "cards", "elapsed", "over_model"),
    [
        # a model whose margin over its slowest pass is over the fixed bound keeps the fixed bound
        ("NVIDIA B300 SXM6 AC", 8, 89.9, False),
        ("NVIDIA B300 SXM6 AC", 8, 90.5, True),
        ("NVIDIA B300 SXM6 AC", 12, 2 * 89.9, False),  # two waves
        ("NVIDIA H200", 8, 36.8, False),
        ("NVIDIA H200", 8, 55.0, False),
        ("NVIDIA H200", 8, 2 * 29.8, True),
        ("NVIDIA H100 80GB HBM3", 8, 64.0, False),
        ("NVIDIA H100 80GB HBM3", 8, 64.5, True),
        # an uncalibrated model keeps the fixed bound
        ("NVIDIA H100 PCIe", 8, 89.9, False),
        ("NVIDIA H100 PCIe", 8, 90.5, True),
    ],
)
@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.asyncio
async def test_the_per_model_bound_is_only_logged_and_the_fixed_bound_decides(
    svc, monkeypatch, model, cards, elapsed, over_model, enforce
):
    # Mikhail, DAH-7388 14 Dec: statistics only, enforcement unchanged, so the fixed 90 s per wave decides either way
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", enforce)
    ticks = iter([0.0, elapsed, 0.0, elapsed])
    monkeypatch.setattr(mvs.time, "perf_counter", lambda: next(ticks))
    logged = []
    monkeypatch.setattr(mvs, "_m", lambda msg, extra=None: logged.append(extra or {}) or msg)
    over_fixed = elapsed > mvs.MATMUL_ALLCARDS_WALL_CLOCK_SECONDS * -(-cards // mvs.MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS)

    probe = await svc.probe_all_claimed_cards(_ssh(real_cards=cards), _executor(), {}, _spec(cards, model))

    assert probe.over_wall_clock is over_fixed
    assert probe.passed is not over_fixed
    assert [extra["over_model_wall_clock"] for extra in logged if "over_model_wall_clock" in extra][-1] is over_model


def test_a_wave_bound_is_the_margin_over_the_slowest_pass_never_over_the_fixed_bound():
    from services.gpu_spec_table import MATMUL_PROOF_SECONDS_PER_GB

    fixed = mvs.MATMUL_ALLCARDS_WALL_CLOCK_SECONDS
    for model, rate in MATMUL_PROOF_SECONDS_PER_GB.items():
        sized = mvs.matmul_probe_vram_mb(model)
        assert mvs.allcards_wall_clock_seconds(model, sized) == min(
            fixed, round(mvs.MATMUL_ALLCARDS_WALL_CLOCK_MARGIN * rate * sized / 1024, 1)
        )
    h100_pcie = "NVIDIA H100 PCIe"
    assert h100_pcie not in MATMUL_PROOF_SECONDS_PER_GB
    assert mvs.allcards_wall_clock_seconds(h100_pcie, mvs.matmul_probe_vram_mb(h100_pcie)) == fixed


# an uncalibrated model, and a fast calibrated one
@pytest.mark.parametrize("model", ["NVIDIA H100 PCIe", "NVIDIA H200"])
@pytest.mark.asyncio
async def test_every_cards_run_has_the_fixed_transport_timeout_whatever_task_time_is_left(svc, monkeypatch, model):
    # review: a deadline grown from the task's time took time from the checks after the proof; each card keeps the
    # same fixed transport timeout as main, and the proof takes no task time at all
    import inspect

    timeouts = []

    async def run(cmd, *args, timeout=None, **kwargs):
        if "CUDA_VISIBLE_DEVICES=" in cmd:
            timeouts.append(timeout)
        return SimpleNamespace(exit_status=0, stdout=ANSWER, stderr="")

    probe = await svc.probe_all_claimed_cards(SimpleNamespace(run=run), _executor(), {}, _spec(8, model))

    assert timeouts == [mvs.MATRIX_VERIFY_TIMEOUT_SECONDS] * 8
    assert probe.passed is True
    assert "seconds_left" not in inspect.signature(svc.probe_all_claimed_cards).parameters


@pytest.mark.asyncio
async def test_a_hung_card_costs_at_most_a_run_and_its_retry_at_the_fixed_timeout(svc, monkeypatch):
    # review QA cases (a hung card in shadow mode, in capability's task, in the post-rental recheck): the proof spends
    # at most what it does on main, so the rental probe, the fault probe after the recheck's proof and the cycle's
    # result keep their time
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", False)
    scripted, _ = _ssh_scripted({0: ["timeout", "timeout"]})
    card0_timeouts = []

    async def run(cmd, *args, timeout=None, **kwargs):
        if "CUDA_VISIBLE_DEVICES=" in cmd and _card_index(cmd) == 0:
            card0_timeouts.append(timeout)
        return await scripted.run(cmd, *args, timeout=timeout, **kwargs)

    probe = await svc.probe_all_claimed_cards(SimpleNamespace(run=run), _executor(), {}, _spec(8))

    assert card0_timeouts == [mvs.MATRIX_VERIFY_TIMEOUT_SECONDS] * 2
    assert probe.passed is False
    assert probe.per_card[0]["reason"] == "timeout_after_retry"


@pytest.mark.parametrize(
    ("reported", "canonical"),
    [
        # names as the driver reports them reach their model's rate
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
    assert mvs.MATMUL_ALLCARDS_WALL_CLOCK_MARGIN < 2


def test_the_check_has_no_switch_and_enforcement_is_off_by_default():
    # the all-cards work-proof always runs; only its enforcement has a flag, off until the shadow readout
    from core.config import Settings

    fields = Settings.model_fields if hasattr(Settings, "model_fields") else Settings.__fields__
    assert [name for name in fields if name.startswith("MATMUL_ALLCARDS")] == ["MATMUL_ALLCARDS_ENFORCEMENT_ENABLED"]
    assert fields["MATMUL_ALLCARDS_ENFORCEMENT_ENABLED"].default is False


def test_every_scored_model_has_a_work_proof_size():
    # an unsized model fails the probe closed, so a model added to the rates needs a size too
    from services.const import GPU_MODEL_RATES

    assert [m for m in GPU_MODEL_RATES if not mvs.matmul_probe_vram_mb(m)] == []


def test_an_all_cards_failure_is_never_open_to_the_single_card_waiver():
    # it is judged card by card against the backend's assignment instead (checks/capability.py judge_all_cards)
    from services.task.checks.capability import _probe_gave_no_answer

    failed = "All-cards GPU work-proof failed: 8/8 card(s) failed device work-proof"
    probe = mvs.AllCardsProbe(
        passed=False,
        failure_reason=failed,
        elapsed_seconds=1.0,
        over_wall_clock=False,
        per_card=[{"card_index": i, "ok": False, "reason": "no_answer"} for i in range(8)],
    )
    assert not _probe_gave_no_answer(mvs.ValidationResult(success=False, error_message=failed, all_cards=probe))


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
    ssh, calls = _ssh_scripted({0: ["timeout", "timeout"]})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.per_card[0]["reason"] == "timeout_after_retry"
    assert probe.unanswered_cards == [0]
    assert calls["runs"] == {0: 2}
    result = await svc.validate_gpu_model_and_process_job(
        ssh_client=_ssh_scripted({0: ["timeout", "timeout"]})[0],
        executor_info=_executor(),
        default_extra={},
        machine_spec=_spec(8),
    )
    assert result.success is False
    assert result.error_message.startswith("All-cards GPU work-proof failed")
    assert result.all_cards.unanswered_cards == [0]
    assert result.all_cards.wrong_answer is False  # DAH-6332: no card answered wrong


@pytest.mark.asyncio
async def test_every_card_timing_out_twice_is_no_answer_left_to_the_live_workload_waiver(svc, monkeypatch):
    ssh, _ = _ssh_scripted({card: ["timeout", "timeout"] for card in range(8)})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.passed is False
    assert {card["reason"] for card in probe.per_card} == {"timeout_after_retry"}
    assert probe.unanswered_cards == list(range(8))
    # the channels answered with a timeout: not a lost connection
    assert probe.connection_lost is False


@pytest.mark.asyncio
async def test_a_timeout_then_a_wrong_answer_fails(svc, monkeypatch):
    ssh, _ = _ssh_scripted({0: ["timeout", "UUID: someone-elses"]})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.per_card[0]["reason"] == "wrong_answer"
    assert probe.wrong_answer is True


@pytest.mark.asyncio
async def test_a_wrong_answer_anywhere_fails_with_no_retry_even_beside_a_timeout(svc, monkeypatch):
    ssh, calls = _ssh_scripted({0: ["UUID: someone-elses", ANSWER], 1: ["timeout", ANSWER]})

    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(8))

    assert probe.passed is False
    assert probe.per_card[0]["reason"] == "wrong_answer"
    assert "retried" not in probe.per_card[0]
    assert calls["runs"] == {0: 1, 1: 1}


@pytest.mark.asyncio
async def test_the_retry_run_is_timed_on_its_own_against_the_same_wall_clock(svc, monkeypatch):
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


@pytest.mark.asyncio
@pytest.mark.parametrize("cards", [1, 2])
@pytest.mark.parametrize("failure", ["cipher", "evaluator"])
async def test_only_local_failure_has_no_verdict(svc, monkeypatch, cards, failure):
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)
    if failure == "cipher":
        svc.wrapper.getCipherText.return_value = ""
    else:
        monkeypatch.setattr(svc, "evaluate_matmul_output", MagicMock(side_effect=RuntimeError()))
    result = await svc.validate_gpu_model_and_process_job(_ssh(cards), _executor(), {}, _spec(cards))
    assert not result.success and result.validator_local_error


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, SimpleNamespace(), ConnectionError(), TimeoutError()])
async def test_transport_failure_never_counts_as_local(svc, monkeypatch, answer):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)
    run = AsyncMock(side_effect=answer) if isinstance(answer, Exception) else AsyncMock(return_value=answer)
    result = await svc.validate_gpu_model_and_process_job(SimpleNamespace(run=run), _executor(), {}, _spec(1))
    assert not result.success and not result.validator_local_error


@pytest.mark.parametrize("other", ["wrong_answer", "timeout", "timeout_after_retry", "ssh_error", "empty_output", "clock"])
def test_independent_failure_wins_over_validator_error(svc, monkeypatch, other):
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)
    cards = [{"ok": False, "reason": "validator_error"}, {"ok": other == "clock", "reason": other}]
    probe = mvs.AllCardsProbe(False, "failed", 100, other == "clock", cards)
    result = svc.all_cards_failure(probe)
    assert not result.success and not result.validator_local_error
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", False)
    assert svc.all_cards_failure(probe) is None


@pytest.mark.asyncio
async def test_local_failure_on_retry_keeps_first_timeout(svc, monkeypatch):
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)
    ssh, _ = _ssh_scripted({0: ["timeout", ANSWER]})
    monkeypatch.setattr(svc, "evaluate_matmul_output", MagicMock(side_effect=RuntimeError()))
    probe = await svc.probe_all_claimed_cards(ssh, _executor(), {}, _spec(2))
    assert not probe.validator_local_error
    assert any(card["reason"] == "timeout" for card in probe.per_card)


@pytest.mark.asyncio
async def test_validator_payload_construction_failure(svc, monkeypatch):
    monkeypatch.setattr(mvs.executor_payload, "run_once", MagicMock(side_effect=RuntimeError()))
    result = await svc.validate_gpu_model_and_process_job(_ssh(1), _executor(), {}, _spec(1))
    assert not result.success and result.validator_local_error


@pytest.mark.asyncio
async def test_invalid_host_spec_is_not_a_validator_fault(svc):
    spec = _spec(1)
    spec["gpu"]["details"][0]["uuid"] = None
    result = await svc.validate_gpu_model_and_process_job(_ssh(1), _executor(), {}, spec)
    assert not result.success and not result.validator_local_error


@pytest.mark.asyncio
async def test_local_card_fault_in_shadow_does_not_change_primary(svc, monkeypatch):
    monkeypatch.setattr(mvs.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", False)
    svc.wrapper.getCipherText.side_effect = ["", "valid"]
    monkeypatch.setattr(svc, "evaluate_matmul_output", MagicMock(return_value=mvs.ValidationResult(success=True)))
    result = await svc.validate_gpu_model_and_process_job(_ssh(2), _executor(), {}, _spec(2))
    assert result.success and not result.validator_local_error


def test_a_sealed_blob_that_cannot_encode_fails_authentication_instead_of_raising():
    wrapper = mvs.DMCompVerifyWrapper.__new__(mvs.DMCompVerifyWrapper)
    wrapper._has_sealed, wrapper._lib = True, MagicMock(**{"unsealResult.return_value": None})
    assert wrapper.unsealResult(None, json.loads('"\\ud800"')) == ""


def test_a_sealed_blob_that_unseals_to_invalid_utf8_does_not_raise():
    import ctypes

    inner = ctypes.create_string_buffer(b'{"uuid": "\xff"}')
    wrapper = mvs.DMCompVerifyWrapper.__new__(mvs.DMCompVerifyWrapper)
    wrapper._has_sealed, wrapper._lib = True, MagicMock(**{"unsealResult.return_value": ctypes.addressof(inner)})
    assert wrapper.unsealResult(None, "00") == '{"uuid": "\N{REPLACEMENT CHARACTER}"}'
