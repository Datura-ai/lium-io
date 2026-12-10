from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from scheduler.commands.base import ChallengeCommand, Command, NodeCommand, OpenChallenge
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.step_result import StepResultReading, StepStatus
from services.matrix_validation_service import (
    _NOT_THE_NODES_REFUSAL,
    MATRIX_VERIFY_TIMEOUT_SECONDS,
    AllCardsPlan,
    AllCardsProbe,
    MatmulChallenge,
    ValidationResult,
    ValidationService,
)
from services.task.checks.capability import _failure_template
from services.task.messages import CapabilityMessages, MessageTemplate


# liumd wants a cipher text of its own in every matmul step; with `primary` false it runs nothing with it
CIPHER_TEXT_OF_NO_PRIMARY_CHALLENGE = "no-primary-challenge"


@dataclass(frozen=True)
class MatmulCardChallenge:
    # one card's own challenge in `run_matmul/1`, pinned to that card
    index: int
    uuid: str
    dim_n: int
    dim_k: int
    seed: int
    cipher_text: str


@dataclass(frozen=True)
class RunMatmul(NodeCommand):
    # runs on the node through liumd: the matmul step of `liumd run`, one challenge on no particular card
    # and one on each card of `devices`
    name: ClassVar[str] = "run_matmul/1"
    reading_type: ClassVar[type] = StepResultReading
    dim_n: int
    dim_k: int
    seed: int
    cipher_text: str
    devices: tuple[MatmulCardChallenge, ...] | None = None
    primary: bool = True    # False runs only the challenges of `devices`

    @property
    def active_worker_seconds(self) -> int:
        return MATRIX_VERIFY_TIMEOUT_SECONDS * (int(self.primary) + len(self.devices or ()))


class GpuWorkAnswer(StrEnum):
    # how the wave's own functions class the node's answer to the challenge
    NOT_JUDGED = "not_judged"    # the step gave nothing to judge, or gave it too late
    CORRECT = "correct"
    REJECTED = "rejected"
    CUDA_NOT_READY = "cuda_not_ready"
    NO_CUDA_DEVICE = "no_cuda_device"
    VRAM_UNAVAILABLE = "vram_unavailable"


GPU_WORK_ANSWER_BY_WAVE_FAILURE: dict[MessageTemplate, GpuWorkAnswer] = {
    CapabilityMessages.VERIFY_FAILED: GpuWorkAnswer.REJECTED,
    CapabilityMessages.VERIFY_FAILED_CUDA_NOT_READY: GpuWorkAnswer.CUDA_NOT_READY,
    CapabilityMessages.VERIFY_FAILED_NO_CUDA_DEVICE: GpuWorkAnswer.NO_CUDA_DEVICE,
    CapabilityMessages.VERIFY_FAILED_VRAM_UNAVAILABLE: GpuWorkAnswer.VRAM_UNAVAILABLE,
}


@dataclass(frozen=True)
class GpuWorkProof:
    step_status: StepStatus
    answer: GpuWorkAnswer
    is_timed_out: bool
    seconds_waited: float    # the validator's clock around the request
    error_message: str | None = None    # the node's step error, or why the answer was not accepted
    is_sealed: bool | None = None    # None when no answer was judged
    metrics: dict[str, Any] | None = None


class CardGpuWorkAnswer(StrEnum):
    # the wave's classes of one card's outcome (`AllCardsProbe.card_refused`)
    CORRECT = "correct"
    REFUSED = "refused"    # the node could not run the challenge on the card, or answered it wrong
    VRAM_BUSY = "vram_busy"
    NOT_JUDGED = "not_judged"    # slowness or the validator's own error: nothing against the card


@dataclass(frozen=True)
class CardGpuWorkProof:
    card_index: int
    answer: CardGpuWorkAnswer
    wave_reason: str    # `judge_card_output`'s own word, empty for a correct answer
    error_message: str | None = None
    is_sealed: bool | None = None    # None when no answer was judged
    metrics: dict[str, Any] | None = None    # the card's own, from its sealed answer


class EveryCardGpuWorkRun(StrEnum):
    NOT_NEEDED = "not_needed"    # one card: the challenge on no particular card is its proof
    NOT_PROBED = "not_probed"    # no challenge could be built for the cards the specs name
    NOT_ANSWERED = "not_answered"    # the step gave no card's run
    JUDGED = "judged"


@dataclass(frozen=True)
class EveryCardGpuWorkProof:
    run: EveryCardGpuWorkRun
    seconds_waited: float    # the validator's clock around the request
    step_status: StepStatus | None = None    # None when nothing was sent
    fails_the_node: bool = False    # the wave's `all_cards_failure` on the judged cards
    is_over_wall_clock: bool = False
    card_proofs: tuple[CardGpuWorkProof, ...] = ()
    error_message: str | None = None    # the node's step error, or why the wave's judge did not pass the cards


def get_card_gpu_work_proof(card_outcome: dict[str, Any]) -> CardGpuWorkProof:
    # one outcome of the wave's `judge_card_output`
    if card_outcome["ok"]:
        answer = CardGpuWorkAnswer.CORRECT
    elif card_outcome["reason"] == "vram_busy":
        answer = CardGpuWorkAnswer.VRAM_BUSY
    elif card_outcome["reason"] in _NOT_THE_NODES_REFUSAL:
        answer = CardGpuWorkAnswer.NOT_JUDGED
    else:
        answer = CardGpuWorkAnswer.REFUSED
    return CardGpuWorkProof(
        card_index=card_outcome["card_index"],
        answer=answer,
        wave_reason=card_outcome["reason"],
        error_message=card_outcome.get("error"),
        is_sealed=card_outcome.get("seal_ok"),
        metrics=card_outcome.get("metrics"),
    )


def get_gpu_work_answer(judged_result: ValidationResult) -> GpuWorkAnswer:
    if judged_result.success:
        return GpuWorkAnswer.CORRECT
    return GPU_WORK_ANSWER_BY_WAVE_FAILURE[_failure_template(judged_result)]


class OpenGpuWorkChallenge(OpenChallenge):
    def __init__(self, *, validation_service: ValidationService, matmul_challenge: MatmulChallenge) -> None:
        self.validation_service = validation_service
        self.matmul_challenge = matmul_challenge
        self.node_command = RunMatmul(
            dim_n=matmul_challenge.params.dim_n,
            dim_k=matmul_challenge.params.dim_k,
            seed=matmul_challenge.params.seed,
            cipher_text=matmul_challenge.params.cipher_text,
        )

    def judge_answer(self, node_answer: StepResultReading, seconds_waited: float) -> GpuWorkProof:
        # the step's output, judged by the wave's one function; a step without output or past the wave's cap is not
        is_timed_out = node_answer.status is StepStatus.TIMEOUT or seconds_waited > MATRIX_VERIFY_TIMEOUT_SECONDS
        if node_answer.status is not StepStatus.OK or node_answer.stdout is None or is_timed_out:
            return GpuWorkProof(
                step_status=node_answer.status,
                answer=GpuWorkAnswer.NOT_JUDGED,
                is_timed_out=is_timed_out,
                seconds_waited=seconds_waited,
                error_message=node_answer.error,
            )
        judged_result = self.validation_service.evaluate_matmul_output(
            self.matmul_challenge, stdout=node_answer.stdout, stderr=node_answer.stderr_tail or ""
        )
        return GpuWorkProof(
            step_status=node_answer.status,
            answer=get_gpu_work_answer(judged_result),
            is_timed_out=False,
            seconds_waited=seconds_waited,
            error_message=judged_result.error_message or None,
            is_sealed=judged_result.sealed,
            metrics=judged_result.metrics,
        )

    def close(self) -> None:
        self.matmul_challenge.close()


@dataclass(frozen=True)
class ProveGpuWork(ChallengeCommand):
    executor_id: str
    miner_hotkey: str
    validation_service: ValidationService = field(compare=False, repr=False)

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    def open_challenge(self, readings_by_command: dict[Command, Any]) -> OpenGpuWorkChallenge:
        # one challenge sized and sealed for the cards the node's specs name, as the wave builds it
        machine_specs: MachineSpecsReading = readings_by_command[ReadMachineSpecs()]
        matmul_challenge = self.validation_service.prepare_matmul_challenge(
            machine_specs.specs, {"executor_uuid": self.executor_id, "miner_hotkey": self.miner_hotkey}
        )
        if not matmul_challenge.params.cipher_text:
            # the validator's own library failed: there is nothing to send
            matmul_challenge.close()
            raise RuntimeError("matmul cipher text is empty")
        return OpenGpuWorkChallenge(validation_service=self.validation_service, matmul_challenge=matmul_challenge)


class OpenEveryCardGpuWorkChallenge(OpenChallenge):
    def __init__(
        self, *, validation_service: ValidationService, all_cards_plan: AllCardsPlan | AllCardsProbe | None
    ) -> None:
        # the wave's plan for the cards: None for one card, an `AllCardsProbe` when no challenge could be built
        self.validation_service = validation_service
        self.all_cards_plan = all_cards_plan
        self.node_command = None
        if isinstance(all_cards_plan, AllCardsPlan):
            self.node_command = RunMatmul(
                dim_n=0,
                dim_k=0,
                seed=0,
                cipher_text=CIPHER_TEXT_OF_NO_PRIMARY_CHALLENGE,
                devices=tuple(
                    MatmulCardChallenge(
                        index=card_index,
                        uuid=all_cards_plan.card_uuids[card_index],
                        dim_n=card_challenge.params.dim_n,
                        dim_k=card_challenge.params.dim_k,
                        seed=card_challenge.params.seed,
                        cipher_text=card_challenge.params.cipher_text,
                    )
                    for card_index, card_challenge in enumerate(all_cards_plan.challenges)
                ),
                primary=False,
            )

    def judge_answer(self, node_answer: StepResultReading | None, seconds_waited: float) -> EveryCardGpuWorkProof:
        # each card's run, judged by the wave's functions; a card the answer does not name is `missing`
        all_cards_plan = self.all_cards_plan
        if all_cards_plan is None:
            return EveryCardGpuWorkProof(run=EveryCardGpuWorkRun.NOT_NEEDED, seconds_waited=seconds_waited)
        if isinstance(all_cards_plan, AllCardsProbe):
            return EveryCardGpuWorkProof(
                run=EveryCardGpuWorkRun.NOT_PROBED,
                seconds_waited=seconds_waited,
                error_message=all_cards_plan.failure_reason,
            )
        card_run_by_index = {
            int(card_run.get("card_index")): card_run for card_run in (node_answer.data or {}).get("per_card") or []
        }
        if not card_run_by_index:
            return EveryCardGpuWorkProof(
                run=EveryCardGpuWorkRun.NOT_ANSWERED,
                seconds_waited=seconds_waited,
                step_status=node_answer.status,
                error_message=node_answer.error,
            )
        card_outcomes = []
        for card_index, card_challenge in enumerate(all_cards_plan.challenges):
            card_run = card_run_by_index.get(card_index) or {}
            card_outcomes.append(
                self.validation_service.judge_card_output(
                    card_index,
                    card_challenge,
                    status=card_run.get("status") or "missing",
                    stdout=card_run.get("stdout") or "",
                    stderr=card_run.get("stderr_tail") or "",
                    exit_status=card_run.get("exit_status"),
                )
            )
        all_cards_probe = self.validation_service.judge_all_cards(all_cards_plan, card_outcomes, seconds_waited)
        return EveryCardGpuWorkProof(
            run=EveryCardGpuWorkRun.JUDGED,
            seconds_waited=seconds_waited,
            step_status=node_answer.status,
            fails_the_node=self.validation_service.all_cards_failure(all_cards_probe) is not None,
            is_over_wall_clock=all_cards_probe.over_wall_clock,
            card_proofs=tuple(get_card_gpu_work_proof(card_outcome) for card_outcome in card_outcomes),
            error_message=all_cards_probe.failure_reason or None,
        )

    def close(self) -> None:
        if isinstance(self.all_cards_plan, AllCardsPlan):
            self.all_cards_plan.close()


@dataclass(frozen=True)
class ProveGpuWorkOnEveryCard(ChallengeCommand):
    executor_id: str
    miner_hotkey: str
    validation_service: ValidationService = field(compare=False, repr=False)

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    def open_challenge(self, readings_by_command: dict[Command, Any]) -> OpenEveryCardGpuWorkChallenge:
        # one challenge for each card the node's specs name, each sealed for that card alone, as the wave builds them
        machine_specs: MachineSpecsReading = readings_by_command[ReadMachineSpecs()]
        all_cards_plan = self.validation_service.prepare_all_cards(
            machine_specs.specs, {"executor_uuid": self.executor_id, "miner_hotkey": self.miner_hotkey}
        )
        return OpenEveryCardGpuWorkChallenge(
            validation_service=self.validation_service, all_cards_plan=all_cards_plan
        )
