import json

from clients.backend_client import BackendClient
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.template_cache import ReadRecommendedTemplate, ReadTemplateCache
from scheduler.targets import Node
from services.default_docker_image_digest_service import _shared_config_image_refs
from services.task.checks.cached_template_verification import _local_digest, _repo_digests, _verdict


class CachedTemplateVerificationCheck(Check):
    name = "cached_template_verification"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, backend: BackendClient) -> None:
        self.backend = backend

    def get_needed_commands(self, target: Node) -> list[Command]:
        cache = ReadTemplateCache(_shared_config_image_refs())
        return [ReadMachineSpecs(), cache, ReadRecommendedTemplate(cache, self.backend)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # The selected default image and its local digest must refer to the same recommendation.
        recommended = check_input.readings[ReadRecommendedTemplate]
        if recommended is None:
            return Decision(Verdict.UNKNOWN, reason="recommendation_unavailable")
        image = check_input.readings[ReadTemplateCache].images.get(recommended.image_ref)
        if image is None or image.inspect_status is None:
            return Decision(Verdict.UNKNOWN, reason="image_inspection_unavailable")
        cached = image.inspect_status == 0
        if not cached and not image.confirmed_missing:
            return Decision(Verdict.UNKNOWN, reason="image_missing_unconfirmed")
        local = _local_digest(_repo_digests(json.dumps(image.repo_digests), recommended.repository), recommended.digest)
        match = local == recommended.digest if cached and local and recommended.digest else None
        fields = {"recommended_image_cached": cached}
        if match is not None:
            fields["recommended_image_digest_match"] = match
        reason = _verdict(cached, match, recommended.digest).reason
        if not cached or match is False:
            return Decision(Verdict.UNKNOWN, reason=reason, evidence=fields)
        return Decision(Verdict.OK, reason=reason, spec_values=fields)
