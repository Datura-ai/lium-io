from dataclasses import dataclass, field

from scheduler.commands.base import ValidatorCommand
from services.redis_service import GPU_ANCHOR_KEY, RedisService


@dataclass(frozen=True)
class VerifiedGpuInventory:
    model_count: str | None
    gpu_uuids: str | None


@dataclass(frozen=True)
class ReadVerifiedGpuInventory(ValidatorCommand):
    miner_hotkey: str
    executor_id: str
    listed_owner_hotkey: str | None
    redis_service: RedisService = field(compare=False, repr=False)

    async def run_on_validator(self) -> VerifiedGpuInventory:
        previous = await self.redis_service.get_verified_job_info(
            self.miner_hotkey, self.executor_id, self.listed_owner_hotkey, migrate_legacy=False,
        )
        return VerifiedGpuInventory(previous.get("spec"), previous.get(GPU_ANCHOR_KEY))
