from datura.requests.miner_requests import ExecutorSSHInfo
from pydantic import BaseModel


class ScoringRates(BaseModel, frozen=True):
    """Prices and rates fixed for a single calculation."""

    gpu_portions: dict[str, float]
    uptime_minutes: dict[str, int]
    tao_price: float | None
    alpha_rate: float | None
    miner_pool_ratio: float | None
    referral_weights: dict[str, float]

    @staticmethod
    def uptime_key(executor: ExecutorSSHInfo) -> str:
        return f"{executor.uuid}@{executor.address}:{executor.port}"
