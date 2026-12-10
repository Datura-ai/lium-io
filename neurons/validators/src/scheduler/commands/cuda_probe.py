from dataclasses import dataclass
from enum import StrEnum


class ProbeErrorKind(StrEnum):
    # why a GPU probe of liumd, or one card of it, could not measure
    LIBRARY_NOT_LOADED = "library_not_loaded"
    CUDA_CALL_FAILED = "cuda_call_failed"
    NOT_ENOUGH_FREE_VRAM = "not_enough_free_vram"    # the card's free memory is below the probe's smallest working set
    WORKER_HUNG = "worker_hung"
    WORKER_DIED = "worker_died"
    OTHER = "other"


@dataclass(frozen=True)
class CudaCallErrorReading:
    # the CUDA driver call that stopped a probe
    function: str
    code: int    # the CUresult the call returned
    name: str    # the driver's own name of the code
