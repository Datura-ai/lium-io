from .models import JobResult

__all__ = ["JobResult", "TaskService", "TaskServiceDep"]


def __getattr__(name: str):
    # Importing a result for offline scoring must not initialize the validation pipeline.
    if name in {"TaskService", "TaskServiceDep"}:
        from . import service

        return getattr(service, name)
    raise AttributeError(name)
