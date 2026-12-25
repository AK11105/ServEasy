from serveasy.core.logging import get_logger

_logger = get_logger(__name__)
_COMPONENT = "ExecutionPolicy"


class ExecutionPolicy:
    def __init__(self, executors: dict, policy: dict, default: str, device_lookup=None):
        self._executors = executors
        self._policy = policy
        self._default = default
        # (model, version) -> device chosen at deploy time (`deploy --device`), or None
        self._device_lookup = device_lookup

    def resolve(self, model: str, version: str):
        key = f"{model}:{version}"
        target = self._policy.get(key)
        if target is None and self._device_lookup is not None:
            chosen = self._device_lookup(model, version)
            if chosen in self._executors:
                target = chosen
        if target is None:
            target = self._default
        try:
            executor = self._executors[target]
        except KeyError:
            raise RuntimeError(f"Unknown executor '{target}'")
        _logger.info(
            event="ExecutorSelected", component=_COMPONENT,
            model=model, version=version, executor=target,
        )
        return executor
