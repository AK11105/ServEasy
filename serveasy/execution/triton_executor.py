"""
TritonExecutor — delegates inference to a Triton Inference Server via gRPC.

The pipeline's preprocessor and postprocessor still run locally; only
the model.predict() call is replaced by a Triton gRPC request.

The executor owns a gRPC client for `url` (``executor.client``) and exposes
``infer()`` for a definition's predict() to call. Remote calls run in a thread
pool so the FastAPI event loop is never blocked.

Requires: tritonclient[grpc]
"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Any, Optional

from serveasy.execution.base import BaseExecutor
from serveasy.execution.executor import ExecutionTimeoutError


_TRITON_DTYPES = {
    "float16": "FP16", "float32": "FP32", "float64": "FP64",
    "int8": "INT8", "int16": "INT16", "int32": "INT32", "int64": "INT64",
    "uint8": "UINT8", "uint16": "UINT16", "uint32": "UINT32", "uint64": "UINT64",
    "bool": "BOOL", "object": "BYTES",
}


def _triton_dtype(dtype) -> str:
    try:
        return _TRITON_DTYPES[str(dtype)]
    except KeyError:
        raise ValueError(f"No Triton datatype for numpy dtype {dtype}") from None


class TritonExecutor(BaseExecutor):
    """
    Sends inference requests to a remote Triton Inference Server.

    The callable passed to submit() is expected to be a zero-arg lambda
    that calls the Triton gRPC client.  The executor manages the thread
    pool and timeout.
    """

    def __init__(self, url: str = "localhost:8001", max_workers: int = 8):
        try:
            import tritonclient.grpc  # noqa: F401 — validate availability
        except ImportError as e:
            raise RuntimeError(
                "tritonclient[grpc] is required for TritonExecutor"
            ) from e
        self._url = url
        self._client = None
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    @property
    def url(self) -> str:
        return self._url

    @property
    def client(self):
        """gRPC client for `url`, created on first use (no connection is made until a call)."""
        if self._client is None:
            import tritonclient.grpc as grpcclient
            self._client = grpcclient.InferenceServerClient(url=self._url)
        return self._client

    def is_ready(self) -> bool:
        try:
            return bool(self.client.is_server_ready())
        except Exception:
            return False

    def infer(self, model_name: str, inputs: dict, outputs: list[str] | None = None,
              model_version: str = "", timeout_s: Optional[float] = None) -> dict:
        """
        Run one Triton inference. `inputs` maps input name -> numpy array. Returns
        {output name: numpy array}. Call it from a definition's predict(); the executor
        thread pool and timeout wrap the call when it runs through submit().
        """
        import tritonclient.grpc as grpcclient
        import numpy as np

        infer_inputs = []
        for name, array in inputs.items():
            array = np.asarray(array)
            tensor = grpcclient.InferInput(name, list(array.shape), _triton_dtype(array.dtype))
            tensor.set_data_from_numpy(array)
            infer_inputs.append(tensor)
        requested = [grpcclient.InferRequestedOutput(o) for o in outputs] if outputs else None
        result = self.client.infer(
            model_name=model_name, inputs=infer_inputs, outputs=requested,
            model_version=model_version, client_timeout=timeout_s,
        )
        names = outputs or [o.name for o in result.get_response().outputs]
        return {n: result.as_numpy(n) for n in names}

    def submit(self, fn, *args, timeout_s: Optional[float] = None) -> Any:
        future = self._executor.submit(fn, *args)
        try:
            return future.result(timeout=timeout_s)
        except FuturesTimeout as e:
            future.cancel()
            raise ExecutionTimeoutError("Triton inference timed out") from e

    def submit_background(self, fn, *args) -> None:
        try:
            self._executor.submit(fn, *args)
        except RuntimeError:
            pass
