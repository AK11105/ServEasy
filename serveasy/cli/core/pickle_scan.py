"""Look inside a pickle without running anything in it.

A pickle is a program for a small stack machine: it can import any function and call it. So
"loading" an untrusted one runs its author's code. This module reads the program instead and
answers three questions without executing a single call from the file:

  * which classes and functions does it import?          -> `globals`
  * is that list limited to well-known ML libraries?     -> `verdict`
  * what do the objects look like (class, steps, shapes)? -> `facts`

How it stays safe: the file is replayed by an Unpickler whose `find_class` hands back an inert
stub for every import except a few numpy/joblib helpers needed to read arrays. Calling a stub
returns another stub. Nothing from the file, and no library it names, is ever imported or run.
So the scan needs neither scikit-learn nor xgboost installed, and `os.system` in a pickle is
recorded as dangerous and never called.

Verdicts
  known       every import is a class or function of a known ML library (sklearn, xgboost,
              lightgbm, catboost, pandas, scipy.sparse, numpy array rebuilders, ...)
  unknown     it imports something else (your own module, a lambda's module, `__main__`)
  dangerous   it imports something that runs programs or touches the system (os, subprocess,
              builtins.eval, socket, importlib, ...)
  unreadable  it is not a pickle, or it is damaged

"known" is not a sandbox: loading still runs the libraries' own constructors. It means nothing
in the file asks for more than those libraries do themselves.
"""
from __future__ import annotations

import io
import os
import pickle
import zipfile
from typing import Any

# ---- what counts as known ------------------------------------------------------------------------

# Whole packages whose classes are ordinary model building blocks.
_KNOWN_PACKAGES = (
    "sklearn", "xgboost", "lightgbm", "catboost", "scipy.sparse", "pandas.core", "pandas._libs",
    "statsmodels", "imblearn", "category_encoders", "sentence_transformers", "torch.nn",
    "torch.optim", "torchvision.models", "torchvision.transforms", "transformers.models",
    "numpy.random._pickle", "numpy.dtypes",
)

# Exact (module, name) pairs outside those packages that ordinary model files use.
_KNOWN_EXACT = {
    ("collections", "OrderedDict"), ("collections", "defaultdict"), ("collections", "Counter"),
    ("copyreg", "_reconstructor"), ("copyreg", "__newobj__"), ("_codecs", "encode"),
    ("builtins", "object"), ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "slice"),
    ("builtins", "range"), ("builtins", "bytearray"), ("builtins", "complex"), ("builtins", "dict"),
    ("builtins", "list"), ("builtins", "tuple"), ("builtins", "int"), ("builtins", "float"),
    ("builtins", "str"), ("builtins", "bytes"), ("builtins", "bool"),
    ("__builtin__", "object"), ("__builtin__", "set"),
    ("datetime", "datetime"), ("datetime", "date"), ("datetime", "timedelta"), ("datetime", "timezone"),
    ("decimal", "Decimal"), ("fractions", "Fraction"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy", "float64"), ("numpy", "float32"),
    ("numpy", "int64"), ("numpy", "int32"), ("numpy", "bool_"), ("numpy", "str_"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"), ("joblib.numpy_pickle", "NDArrayWrapper"),
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_tensor"), ("torch", "FloatStorage"), ("torch", "LongStorage"),
    ("torch", "HalfStorage"), ("torch", "DoubleStorage"), ("torch", "IntStorage"),
    ("torch", "BoolStorage"), ("torch", "BFloat16Storage"), ("torch", "Size"), ("torch", "device"),
    ("torch", "float32"), ("torch", "float16"), ("torch", "int64"),
}

# Inside an otherwise known package, these can read files, download, or execute.
_DENIED_PREFIXES = (
    "sklearn.datasets", "sklearn.utils._testing", "sklearn.externals", "scipy.io", "pandas.io",
    "numpy.testing", "numpy.f2py", "numpy.distutils", "numpy.lib.npyio", "numpy.ctypeslib",
    "transformers.models.auto", "torch.hub", "torch.serialization", "torch.jit",
)
_DENIED_NAMES = {
    "load", "loads", "fromfile", "loadtxt", "genfromtxt", "memmap", "fetch_openml", "read_pickle",
    "read_csv", "eval", "exec", "compile", "open", "system", "popen", "__import__", "getattr",
    "setattr", "delattr", "input", "runstring", "from_pretrained",
}

# Anything here is a request to act on the machine, not to rebuild a model.
_DANGEROUS_MODULES = {
    "os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "ctypes", "importlib", "runpy",
    "pty", "popen2", "commands", "webbrowser", "urllib", "urllib2", "http", "ftplib", "smtplib",
    "telnetlib", "requests", "multiprocessing", "threading", "signal", "pickle", "cPickle", "marshal",
    "shelve", "code", "codeop", "builtins", "__builtin__", "operator", "types", "tempfile", "pathlib",
    "glob", "zipfile", "tarfile", "asyncio", "pip", "setuptools", "distutils", "inspect", "gc",
    "platform", "getpass", "pwd", "grp", "resource", "fcntl", "msvcrt", "winreg", "_winapi", "io",
}
_DANGEROUS_BUILTIN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "input",
    "breakpoint", "globals", "locals", "vars", "exit", "quit", "memoryview", "print",
}


def classify_global(module: str, name: str) -> str:
    """'known', 'unknown' or 'dangerous' for one imported (module, name)."""
    root = module.split(".")[0]
    if root in ("builtins", "__builtin__"):
        if name in _DANGEROUS_BUILTIN_NAMES:
            return "dangerous"
        return "known" if (module, name) in _KNOWN_EXACT else "unknown"
    if root in _DANGEROUS_MODULES:
        return "dangerous"
    if name in _DENIED_NAMES:
        return "dangerous" if root in ("numpy", "pandas", "scipy", "sklearn", "torch") else "unknown"
    if any(module == p or module.startswith(p + ".") for p in _DENIED_PREFIXES):
        return "dangerous"
    if (module, name) in _KNOWN_EXACT:
        return "known"
    if any(module == p or module.startswith(p + ".") for p in _KNOWN_PACKAGES):
        return "known"
    return "unknown"


# ---- the inert replay ------------------------------------------------------------------------------

_REAL = {  # the only imports given back as real objects: enough to read numpy arrays, nothing that acts
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"), ("joblib.numpy_pickle", "NDArrayWrapper"),
    ("copyreg", "_reconstructor"), ("copyreg", "__newobj__"),
    ("collections", "OrderedDict"), ("collections", "defaultdict"), ("collections", "Counter"),
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "object"), ("builtins", "slice"),
    ("builtins", "range"), ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"),
    ("builtins", "int"), ("builtins", "float"), ("builtins", "str"), ("builtins", "bytes"),
    ("builtins", "bool"), ("builtins", "complex"), ("builtins", "bytearray"),
    ("__builtin__", "object"), ("__builtin__", "set"),
    ("_codecs", "encode"),
}
_REAL_NUMPY_DTYPES = ("numpy", "float64", "float32", "int64", "int32", "bool_", "str_")

_stub_classes: dict[tuple[str, str], type] = {}


class Stub:
    """Stands in for any imported class or function. Holds what the pickle put into it."""

    _module = "?"
    _name = "?"
    # class-level defaults: pickle creates instances with __new__ and never calls __init__
    _args: tuple = ()
    _kwargs: dict = {}
    _state: Any = None

    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def __call__(self, *args, **kwargs):
        return Stub(*args, **kwargs)

    def __setstate__(self, state):
        self._state = state

    def __reduce__(self):  # a stub is never pickled; refuse to be
        raise TypeError("Stub is not picklable")

    def __repr__(self):
        return f"<{self._module}.{self._name}>"

    @property
    def qualname(self) -> str:
        return f"{self._module}.{self._name}"

    def attributes(self) -> dict:
        """The object's attributes as the pickle stored them (best effort)."""
        state = self._state
        if isinstance(state, tuple) and state and isinstance(state[0], dict):
            merged = dict(state[0])
            if len(state) > 1 and isinstance(state[1], dict):
                merged.update(state[1])
            return merged
        if isinstance(state, dict):
            return state
        return {}


def _stub_class(module: str, name: str) -> type:
    key = (module, name)
    if key not in _stub_classes:
        _stub_classes[key] = type(name, (Stub,), {"_module": module, "_name": name})
    return _stub_classes[key]


class _Replay(pickle.Unpickler):
    """Replays a pickle; imports become stubs. Records every import it is asked for."""

    def __init__(self, file, recorded: list, **kw):
        super().__init__(file, **kw)
        self._recorded = recorded

    def find_class(self, module, name):
        if (module, name) not in [(m, n) for m, n in self._recorded]:
            self._recorded.append((module, name))
        if (module, name) in _REAL or (module == "numpy" and name in _REAL_NUMPY_DTYPES):
            return super().find_class(module, name)
        return _stub_class(module, name)

    def persistent_load(self, pid):  # torch storages and similar: nothing to fetch
        return Stub()


def _replay_pickle_stream(stream, recorded: list):
    return _Replay(stream, recorded).load()


def _replay_joblib(path: str, recorded: list):
    """
    joblib files interleave raw array bytes with the pickle, so joblib's own reader is used, with its
    unpickler swapped for the inert replay for the duration of the call. (Public API only: the helper
    functions inside joblib change between releases.) The scan runs in a throwaway subprocess, so
    the temporary swap is never visible to anything else.
    """
    import joblib
    import joblib.numpy_pickle as _np

    Base = _np.NumpyUnpickler

    class _JoblibReplay(Base):
        def find_class(self, module, name):
            if (module, name) not in recorded:
                recorded.append((module, name))
            if (module, name) in _REAL or (module == "numpy" and name in _REAL_NUMPY_DTYPES):
                return super().find_class(module, name)
            return _stub_class(module, name)

        def persistent_load(self, pid):
            return Stub()

    _np.NumpyUnpickler = _JoblibReplay
    try:
        return joblib.load(path)
    finally:
        _np.NumpyUnpickler = Base


def _is_joblib(head: bytes) -> bool:
    # joblib's numpy-aware pickles start with a normal pickle protocol marker too, so look for its wrapper
    return b"joblib" in head


# ---- public API ----------------------------------------------------------------------------------------

def scan_file(path: str) -> dict:
    """
    Read a pickle, joblib file or PyTorch zip and report what it imports and what it holds.

    Returns {"verdict", "globals", "dangerous", "unknown", "container", "root", "facts", "error"}.
    Never raises on bad input; never executes anything from the file.
    """
    result: dict = {
        "verdict": "unreadable", "globals": [], "dangerous": [], "unknown": [],
        "container": None, "root": None, "facts": {}, "error": None,
    }
    recorded: list[tuple[str, str]] = []
    root = None
    try:
        with open(path, "rb") as f:
            head = f.read(4)
        if head[:4] == b"PK\x03\x04":
            result["container"] = "zip"
            root = _scan_zip(path, recorded, result)
        else:
            with open(path, "rb") as f:
                raw = f.read(1 << 20)
            result["container"] = "joblib" if _is_joblib(raw) else "pickle"
            try:
                if result["container"] == "joblib":
                    root = _replay_joblib(path, recorded)
                else:
                    with open(path, "rb") as f:
                        root = _replay_pickle_stream(f, recorded)
            except Exception as e:
                # Keep the imports seen so far; a half-read file is still informative.
                result["error"] = f"{type(e).__name__}: {e}"
                if result["container"] == "joblib" and not recorded:
                    with open(path, "rb") as f:
                        root = _replay_pickle_stream(f, recorded)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"

    result["globals"] = [f"{m}.{n}" for m, n in recorded]
    for m, n in recorded:
        kind = classify_global(m, n)
        if kind == "dangerous":
            result["dangerous"].append(f"{m}.{n}")
        elif kind == "unknown":
            result["unknown"].append(f"{m}.{n}")
    if recorded:
        result["verdict"] = (
            "dangerous" if result["dangerous"] else "unknown" if result["unknown"] else "known"
        )
        result["error"] = result["error"] if result["verdict"] != "known" or root is None else None
    if isinstance(root, Stub):
        result["root"] = root.qualname
        try:
            result["facts"] = describe(root)
        except Exception as e:  # facts are a bonus; the import list above is what the verdict rests on
            result["error"] = result["error"] or f"could not describe: {e}"
    return result


def _scan_zip(path: str, recorded: list, result: dict):
    """PyTorch checkpoints are zip files holding <name>/data.pkl. TorchScript adds code/ and constants.pkl."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        result["zip_entries"] = names[:40]
        result["torchscript"] = any(n.endswith("constants.pkl") for n in names) and any("/code/" in n for n in names)
        pkls = [n for n in names if n.endswith("data.pkl")]
        if not pkls:
            result["error"] = "zip has no data.pkl (not a PyTorch checkpoint)"
            return None
        with z.open(pkls[0]) as f:
            return _replay_pickle_stream(io.BytesIO(f.read()), recorded)


# ---- turning stubs into facts ----------------------------------------------------------------------------

def _plain(value, depth: int = 0):
    """A JSON-friendly view of a stored value; arrays become lists, stubs become their class names."""
    if depth > 4:
        return None
    if isinstance(value, Stub):
        return value.qualname
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            return None
    if isinstance(value, (list, tuple)):
        return [_plain(v, depth + 1) for v in value][:200]
    if isinstance(value, dict):
        return {str(k): _plain(v, depth + 1) for k, v in list(value.items())[:100]}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return None


def _steps(obj: Stub) -> list[Stub]:
    steps = obj.attributes().get("steps")
    out = []
    if isinstance(steps, list):
        for item in steps:
            if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[1], Stub):
                out.append(item[1])
    return out


def describe(root: Stub) -> dict:
    """Class, pipeline steps, input width and class labels, read from stored state alone."""
    facts: dict = {"class_name": root._name, "module": root._module}
    attrs = root.attributes()
    steps = _steps(root)
    if steps:
        facts["pipeline_steps"] = [s._name for s in steps]
        facts["step_modules"] = [s._module for s in steps]
        from serveasy.cli.core.components import flatten_sklearn
        facts["component_classes"] = flatten_sklearn(root)
    n = attrs.get("n_features_in_")
    labels = attrs.get("classes_")
    names = attrs.get("feature_names_in_")
    for s in reversed(steps):
        sa = s.attributes()
        labels = labels if labels is not None else sa.get("classes_")
    for s in steps:
        if n is None:
            n = s.attributes().get("n_features_in_")
    if isinstance(n, int):
        facts["n_features_in"] = n
    if labels is not None:
        plain = _plain(labels)
        if isinstance(plain, list):
            facts["classes"] = plain
    if names is not None:
        plain = _plain(names)
        if isinstance(plain, list):
            facts["feature_names"] = plain
    return facts


def framework_of(scan: dict) -> str:
    """Guess the framework from imports alone: 'sklearn', 'xgboost', ... or 'generic'."""
    roots = {g.split(".")[0] for g in scan.get("globals", [])}
    root_module = (scan.get("root") or "").split(".")[0]
    for candidate in ("sentence_transformers", "transformers", "xgboost", "lightgbm", "catboost", "sklearn", "torch"):
        if root_module == candidate:
            return "pytorch" if candidate == "torch" else candidate
    for candidate in ("sentence_transformers", "transformers", "xgboost", "lightgbm", "catboost", "sklearn"):
        if candidate in roots:
            return candidate
    if "torch" in roots:
        return "pytorch"
    return "generic"


_TORCH_STATE_DICT_GLOBALS = {
    ("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_tensor"), ("torch", "Size"), ("torch", "device"),
}


def torch_layout(scan: dict) -> dict:
    """For a PyTorch zip: 'torchscript', 'state_dict' (weights only) or 'full_model' (code is pickled in)."""
    if scan.get("torchscript"):
        return {"load_format": "torchscript"}
    others = []
    for g in scan.get("globals", []):
        module, _, name = g.rpartition(".")
        if (module, name) in _TORCH_STATE_DICT_GLOBALS or name.endswith("Storage"):
            continue
        others.append(g)
    if others:
        return {"load_format": "full_model", "model_classes": others[:20]}
    return {"load_format": "state_dict"}
