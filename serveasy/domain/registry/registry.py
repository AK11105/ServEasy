import logging
import threading
import types
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Tuple, List, Callable, Optional

from serveasy.domain.pipelines import InferencePipeline
from serveasy.domain.definitions import echo_v1, echo_v2
from serveasy.config.paths import models_dir as resolve_models_dir
from serveasy.core.logging import get_logger

logger = logging.getLogger(__name__)
_events = get_logger(__name__)
_COMPONENT = "ModelRegistry"


class ModelNotFoundError(Exception):
    pass


def _load_definition_file(definition_file: Path) -> Tuple[Tuple[str, str], Callable]:
    """
    Execute one definition.py from disk and return ((MODEL_NAME, MODEL_VERSION), build_pipeline).

    The module is executed fresh on every call (it is not cached in sys.modules), so
    edits to the file are picked up. Raises if the file is invalid.
    """
    # Compile from source on every call. The normal import machinery would reuse a cached
    # .pyc keyed on the file's mtime (whole seconds) and size, which can serve stale code
    # after a quick edit that keeps the file size the same.
    module = types.ModuleType(
        f"_discovered.{definition_file.parent.parent.name}.{definition_file.parent.name}"
    )
    module.__file__ = str(definition_file)
    code = compile(definition_file.read_text(encoding="utf-8"), str(definition_file), "exec")
    exec(code, module.__dict__)
    return (module.MODEL_NAME, module.MODEL_VERSION), module.build_pipeline


def _discover_definitions(models_dir: Path) -> Dict[Tuple[str, str], Callable]:
    """
    Scan <models_dir>/<model_name>/<version>/definition.py for build_pipeline().

    Each definition module must expose:
        MODEL_NAME: str
        MODEL_VERSION: str
        build_pipeline() -> InferencePipeline
    """
    found: Dict[Tuple[str, str], Callable] = {}
    if not models_dir.is_dir():
        return found

    for definition_file in sorted(models_dir.glob("*/*/definition.py")):
        try:
            key, build = _load_definition_file(definition_file)
            found[key] = build
        except Exception as exc:
            logger.warning("Failed to load definition %s: %s", definition_file, exc)

    return found


class ModelRegistry:
    """
    Resolves (model_name, version) -> InferencePipeline
    with thread-safe lazy loading, in-memory caching, and LRU eviction.

    Definitions are sourced from two places (merged, discovered wins on conflict):
      1. Built-in definitions (echo_v1, echo_v2)
      2. Auto-discovered definitions under `models_dir` (default: "models/")

    Phase 4 additions:
      - max_loaded: evict least-recently-used pipelines when the cache exceeds
        this limit.  None means unlimited (original behaviour).
      - reload(name, version): hot-reload a single pipeline without restart.
    """

    def __init__(
        self,
        models_dir: str | Path | None = None,
        max_loaded: Optional[int] = None,
    ):
        self._max_loaded = max_loaded
        self._models_dir = resolve_models_dir(models_dir)
        # key -> (definition file, mtime at load); used to detect edits
        self._sources: Dict[Tuple[str, str], Tuple[Path, float]] = {}
        # OrderedDict used as an LRU cache: most-recently-used at the end.
        self._pipelines: OrderedDict[Tuple[str, str], InferencePipeline] = OrderedDict()
        self._definitions: Dict[Tuple[str, str], Callable] = {
            (echo_v1.MODEL_NAME, echo_v1.MODEL_VERSION): echo_v1.build_pipeline,
            (echo_v2.MODEL_NAME, echo_v2.MODEL_VERSION): echo_v2.build_pipeline,
        }
        # Discovered definitions override built-ins on key collision
        self._definitions.update(_discover_definitions(self._models_dir))
        self._remember_sources()

        self._locks: Dict[Tuple[str, str], threading.Lock] = {
            key: threading.Lock() for key in self._definitions
        }
        # Global lock guards LRU eviction (OrderedDict mutations)
        self._lru_lock = threading.Lock()
        # Keys that failed to load during warm_up — excluded from is_ready check
        self._failed_keys: set = set()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _remember_sources(self) -> None:
        """Record each discovered definition's file and mtime (for change detection)."""
        for definition_file in sorted(self._models_dir.glob("*/*/definition.py")) if self._models_dir.is_dir() else []:
            name, version = definition_file.parent.parent.name, definition_file.parent.name
            try:
                self._sources[(name, version)] = (definition_file, definition_file.stat().st_mtime)
            except OSError:
                pass

    def _refresh_definition(self, key: Tuple[str, str]) -> bool:
        """
        Re-read one definition from disk. Returns True if a definition was (re)loaded.
        Looks at models_dir/<name>/<version>/definition.py first, then falls back to a
        full scan (a definition's MODEL_NAME/MODEL_VERSION may differ from its folder).
        """
        direct = self._models_dir / key[0] / key[1] / "definition.py"
        if direct.is_file():
            try:
                found_key, build = _load_definition_file(direct)
            except Exception as exc:
                logger.warning("Failed to reload definition %s: %s", direct, exc)
                return False
            with self._lru_lock:
                self._definitions[found_key] = build
                self._locks.setdefault(found_key, threading.Lock())
                self._sources[key] = (direct, direct.stat().st_mtime)
            return found_key == key
        discovered = _discover_definitions(self._models_dir).get(key)
        if discovered is None:
            return False
        with self._lru_lock:
            self._definitions[key] = discovered
            self._locks.setdefault(key, threading.Lock())
        return True

    def refresh_if_changed(self, model_name: str, version: str) -> bool:
        """
        Reload a model when its definition.py changed on disk since it was loaded.
        Cheap (one stat call). Returns True if it reloaded. Used by the async worker so a
        deployed or fixed model is picked up without restarting the worker.
        """
        key = (model_name, version)
        src = self._sources.get(key)
        if src is None:
            # Not seen at startup: maybe deployed since. Only reload if it exists on disk now.
            if (self._models_dir / model_name / version / "definition.py").is_file():
                self.reload(model_name, version)
                return True
            return False
        path, mtime = src
        try:
            current = path.stat().st_mtime
        except OSError:
            return False
        if current != mtime:
            self.reload(model_name, version)
            return True
        return False

    def _evict_if_needed(self) -> None:
        """Evict the LRU pipeline if the cache is over the limit. Caller holds _lru_lock."""
        if self._max_loaded is None:
            return
        while len(self._pipelines) > self._max_loaded:
            evicted_key, _ = self._pipelines.popitem(last=False)  # FIFO = LRU end

    def _touch(self, key: Tuple[str, str]) -> None:
        """Mark key as most-recently-used. Caller holds _lru_lock."""
        if key in self._pipelines:
            self._pipelines.move_to_end(key)

    def _build(self, key: Tuple[str, str]) -> InferencePipeline:
        """Construct a pipeline from its definition and emit ModelLoaded. Caller holds the per-key lock."""
        start = time.time()
        pipeline = self._definitions[key]()
        _events.info(
            event="ModelLoaded", component=_COMPONENT,
            model=key[0], version=key[1], latency_ms=(time.time() - start) * 1000,
        )
        return pipeline

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, model_name: str, version: str) -> InferencePipeline:
        key = (model_name, version)
        if key not in self._definitions:
            # Deployed after startup? Look on disk once before giving up.
            if not self._refresh_definition(key) or key not in self._definitions:
                raise ModelNotFoundError(
                    f"Model '{model_name}' with version '{version}' not found."
                )

        with self._lru_lock:
            if key in self._pipelines:
                self._touch(key)
                return self._pipelines[key]

        # Not in cache — build under per-key lock (double-checked)
        with self._locks[key]:
            with self._lru_lock:
                if key in self._pipelines:
                    self._touch(key)
                    return self._pipelines[key]

            pipeline = self._build(key)

            with self._lru_lock:
                self._pipelines[key] = pipeline
                self._touch(key)
                self._evict_if_needed()

        return pipeline

    def reload(self, model_name: str, version: str) -> InferencePipeline:
        """
        Hot-reload a single pipeline.

        Re-reads its definition.py from disk (so code edits take effect), evicts the
        cached pipeline (if any) and rebuilds it.
        Thread-safe: in-flight requests using the old pipeline complete normally;
        subsequent requests get the new one.

        If the model/version wasn't registered at startup (e.g. deployed while
        this process was already running), rescans models_dir for it once
        before giving up.

        Raises ModelNotFoundError if the model/version is not registered and
        not found on disk.
        """
        key = (model_name, version)
        # Always re-read the definition from disk so edited code takes effect.
        refreshed = self._refresh_definition(key)
        if not refreshed and key not in self._definitions:
            raise ModelNotFoundError(
                f"Model '{model_name}' with version '{version}' not found."
            )

        with self._locks[key]:
            # Drop from cache so the next get() rebuilds
            with self._lru_lock:
                self._pipelines.pop(key, None)
            # Build fresh
            pipeline = self._build(key)
            with self._lru_lock:
                self._pipelines[key] = pipeline
                self._touch(key)
                self._evict_if_needed()

        return pipeline

    def warm_up(self) -> None:
        """Load all registered pipelines eagerly. Call at startup."""
        for key in self._definitions:
            t = time.time()
            try:
                self.get(key[0], key[1])
                logger.info(
                    "registry: loaded %s:%s in %.0fms",
                    key[0], key[1], (time.time() - t) * 1000,
                )
            except Exception as exc:
                logger.error("registry: failed to load %s:%s — %s", key[0], key[1], exc)
                self._failed_keys.add(key)

    def rescan(self) -> dict:
        """
        Look at models_dir again: register models deployed since startup and reload any whose
        definition.py changed on disk. Returns {"added": [...], "reloaded": [...]} as "name:version".
        """
        added, reloaded = [], []
        on_disk = sorted(self._models_dir.glob("*/*/definition.py")) if self._models_dir.is_dir() else []
        for definition_file in on_disk:
            key = (definition_file.parent.parent.name, definition_file.parent.name)
            label = f"{key[0]}:{key[1]}"
            if key not in self._definitions or key not in self._sources:
                if self._refresh_definition(key) and key in self._definitions:
                    added.append(label)
            elif self.refresh_if_changed(*key):
                reloaded.append(label)
        return {"added": added, "reloaded": reloaded}

    def is_ready(self) -> bool:
        required = set(self._definitions) - self._failed_keys
        return all(key in self._pipelines for key in required)

    def list_models(self) -> List[Tuple[str, str]]:
        return list(self._definitions.keys())
