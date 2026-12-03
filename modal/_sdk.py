"""Safe Modal SDK loader that avoids shadowing by the local ``modal/`` directory.

Because this repository stores its Modal apps under ``modal/``, running
``python3 modal/<app>.py`` from the repository root places the repository root
on ``sys.path``, which can shadow the third-party ``modal`` SDK package.
Conversely, running ``modal run modal/<app>.py`` or executing inside a remote
Modal container preloads the third-party ``modal`` SDK into ``sys.modules["modal"]``
(including its own ``modal.config``), which shadows local ``modal.*`` imports.

This module:
  1. Resolves the real Modal SDK cleanly using ``os.path.realpath`` filtering
     and full ``modal.*`` ``sys.modules`` snapshotting so local ``modal.config``
     is never clobbered during ``unittest`` runs.
  2. Provides a collision-free ``ds41_modal`` package alias pointing to this
     directory whenever third-party ``modal`` owns ``sys.modules["modal"]``.
  3. Falls back to lightweight offline stubs (including ``app.run()`` context
     manager and ``@app.local_entrypoint()``) when the Modal SDK is unavailable
     or ``DS41_MODAL_FORCE_STUB=1`` is set.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


class ModalSDKUnavailableError(RuntimeError):
    """Raised when a real remote Modal launch is attempted without the SDK."""


class _StubImage:
    """Minimal chainable stub mirroring ``modal.Image`` for offline dry-runs."""

    def __init__(self, base: str = "debian_slim", steps: Optional[List[str]] = None) -> None:
        self.base = base
        self.steps = list(steps or [])

    @classmethod
    def debian_slim(cls, python_version: str = "3.11") -> "_StubImage":
        return cls(base=f"debian_slim:py{python_version}")

    @classmethod
    def from_registry(cls, tag: str, add_python: Optional[str] = None) -> "_StubImage":
        suffix = f"+py{add_python}" if add_python else ""
        return cls(base=f"registry:{tag}{suffix}")

    def apt_install(self, *packages: str) -> "_StubImage":
        return _StubImage(self.base, self.steps + [f"apt:{','.join(packages)}"])

    def pip_install(self, *packages: str, **kwargs: Any) -> "_StubImage":
        extra = f"({kwargs})" if kwargs else ""
        return _StubImage(self.base, self.steps + [f"pip:{','.join(packages)}{extra}"])

    def uv_pip_install(self, *packages: Any, **kwargs: Any) -> "_StubImage":
        flat: List[str] = []
        for p in packages:
            if isinstance(p, (list, tuple)):
                flat.extend(str(x) for x in p)
            else:
                flat.append(str(p))
        extra = f"({kwargs})" if kwargs else ""
        return _StubImage(self.base, self.steps + [f"uv_pip:{','.join(flat)}{extra}"])

    def entrypoint(self, entrypoint_commands: List[str]) -> "_StubImage":
        return _StubImage(self.base, self.steps + [f"entrypoint:{entrypoint_commands}"])

    def env(self, vars_dict: Dict[str, str]) -> "_StubImage":
        keys = ",".join(sorted(vars_dict.keys()))
        return _StubImage(self.base, self.steps + [f"env:{keys}"])

    def run_commands(self, *commands: str) -> "_StubImage":
        return _StubImage(self.base, self.steps + [f"run:{len(commands)}cmds"])

    def add_local_dir(self, local_path: str, remote_path: str, **kwargs: Any) -> "_StubImage":
        return _StubImage(self.base, self.steps + [f"dir:{local_path}->{remote_path}"])

    def add_local_python_source(self, *modules: str, **kwargs: Any) -> "_StubImage":
        return _StubImage(self.base, self.steps + [f"pysrc:{','.join(modules)}"])


class _StubVolume:
    """Minimal stub mirroring ``modal.Volume``."""

    def __init__(self, name: str, create_if_missing: bool = True) -> None:
        self.name = name
        self.create_if_missing = create_if_missing

    @classmethod
    def from_name(cls, name: str, create_if_missing: bool = True) -> "_StubVolume":
        return cls(name=name, create_if_missing=create_if_missing)

    def commit(self) -> None:
        return None

    def reload(self) -> None:
        return None


class _StubSecret:
    """Minimal stub mirroring ``modal.Secret``."""

    def __init__(self, name: str) -> None:
        self.name = name

    @classmethod
    def from_name(cls, name: str, required_keys: Optional[List[str]] = None) -> "_StubSecret":
        return cls(name=name)


class _StubFunctionWrapper:
    """Wraps a decorated Modal function for local inspection and safe dry-runs."""

    def __init__(self, fn: Callable[..., Any], config: Dict[str, Any]) -> None:
        self._fn = fn
        self.config = dict(config)
        self.__name__ = getattr(fn, "__name__", "modal_fn")
        self.__doc__ = getattr(fn, "__doc__", None)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)

    def local(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        raise ModalSDKUnavailableError(
            f"Cannot execute Modal remote function '{self.__name__}' without the "
            "Modal SDK installed and authenticated. Use --dry-run for local validation."
        )

    def spawn(self, *args: Any, **kwargs: Any) -> Any:
        raise ModalSDKUnavailableError(
            f"Cannot spawn Modal remote function '{self.__name__}' without the "
            "Modal SDK installed and authenticated."
        )

    def with_options(self, **kwargs: Any) -> "_StubFunctionWrapper":
        merged = dict(self.config)
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        return _StubFunctionWrapper(self._fn, merged)


class _StubApp:
    """Minimal stub mirroring ``modal.App``."""

    def __init__(self, name: str, image: Optional[Any] = None) -> None:
        self.name = name
        self.image = image
        self.registered_functions: Dict[str, Dict[str, Any]] = {}
        self.local_entrypoints: Dict[str, Callable[..., Any]] = {}

    @contextlib.contextmanager
    def run(self, *args: Any, **kwargs: Any) -> Iterator["_StubApp"]:
        """No-op hydration context manager matching ``modal.App.run()``."""
        _ = (args, kwargs)
        yield self

    def function(self, **kwargs: Any) -> Callable[[Callable[..., Any]], _StubFunctionWrapper]:
        def decorator(fn: Callable[..., Any]) -> _StubFunctionWrapper:
            self.registered_functions[fn.__name__] = dict(kwargs)
            return _StubFunctionWrapper(fn, kwargs)

        return decorator

    def cls(self, **kwargs: Any) -> Callable[[type], type]:
        def decorator(klass: type) -> type:
            self.registered_functions[klass.__name__] = dict(kwargs)
            return klass

        return decorator

    def local_entrypoint(self, *args: Any, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        _ = (args, kwargs)

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.local_entrypoints[fn.__name__] = fn
            return fn

        return decorator


class _StubModalSDK:
    """Offline fallback namespace with the Modal SDK surface used by this repo."""

    App = _StubApp
    Image = _StubImage
    Volume = _StubVolume
    Secret = _StubSecret
    __is_stub__ = True

    @staticmethod
    def web_server(port: int, startup_timeout: int = 300) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            setattr(fn, "_modal_web_server", {"port": port, "startup_timeout": startup_timeout})
            return fn

        return decorator

    @staticmethod
    def enter() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return decorator

    @staticmethod
    def exit() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return decorator


def _local_modal_dir_realpath() -> str:
    return os.path.realpath(str(Path(__file__).resolve().parent))


def _is_local_modal_module(mod: Any) -> bool:
    if mod is None:
        return False
    mfile = getattr(mod, "__file__", None)
    if mfile:
        try:
            if os.path.realpath(str(Path(mfile).resolve().parent)) == _local_modal_dir_realpath():
                return True
        except Exception:
            pass
    mpath = getattr(mod, "__path__", None)
    if mpath:
        for entry in mpath:
            try:
                if os.path.realpath(str(entry)) == _local_modal_dir_realpath():
                    return True
            except Exception:
                pass
    return False


def _is_real_modal_module(mod: Any) -> bool:
    return (
        mod is not None
        and not getattr(mod, "__is_stub__", False)
        and not _is_local_modal_module(mod)
        and hasattr(mod, "App")
        and hasattr(mod, "Image")
        and hasattr(mod, "Volume")
        and hasattr(mod, "Secret")
    )


def ensure_ds41_modal_package(local_dir: Optional[Path] = None) -> str:
    """Register collision-free ``ds41_modal`` package pointing to this directory.

    Returns ``"ds41_modal"``. Safe to call whether or not third-party ``modal``
    owns ``sys.modules["modal"]``.
    """
    target_dir = Path(local_dir).resolve() if local_dir is not None else Path(__file__).resolve().parent
    if "ds41_modal" not in sys.modules:
        pkg = types.ModuleType("ds41_modal")
        pkg.__path__ = [str(target_dir)]
        pkg.__file__ = str(target_dir / "__init__.py")
        pkg.__package__ = "ds41_modal"
        sys.modules["ds41_modal"] = pkg
    return "ds41_modal"


def load_modal_sdk() -> Tuple[Any, bool]:
    """Return ``(modal_sdk_or_stub, is_real_sdk)``.

    If ``DS41_MODAL_FORCE_STUB=1`` is set, always returns the offline stub.
    Otherwise checks whether the real third-party ``modal`` SDK is already
    imported or importable from outside this repository root (using
    ``os.path.realpath`` so symlinks such as ``/tmp`` -> ``/private/tmp`` do not
    mismatch, and snapshotting all ``modal.*`` ``sys.modules`` entries when
    local ``modal`` is already loaded so local ``modal.config`` is never clobbered).
    """
    if os.environ.get("DS41_MODAL_FORCE_STUB", "").strip() == "1":
        return _StubModalSDK, False

    existing = sys.modules.get("modal")
    if _is_real_modal_module(existing):
        return existing, True

    local_modal_real = _local_modal_dir_realpath()
    repo_root_real = os.path.realpath(str(Path(__file__).resolve().parent.parent))
    saved_path = list(sys.path)
    # Snapshot ALL modal and modal.* entries so probing never clobbers local modal.config
    had_local_modal = _is_local_modal_module(existing)
    saved_modal_modules: Dict[str, Any] = {
        k: v for k, v in list(sys.modules.items()) if k == "modal" or k.startswith("modal.")
    }
    for k in saved_modal_modules:
        sys.modules.pop(k, None)

    loaded_real: Optional[Any] = None
    try:
        sys.path = [
            p
            for p in saved_path
            if os.path.realpath(os.path.abspath(p or os.getcwd())) not in (repo_root_real, local_modal_real)
        ]
        candidate = importlib.import_module("modal")
        if _is_real_modal_module(candidate):
            loaded_real = candidate
    except Exception:
        loaded_real = None
    finally:
        sys.path = saved_path
        if had_local_modal or loaded_real is None:
            # Remove any third-party modal.* modules imported during the probe,
            # then restore the exact pre-probe local modal.* snapshot.
            for k in [k for k in list(sys.modules.keys()) if k == "modal" or k.startswith("modal.")]:
                sys.modules.pop(k, None)
            sys.modules.update(saved_modal_modules)

    if loaded_real is not None:
        return loaded_real, True
    return _StubModalSDK, False


modal_sdk, HAS_REAL_MODAL_SDK = load_modal_sdk()


def is_remote_launch_allowed() -> bool:
    """Guardrail preventing accidental paid cloud launches from local tests."""
    return HAS_REAL_MODAL_SDK and os.environ.get("DS41_ALLOW_PAID_MODAL", "").strip() == "1"


def ensure_repo_on_path() -> Path:
    """Ensure the repository root is on ``sys.path`` for direct script execution."""
    repo_root = Path(__file__).resolve().parent.parent
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return repo_root
