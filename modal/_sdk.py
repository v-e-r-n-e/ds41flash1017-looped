"""Safe Modal SDK loader that avoids shadowing by the local ``modal/`` directory.

Because this repository stores its Modal apps under ``modal/``, running
``python3 modal/<app>.py`` from the repository root places the repository root
on ``sys.path``, which can shadow the third-party ``modal`` SDK package.

This module resolves the real Modal SDK when installed (including when launched
via ``modal run modal/<app>.py``) and falls back to lightweight local stubs so
that ``--dry-run``, cost estimation, and local unit tests work cleanly without
requiring the Modal SDK or network access.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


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


class _StubApp:
    """Minimal stub mirroring ``modal.App``."""

    def __init__(self, name: str, image: Optional[Any] = None) -> None:
        self.name = name
        self.image = image
        self.registered_functions: Dict[str, Dict[str, Any]] = {}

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

    def local_entrypoint(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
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


def _is_real_modal_module(mod: Any) -> bool:
    return (
        mod is not None
        and not getattr(mod, "__is_stub__", False)
        and hasattr(mod, "App")
        and hasattr(mod, "Image")
        and hasattr(mod, "Volume")
        and hasattr(mod, "Secret")
    )


def load_modal_sdk() -> Tuple[Any, bool]:
    """Return ``(modal_sdk_or_stub, is_real_sdk)``.

    If ``DS41_MODAL_FORCE_STUB=1`` is set, always returns the offline stub.
    Otherwise checks whether the real third-party ``modal`` SDK is already
    imported or importable from outside this repository root.
    """
    if os.environ.get("DS41_MODAL_FORCE_STUB", "").strip() == "1":
        return _StubModalSDK, False

    existing = sys.modules.get("modal")
    if _is_real_modal_module(existing):
        return existing, True

    repo_root = str(Path(__file__).resolve().parent.parent)
    modal_dir = str(Path(__file__).resolve().parent)
    saved_path = list(sys.path)
    saved_modal = sys.modules.pop("modal", None)
    try:
        sys.path = [
            p
            for p in saved_path
            if os.path.abspath(p or os.getcwd()) not in (repo_root, modal_dir)
        ]
        candidate = importlib.import_module("modal")
        if _is_real_modal_module(candidate):
            return candidate, True
    except Exception:
        pass
    finally:
        sys.path = saved_path
        if saved_modal is not None:
            sys.modules["modal"] = saved_modal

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
