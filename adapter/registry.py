"""Name -> class lookup, so configs can pick parts by name.

A part registers itself where it is defined:

    @register("step", "fill_holes")
    class FillHoles: ...

Every module in adapter/sources, steps, checks and targets is imported automatically the first time a part is built,
so adding a part never means editing another file.
"""
from __future__ import annotations

import importlib
import pkgutil

KINDS = {"source": "adapter.sources", "step": "adapter.steps", "check": "adapter.checks", "target": "adapter.targets"}

_registry: dict[str, dict[str, type]] = {kind: {} for kind in KINDS}
_discovered = False


def register(kind: str, name: str):
    """Class decorator: make the class buildable from a config as {type: name}."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; kinds are {sorted(KINDS)}")

    def decorator(cls: type) -> type:
        existing = _registry[kind].get(name)
        if existing is not None and existing is not cls:
            raise ValueError(f"{kind} {name!r} is already registered by {existing.__module__}.{existing.__name__}")
        _registry[kind][name] = cls
        return cls

    return decorator


def discover() -> None:
    """Import every module in the part folders, which runs their @register decorators."""
    global _discovered
    if _discovered:
        return
    for package_name in KINDS.values():
        package = importlib.import_module(package_name)
        for module in pkgutil.iter_modules(package.__path__):
            importlib.import_module(f"{package_name}.{module.name}")
    _discovered = True


def available(kind: str) -> list[str]:
    discover()
    return sorted(_registry[kind])


def build(kind: str, spec: str | dict, **inject):
    """Build a part from its config entry: a name ("closed") or a dict ({type: extent, max_m: 0.3}).

    `inject` passes values the runner owns (e.g. a target's out_dir) on top of the config's parameters.
    """
    discover()
    params = {"type": spec} if isinstance(spec, str) else dict(spec)
    if "type" not in params:
        raise ValueError(f"{kind} entry {spec!r} has no 'type'")
    name = params.pop("type")
    try:
        cls = _registry[kind][name]
    except KeyError:
        raise ValueError(f"unknown {kind} {name!r}; available: {', '.join(available(kind)) or 'none'}") from None
    try:
        return cls(**params, **inject)
    except TypeError as e:
        raise ValueError(f"bad parameters for {kind} {name!r}: {e}") from None
