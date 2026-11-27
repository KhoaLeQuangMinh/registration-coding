"""Runs one config: source -> steps -> target, and writes one report per mesh.

Output folder (the config's `out`), rebuilt from scratch on every run so no stale mesh survives:
    config.yaml                 the config that produced this folder
    meshes/...                  whatever the target writes (absent when the config has no target)
    reports/<case>_<name>.json  per mesh: status, every part's log entry, the final transform
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Collection
from pathlib import Path

import numpy as np
import yaml

from adapter.interfaces import StepFailed
from adapter.registry import build

CONFIG_KEYS = {"out", "source", "steps", "target"}
MARKER = ".adapter_run"


def run(config: dict, cases: Collection[str] | None = None) -> list[dict]:
    """Run a config; returns one summary per mesh. Meshes whose steps fail are reported, and the run goes on."""
    unknown = set(config) - CONFIG_KEYS
    missing = {"out", "source"} - set(config)
    if unknown or missing:
        raise ValueError(f"config: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")

    source = build("source", config["source"])
    steps = [build("step", spec) for spec in config.get("steps") or []]
    out = Path(config["out"])
    _prepare(out)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    target = build("target", config["target"], out_dir=out / "meshes") if "target" in config else None
    (out / "reports").mkdir()

    summaries = []
    for mesh in source.load(cases):
        status, error, output = "ok", "", None
        try:
            for step in steps:
                mesh = step.apply(mesh)
            if target is not None:
                output = str(target.write(mesh))
        except StepFailed as e:
            mesh, status, error = e.mesh, "failed", str(e)
        report = {"case": mesh.case, "name": mesh.name, "status": status, "error": error, "output": output,
                  "transform": mesh.transform, "log": list(mesh.log)}
        report_path = out / "reports" / f"{mesh.case}_{mesh.name}.json"
        report_path.write_text(json.dumps(report, indent=2, default=_jsonable))
        summaries.append({**report, "report": str(report_path)})
    if not summaries:
        raise ValueError(f"the source found no meshes{' for cases ' + ', '.join(cases) if cases else ''}")
    return summaries


def _prepare(out: Path) -> None:
    """Empty the output folder, refusing to touch a non-empty folder that this adapter did not make."""
    if out.exists():
        if any(out.iterdir()) and not (out / MARKER).exists():
            raise RuntimeError(f"{out} is not empty and was not made by the adapter; choose another 'out'")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MARKER).write_text("Made by `python -m adapter`. This folder is deleted and rebuilt on every run.\n")


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot write {type(value).__name__} to a report")
