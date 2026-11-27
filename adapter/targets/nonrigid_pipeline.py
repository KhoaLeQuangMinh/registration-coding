"""Target: the layout nonrigid-data-generation-pipeline reads with `run_nonrigid.py --mesh_source_folder`."""
from __future__ import annotations

from pathlib import Path

from adapter.mesh import Mesh
from adapter.mesh_io import write_vtp
from adapter.registry import register
from adapter.units import to_metres


@register("target", "nonrigid_pipeline")
class NonrigidPipeline:
    """Writes <out_dir>/<case>/<name>.vtp.

    What the pipeline expects (run_nonrigid.py):
      - one sub-folder per patient; the pipeline cycles through them, one per sample
      - the liver matched by the file name "liver.vtp"; other objects by their name (e.g. "tumor_A")
      - millimetres: it multiplies every source mesh by 1e-3
    """

    def __init__(self, out_dir: str | Path, units: str = "mm"):
        self.out_dir = Path(out_dir)
        self.units = units
        self.scale = 1.0 / to_metres(units)

    def write(self, mesh: Mesh) -> Path:
        path = self.out_dir / mesh.case / f"{mesh.name}.vtp"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_vtp(path, mesh.vertices * self.scale, mesh.faces)
        return path
