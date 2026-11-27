"""Reading and writing mesh files (vtk). Converts to and from plain numpy arrays."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

READERS = {
    ".obj": vtk.vtkOBJReader,
    ".stl": vtk.vtkSTLReader,
    ".ply": vtk.vtkPLYReader,
    ".vtp": vtk.vtkXMLPolyDataReader,
}


def read_surface(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (N, 3) in the file's own units and triangles (M, 3). Polygons are split into triangles."""
    path = Path(path)
    try:
        reader = READERS[path.suffix.lower()]()
    except KeyError:
        raise ValueError(f"cannot read {path.suffix} files; readable: {', '.join(READERS)}") from None
    if not path.is_file():
        raise FileNotFoundError(path)
    reader.SetFileName(str(path))
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(reader.GetOutputPort())
    triangles.Update()
    polydata = triangles.GetOutput()
    if polydata.GetNumberOfPoints() == 0:
        raise ValueError(f"{path} contains no points")
    vertices = vtk_to_numpy(polydata.GetPoints().GetData()).astype(float)
    faces = vtk_to_numpy(polydata.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    return vertices, faces


def write_vtp(path: str | Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write a triangle surface as VTK XML PolyData (.vtp)."""
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, dtype=float), deep=True))
    offsets = numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(faces) + 1, 3, dtype=np.int64), deep=True)
    connectivity = numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces, dtype=np.int64).ravel(), deep=True)
    cells = vtk.vtkCellArray()
    cells.SetData(offsets, connectivity)
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cells)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(polydata)
    if not writer.Write():
        raise OSError(f"could not write {path}")
