"""The released PIVOTS model (pivots_v5), run exactly the way its own inference script runs it.

Inputs go through PIVOTS's LaparoscopicDataset (its preprocessing: centring on the preop bounding box, random
internal points, resampling to 2500 points, normals) and predictions are carried to other points with PIVOTS's
own Gaussian-kernel interpolation, so results stay comparable with anyone else running the released model.
Only the file shuffling around it is ours.

Units: metres in and out. PIVOTS only does the non-rigid part: the preop surface and the intraop points must
already be rigidly aligned (in the same frame).
"""
from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import vtk
import yaml
from vtk.util import numpy_support

PIVOTS_REPO = Path(os.environ.get("PIVOTS_REPO", Path(__file__).resolve().parents[2] / "PIVOTS"))


def _import_pivots():
    if str(PIVOTS_REPO) not in sys.path:
        sys.path.insert(0, str(PIVOTS_REPO))
    from data import vtk_utils
    from data.data_laparscopic import LaparoscopicDataset
    from models.P_V2S_Net_V5_downsampled_intraop_v2_I2P_dgcnn import PV2SNetV5DownsampledIntraopV2I2PDGCNN
    return vtk_utils, LaparoscopicDataset, {"PV2SNetV5DownsampledIntraopV2I2PDGCNN": PV2SNetV5DownsampledIntraopV2I2PDGCNN}


def points_to_polydata(points: np.ndarray) -> vtk.vtkPolyData:
    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(points, dtype=float), deep=True))
    poly.SetPoints(pts)
    verts = vtk.vtkCellArray()
    for i in range(len(points)):
        verts.InsertNextCell(1)
        verts.InsertCellPoint(i)
    poly.SetVerts(verts)
    return poly


@dataclass
class Deformation:
    """PIVOTS's prediction for one case: movement at its 2500 preop sample points, in the input frame."""
    sample_points: np.ndarray      # (n, 3) metres, input frame
    displacement: np.ndarray       # (n, 3) metres
    _vtk_utils: object

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Move arbitrary points (e.g. all liver vertices, a tumour) with PIVOTS's own interpolation kernel."""
        field = points_to_polydata(self.sample_points)
        arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(self.displacement), deep=True)
        arr.SetName("displacement_predicted")
        field.GetPointData().AddArray(arr)
        moved = self._vtk_utils.apply_deformation(points_to_polydata(points), field,
                                                  displacement_array_name="displacement_predicted")
        return numpy_support.vtk_to_numpy(moved.GetPoints().GetData()).astype(float)


class Pivots:
    def __init__(self, checkpoint_dir: Path = PIVOTS_REPO / "checkpoints/pivots_v5/0", device: str = "cpu",
                 fix_normals: bool = True):
        self.fix_normals = fix_normals
        self.vtk_utils, self.Dataset, models = _import_pivots()
        params = yaml.safe_load(open(Path(checkpoint_dir) / "params.yaml"))
        cmd = yaml.safe_load(open(Path(checkpoint_dir).parent / "command_line_args.yaml"))
        self.device = device
        # Same construction as test_pivots_generic.py, model version v5:
        self.model = models[cmd["model"]](
            n_input_features=5, n_preprocess_features=50,
            n_intermediate_features=[200, 150, 110, 80, 60, 50],
            n_intermediate_points=[params[f"n_layer_{i}_pre_points"] for i in range(6)],
            n_output_features=3, embedding_size=params["embedding_size"],
            points_per_region=params["points_per_region"],
            enc_freq=[2e-2, 2e-1, 2, 4, 8, 16, 32, 64], enc_freq_scale=1,
            append_df_self=True, append_df_cross=True, append_positional_encoding=True, compact_return=True,
        )
        state = torch.load(Path(checkpoint_dir) / "best_model.pth", map_location=device, weights_only=False)
        self.model.load_state_dict(state["model_state_dict"])
        self.model.to(device).eval()
        torch.manual_seed(1234)

    @property
    def name(self) -> str:
        return "PIVOTS v5" + ("" if self.fix_normals else " (as released)")

    @staticmethod
    def closed(preop_surface: vtk.vtkPolyData) -> tuple[vtk.vtkPolyData, int]:
        """PIVOTS needs a closed preop surface: it creates its internal points with an inside test
        (vtkExtractEnclosedPoints), which fails on an open surface and then silently yields no internal points.
        Close any holes with the adapter's fill_holes step (no existing vertex moves). Returns (surface, holes)."""
        from adapter.mesh import Mesh
        from adapter.steps.fill_holes import FillHoles
        tri = vtk.vtkTriangleFilter()
        tri.SetInputData(preop_surface)
        tri.Update()
        surf = tri.GetOutput()
        vertices = numpy_support.vtk_to_numpy(surf.GetPoints().GetData()).astype(float)
        faces = numpy_support.vtk_to_numpy(surf.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        filled = FillHoles().apply(Mesh(case="pivots", name="preop", vertices=vertices, faces=faces))
        holes = filled.log[-1]["holes_filled"]
        if not holes:
            return preop_surface, 0
        poly = points_to_polydata(filled.vertices)
        poly.SetVerts(vtk.vtkCellArray())
        cells = vtk.vtkCellArray()
        conn = np.c_[np.full(len(filled.faces), 3), filled.faces].astype(np.int64).ravel()
        cells.ImportLegacyFormat(numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
        poly.SetPolys(cells)
        return poly, holes

    def _inputs(self, preop: vtk.vtkPolyData, intraop: vtk.vtkPolyData, npoints: int = 2500) -> dict:
        """PIVOTS's LaparoscopicDataset.__getitem__ (data/data_laparscopic.py, commit 045b736), step by step,
        for in-memory meshes with scale=1, center=True, random_pert=False.

        One switch, self.fix_normals. The released code computes the preop surface normals on the ORIGINAL
        surface points, then resamples the surface (5 mm) and pairs the resampled points with those normals by
        index. Resampling removes duplicates and reorders, so points get another point's normal (0% correctly
        paired on the P2I-LReg models), and when resampling adds points the indexing runs off the end (crash).
        fix_normals=False reproduces the released behaviour (and its crash); True computes the normals on the
        resampled points, as intended."""
        from data import pc_utils
        vtk_utils = self.vtk_utils
        x0, x1, y0, y1, z0, z1 = preop.GetBounds()
        for name, m in (("Preoperative", preop), ("Intraoperative", intraop)):
            b = m.GetBounds()
            d = (b[1] - b[0], b[3] - b[2], b[5] - b[4])
            assert max(d) < 1 and min(d) > 0.01, f"{name} data has dimensions {d}; PIVOTS expects metres"
        center = [-(x0 + x1) / 2, -(y0 + y1) / 2, -(z0 + z1) / 2]

        def shifted(mesh):
            t = vtk.vtkTransform()
            t.Translate(center)
            tf = vtk.vtkTransformFilter()
            tf.SetTransform(t)
            tf.SetInputData(mesh)
            tf.Update()
            return tf.GetOutput()

        preop_surface = shifted(preop)
        internal_points = vtk_utils.create_random_internal_points(
            surface_mesh=preop_surface, points_to_create=preop_surface.GetNumberOfPoints())
        normals_released = pc_utils.generate_normals_o3d(
            numpy_support.vtk_to_numpy(preop_surface.GetPoints().GetData()), show=False, output_path=False)
        preop_surface = vtk_utils.resample_polydata(preop_surface)
        distance_field = vtk_utils.df(mesh=internal_points, surface=preop_surface)
        preop_internal_xyz = numpy_support.vtk_to_numpy(internal_points.GetPoints().GetData())
        preop_surface_xyz = numpy_support.vtk_to_numpy(preop_surface.GetPoints().GetData())
        preop_internal_dists = np.expand_dims(numpy_support.vtk_to_numpy(distance_field), axis=1)
        preop_surface_normals = (pc_utils.generate_normals_o3d(preop_surface_xyz, show=False, output_path=False)
                                 if self.fix_normals else normals_released)
        preop_internal_normals = np.zeros((preop_internal_xyz.shape[0], 3), dtype=float)
        preop_surface_dists = np.zeros((preop_surface_xyz.shape[0], 1), dtype=float)
        r_internal, r_surface = pc_utils.set_point_ratio(
            [preop_internal_xyz, preop_internal_dists, preop_internal_normals],
            [preop_surface_xyz, preop_surface_dists, preop_surface_normals], ratio=0.3, total_points=npoints)
        preop_np = np.concatenate([np.concatenate((i, s), axis=0) for i, s in zip(r_internal, r_surface)], axis=1)

        intraop_ply = vtk_utils.unstructured_grid_to_poly(shifted(intraop))
        intraop_ply = vtk_utils.resample_polydata(intraop_ply, max_num_points=2500, clean=False)
        intraop_np = numpy_support.vtk_to_numpy(intraop_ply.GetPoints().GetData())
        intraop_normals = pc_utils.generate_normals_o3d(intraop_np, show=False, output_path=False)
        intraop_np = pc_utils.set_npoints([np.concatenate((intraop_np, intraop_normals), axis=1)], npoints)[0]
        return {"preop": torch.FloatTensor(preop_np).transpose(0, 1),
                "intraop": torch.FloatTensor(intraop_np).transpose(0, 1), "transform_center": center}

    @torch.no_grad()
    def register(self, preop_surface: vtk.vtkPolyData, intraop: vtk.vtkPolyData | np.ndarray,
                 intraop_seed: int = 0) -> Deformation:
        """preop_surface: liver surface (m), closed first if it has holes. intraop: partial surface or point
        cloud (m), same frame. intraop_seed: which random 2500-point subsample of the intraop data PIVOTS sees."""
        preop_surface, self.last_holes_filled = self.closed(preop_surface)
        if isinstance(intraop, np.ndarray):
            intraop = points_to_polydata(intraop)
        from data.data_laparscopic import reset_seed
        reset_seed(0)                                             # as LaparoscopicDataset.__init__ does
        vtk.vtkMath.RandomSeed(intraop_seed)   # ours: PIVOTS's intraop subsampling (vtkMaskPoints) is unseeded
        data = self._inputs(preop_surface, intraop)
        preop = data["preop"].to(self.device).unsqueeze(0)
        intra = data["intraop"].to(self.device).unsqueeze(0)
        result = self.model(preop=preop, intraop=intra)[-1]["result"]
        coords = preop.cpu().numpy()[0, :3].T
        displ = result.cpu().numpy()[0, :3].T
        keep = np.abs(coords[:, 0]) < 1e3                         # drop PIVOTS's dummy padding points
        centre = np.asarray(data["transform_center"], dtype=float)  # PIVOTS shifted everything by this
        return Deformation(coords[keep] - centre, displ[keep], self.vtk_utils)
