"""Measurements on triangle meshes (numpy + scipy only, no mesh library)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def edges_with_counts(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every distinct edge (K, 2), smaller vertex index first, and how many triangles share it."""
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    return np.unique(edges, axis=0, return_counts=True)


def boundary_edges(faces: np.ndarray) -> np.ndarray:
    """Edges used by only one triangle: the rims of holes. A closed surface has none."""
    edges, counts = edges_with_counts(faces)
    return edges[counts == 1]


def non_manifold_edges(faces: np.ndarray) -> np.ndarray:
    """Edges shared by more than two triangles. A clean surface has none."""
    edges, counts = edges_with_counts(faces)
    return edges[counts > 2]


def count_groups(edges: np.ndarray) -> int:
    """Number of connected groups formed by the given edges (e.g. boundary edges -> number of holes)."""
    if len(edges) == 0:
        return 0
    used, local = np.unique(edges, return_inverse=True)
    local = local.reshape(-1, 2)
    n = len(used)
    graph = coo_matrix((np.ones(len(local)), (local[:, 0], local[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[0]


def hole_perimeters(vertices: np.ndarray, faces: np.ndarray) -> list[float]:
    """Length of each hole's rim, longest first (in the vertices' units). A closed surface has none."""
    rims = boundary_edges(faces)
    if len(rims) == 0:
        return []
    used, local = np.unique(rims, return_inverse=True)
    local = local.reshape(-1, 2)
    graph = coo_matrix((np.ones(len(local)), (local[:, 0], local[:, 1])), shape=(len(used), len(used)))
    _, hole_of_vertex = connected_components(graph, directed=False)
    lengths = np.linalg.norm(vertices[rims[:, 0]] - vertices[rims[:, 1]], axis=1)
    perimeters = np.bincount(hole_of_vertex[local[:, 0]], weights=lengths)
    return sorted(perimeters.tolist(), reverse=True)


def count_pieces(faces: np.ndarray) -> int:
    """Number of separate pieces: groups of triangles connected through shared vertices."""
    return count_groups(faces[:, [0, 1, 1, 2]].reshape(-1, 2))


def extent(vertices: np.ndarray) -> np.ndarray:
    """Size of the axis-aligned bounding box (3,)."""
    return vertices.max(axis=0) - vertices.min(axis=0)


def enclosed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Volume enclosed by the surface. Only meaningful when the surface is closed."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0
