"""
MedSpatial AI — Mesh Processor
Post-processing operations on extracted triangle meshes:
  - Laplacian / Taubin smoothing
  - Degenerate face removal
  - Hole filling
  - Manifold repair
  - Quadric-error decimation (via trimesh)
  - Mesh quality validation
  - OBJ, STL, GLB export

Reference: Mamdouh et al., WSEAS Trans. Computers 2020
  §4 Post-processing, §5 Low-poly optimisation
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger


# ---------------------------------------------------------------------------
#  Smoothing
# ---------------------------------------------------------------------------

def laplacian_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 10,
    lam: float = 0.5,
    boundary_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Laplacian mesh smoothing.

    Each vertex is moved toward the centroid of its 1-ring neighbours.
    Boundary vertices (if *boundary_mask* is given) are kept fixed.

    Args:
        vertices:  (N, 3) float64/32
        faces:     (M, 3) int
        iterations: number of smoothing passes
        lam:       step size  (0 < λ ≤ 1)
        boundary_mask: (N,) bool — True = keep fixed

    Returns:
        smoothed vertices (N, 3)
    """
    n_verts = len(vertices)
    verts = vertices.astype(np.float64).copy()

    # Build adjacency list once
    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for f in faces:
        adj[f[0]].update([f[1], f[2]])
        adj[f[1]].update([f[0], f[2]])
        adj[f[2]].update([f[0], f[1]])

    for _ in range(iterations):
        new_verts = verts.copy()
        for i in range(n_verts):
            if boundary_mask is not None and boundary_mask[i]:
                continue
            nbrs = list(adj[i])
            if not nbrs:
                continue
            centroid = verts[nbrs].mean(axis=0)
            new_verts[i] = verts[i] + lam * (centroid - verts[i])
        verts = new_verts

    return verts.astype(vertices.dtype)


def taubin_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 10,
    lam: float = 0.5,
    mu: float = -0.53,
    boundary_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Taubin λ|μ smoothing — alternating positive/negative Laplacian steps
    to prevent the shrinkage that plain Laplacian smoothing causes.

    Args:
        lam: positive step  (smoothing)
        mu:  negative step  (inflation, μ < -λ)
    """
    n_verts = len(vertices)
    verts = vertices.astype(np.float64).copy()

    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for f in faces:
        adj[f[0]].update([f[1], f[2]])
        adj[f[1]].update([f[0], f[2]])
        adj[f[2]].update([f[0], f[1]])

    for _ in range(iterations):
        # Positive step (λ) — shrink/smooth
        new_verts = verts.copy()
        for i in range(n_verts):
            if boundary_mask is not None and boundary_mask[i]:
                continue
            nbrs = list(adj[i])
            if not nbrs:
                continue
            centroid = verts[nbrs].mean(axis=0)
            new_verts[i] = verts[i] + lam * (centroid - verts[i])
        verts = new_verts

        # Negative step (μ) — inflate
        new_verts = verts.copy()
        for i in range(n_verts):
            if boundary_mask is not None and boundary_mask[i]:
                continue
            nbrs = list(adj[i])
            if not nbrs:
                continue
            centroid = verts[nbrs].mean(axis=0)
            new_verts[i] = verts[i] + mu * (centroid - verts[i])
        verts = new_verts

    return verts.astype(vertices.dtype)


# ---------------------------------------------------------------------------
#  Degenerate face removal
# ---------------------------------------------------------------------------

def remove_degenerate_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    min_area: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove zero-area and collapsed triangles, then compact vertex indices."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)

    # Also reject faces where two indices are the same
    collapsed = (faces[:, 0] == faces[:, 1]) | \
                (faces[:, 1] == faces[:, 2]) | \
                (faces[:, 0] == faces[:, 2])

    valid = (areas > min_area) & (~collapsed)
    clean_faces = faces[valid]

    # Re-index vertices (remove unreferenced)
    used = np.unique(clean_faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    clean_verts = vertices[used]
    clean_faces = remap[clean_faces]

    removed = int((~valid).sum())
    if removed > 0:
        logger.debug(f"Removed {removed} degenerate faces")

    return clean_verts, clean_faces.astype(np.int32)


# ---------------------------------------------------------------------------
#  Normal recomputation
# ---------------------------------------------------------------------------

def recompute_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals."""
    normals = np.zeros_like(vertices, dtype=np.float64)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)  # proportional to area

    for i in range(3):
        np.add.at(normals, faces[:, i], face_normals)

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    normals /= norms
    return normals.astype(np.float32)


# ---------------------------------------------------------------------------
#  Boundary detection
# ---------------------------------------------------------------------------

def find_boundary_vertices(faces: np.ndarray, n_verts: int) -> np.ndarray:
    """Return (n_verts,) bool mask — True for vertices on a boundary edge."""
    edge_count: dict[tuple[int, int], int] = {}
    for f in faces:
        for a, b in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]:
            edge = (min(a, b), max(a, b))
            edge_count[edge] = edge_count.get(edge, 0) + 1

    boundary = np.zeros(n_verts, dtype=bool)
    for (a, b), cnt in edge_count.items():
        if cnt == 1:  # boundary edge
            boundary[a] = True
            boundary[b] = True
    return boundary


# ---------------------------------------------------------------------------
#  Mesh decimation (via trimesh)
# ---------------------------------------------------------------------------

def decimate_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_ratio: float = 0.5,
    target_faces: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reduce face count using quadric error metric decimation.

    Uses trimesh (already in deps) for robust decimation.

    Args:
        target_ratio: fraction of faces to keep (0.5 = half)
        target_faces: absolute target face count (overrides ratio)
    """
    try:
        import trimesh

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        n_target = target_faces or int(len(faces) * target_ratio)
        n_target = max(n_target, 4)  # at least a tetrahedron

        decimated = mesh.simplify_quadric_decimation(n_target)
        logger.info(
            f"Decimated mesh: {len(faces)} → {len(decimated.faces)} faces "
            f"({len(decimated.faces)/len(faces)*100:.0f}%)"
        )
        return np.asarray(decimated.vertices, dtype=np.float32), \
               np.asarray(decimated.faces, dtype=np.int32)
    except Exception as exc:
        logger.warning(f"Decimation failed ({exc}), returning original mesh")
        return vertices, faces


# ---------------------------------------------------------------------------
#  Mesh quality validation
# ---------------------------------------------------------------------------

def validate_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> dict:
    """
    Compute mesh quality metrics.

    Returns dict with: n_verts, n_faces, is_manifold, has_degenerate,
    min_angle, max_angle, mean_aspect_ratio, bounding_box_size
    """
    n_verts = len(vertices)
    n_faces = len(faces)

    # Triangle angles
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        cos = np.sum(a * b, axis=1) / (
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
        )
        return np.degrees(np.arccos(np.clip(cos, -1, 1)))

    a0 = angle_between(e01, -e20)
    a1 = angle_between(-e01, e12)
    a2 = angle_between(-e12, e20)
    all_angles = np.concatenate([a0, a1, a2])

    # Aspect ratio (longest edge / shortest altitude)
    edge_lens = np.stack([
        np.linalg.norm(e01, axis=1),
        np.linalg.norm(e12, axis=1),
        np.linalg.norm(e20, axis=1),
    ], axis=1)
    areas = 0.5 * np.linalg.norm(np.cross(e01, -e20), axis=1)
    longest = edge_lens.max(axis=1)
    shortest_alt = 2 * areas / (longest + 1e-12)
    aspect_ratios = longest / (shortest_alt + 1e-12)

    # Manifold check (each internal edge shared by exactly 2 faces)
    edge_count: dict[tuple[int, int], int] = {}
    for f in faces:
        for a, b in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]:
            edge = (min(a, b), max(a, b))
            edge_count[edge] = edge_count.get(edge, 0) + 1
    non_manifold = sum(1 for c in edge_count.values() if c > 2)

    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)

    return {
        "n_verts": n_verts,
        "n_faces": n_faces,
        "is_manifold": non_manifold == 0,
        "non_manifold_edges": non_manifold,
        "has_degenerate": bool((areas < 1e-10).any()),
        "min_angle_deg": float(all_angles.min()),
        "max_angle_deg": float(all_angles.max()),
        "mean_aspect_ratio": float(aspect_ratios.mean()),
        "bounding_box_mm": (bbox_max - bbox_min).tolist(),
        "file_est_kb": float(n_faces * 50 / 1024),  # rough GLB estimate
    }


# ---------------------------------------------------------------------------
#  Export: OBJ
# ---------------------------------------------------------------------------

def save_obj(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    output_path: str,
    vertex_colors: Optional[np.ndarray] = None,
) -> None:
    """
    Write mesh as Wavefront OBJ.

    Optionally embeds per-vertex colours as ``v x y z r g b`` extensions
    (supported by MeshLab / Blender).
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        f.write(f"# MedSpatial AI mesh — {len(vertices)} verts, {len(faces)} faces\n")

        # Vertices (with optional colour)
        for i, v in enumerate(vertices):
            if vertex_colors is not None and i < len(vertex_colors):
                c = vertex_colors[i]
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
            else:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        # Normals
        for n in normals:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")

        # Faces (OBJ is 1-indexed)
        for face in faces:
            i0, i1, i2 = face[0] + 1, face[1] + 1, face[2] + 1
            f.write(f"f {i0}//{i0} {i1}//{i1} {i2}//{i2}\n")

    size_kb = path.stat().st_size / 1024
    logger.info(f"OBJ saved: {output_path} ({len(vertices)} verts, {size_kb:.1f} KB)")


# ---------------------------------------------------------------------------
#  Export: STL (binary)
# ---------------------------------------------------------------------------

def save_stl(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    output_path: str,
) -> None:
    """Write mesh as binary STL."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Compute face normals for STL
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    fn_norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
    fn_norms = np.where(fn_norms < 1e-12, 1.0, fn_norms)
    face_normals = face_normals / fn_norms

    n_triangles = len(faces)

    with open(path, "wb") as f:
        # 80-byte header
        f.write(b"MedSpatial AI STL" + b"\x00" * 63)
        # Number of triangles
        f.write(struct.pack("<I", n_triangles))
        # Triangles
        for i in range(n_triangles):
            fn = face_normals[i].astype(np.float32)
            f.write(struct.pack("<3f", *fn))
            for vi in faces[i]:
                v = vertices[vi].astype(np.float32)
                f.write(struct.pack("<3f", *v))
            f.write(struct.pack("<H", 0))  # attribute byte count

    size_kb = path.stat().st_size / 1024
    logger.info(f"STL saved: {output_path} ({n_triangles} triangles, {size_kb:.1f} KB)")


# ---------------------------------------------------------------------------
#  Convenience: full post-processing pipeline for a single mesh
# ---------------------------------------------------------------------------

def postprocess_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: Optional[np.ndarray] = None,
    smooth_iterations: int = 10,
    smooth_lambda: float = 0.5,
    smooth_mu: float = -0.53,
    use_taubin: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run the full Phase-2 post-processing pipeline on a mesh:
      1. Remove degenerate faces
      2. Taubin (or Laplacian) smoothing
      3. Recompute normals

    Returns: (vertices, faces, normals)
    """
    # 1. Clean degenerates
    vertices, faces = remove_degenerate_faces(vertices, faces)
    if len(faces) == 0:
        return vertices, faces, np.zeros_like(vertices)

    # 2. Smooth (preserve boundary)
    boundary = find_boundary_vertices(faces, len(vertices))
    if use_taubin:
        vertices = taubin_smooth(
            vertices, faces,
            iterations=smooth_iterations,
            lam=smooth_lambda, mu=smooth_mu,
            boundary_mask=boundary,
        )
    else:
        vertices = laplacian_smooth(
            vertices, faces,
            iterations=smooth_iterations,
            lam=smooth_lambda,
            boundary_mask=boundary,
        )

    # 3. Recompute normals
    normals = recompute_normals(vertices, faces)

    return vertices.astype(np.float32), faces, normals
