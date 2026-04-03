"""
MedSpatial AI — Three-Phase Transformation Pipeline
Converts DICOM volumes into production-quality 3D meshes.

Reference: Mamdouh et al., "Converting 2D-Medical Image Files 'DICOM' into 3D",
           WSEAS Transactions on Computers, Vol. 19, 2020.

Phase 1 — Pre-process → Segment → During-process → 3D mask/polygon
Phase 2 — Post-process mesh → OBJ export
Phase 3 — Low-poly optimisation → validation → final export

The current ReconstructionService logic is kept as a failsafe: if any phase
throws, the pipeline rolls back to the legacy path automatically.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from scipy import ndimage
from skimage import measure

from app.config import settings
from app.core.mesh_generator import MeshGenerator
from app.core.mesh_processor import (
    decimate_mesh,
    postprocess_mesh,
    recompute_normals,
    save_obj,
    save_stl,
    validate_mesh,
)
from app.core.volume_processor import VolumeProcessor


# ---------------------------------------------------------------------------
#  Data classes for pipeline results
# ---------------------------------------------------------------------------

@dataclass
class PhaseResult:
    """Result of a single pipeline phase."""
    phase: int
    success: bool
    duration_sec: float = 0.0
    error: Optional[str] = None
    details: dict = field(default_factory=dict)


@dataclass
class MeshResult:
    """A single extracted mesh."""
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    quality: Optional[dict] = None


@dataclass
class PipelineResult:
    """Complete output of the 3-phase pipeline."""
    success: bool
    pipeline_used: str  # "new" | "legacy"
    phases: list[PhaseResult] = field(default_factory=list)
    # Phase 1 outputs
    segmentation_masks: Optional[dict[str, np.ndarray]] = None
    segmentation_thresholds: Optional[list[float]] = None
    data_quality: Optional[dict] = None
    # Phase 2 outputs
    meshes: dict[str, MeshResult] = field(default_factory=dict)
    primary_mesh_path: Optional[str] = None
    obj_mesh_path: Optional[str] = None
    stl_mesh_path: Optional[str] = None
    layer_mesh_paths: dict[str, str] = field(default_factory=dict)
    layer_obj_paths: dict[str, str] = field(default_factory=dict)
    # Phase 3 outputs
    low_poly_mesh_path: Optional[str] = None
    low_poly_obj_path: Optional[str] = None
    low_poly_stl_path: Optional[str] = None
    mesh_quality: Optional[dict] = None
    low_poly_quality: Optional[dict] = None
    # Error info
    error: Optional[str] = None


# ---------------------------------------------------------------------------
#  Tissue-specific mesh extraction configuration
# ---------------------------------------------------------------------------

# Adaptive iso-levels per tissue type (instead of a single 300.0)
TISSUE_CONFIGS = {
    "bone": {
        "hu_min": 200.0,
        "hu_max": 3000.0,
        "iso_level": 400.0,
        "color": [0.95, 0.92, 0.84],
        "opacity": 0.9,
        "description": "Skeletal structures",
    },
    "soft_tissue": {
        "hu_min": -100.0,
        "hu_max": 200.0,
        "iso_level": 40.0,
        "color": [0.88, 0.68, 0.58],
        "opacity": 0.5,
        "description": "Organs, muscles, soft tissue",
    },
    "lung_fat": {
        "hu_min": -500.0,
        "hu_max": -100.0,
        "iso_level": -300.0,
        "color": [0.75, 0.55, 0.65],
        "opacity": 0.3,
        "description": "Lung parenchyma and fat",
    },
    "vessel": {
        "hu_min": 100.0,
        "hu_max": 500.0,
        "iso_level": 200.0,
        "color": [0.85, 0.25, 0.25],
        "opacity": 0.7,
        "description": "Blood vessels (contrast-enhanced)",
    },
    "air": {
        "hu_min": -1024.0,
        "hu_max": -500.0,
        "iso_level": -750.0,
        "color": [0.3, 0.4, 0.8],
        "opacity": 0.15,
        "description": "Airways and pneumothorax spaces",
    },
}


# ---------------------------------------------------------------------------
#  Pipeline class
# ---------------------------------------------------------------------------

class TransformationPipeline:
    """
    Three-phase DICOM→3D transformation pipeline.

    Usage::

        pipeline = TransformationPipeline()
        result = pipeline.run(volume, voxel_spacing, scan_id, output_dir)

    If the new pipeline fails at any phase, it automatically falls back to
    the legacy marching-cubes-only approach.
    """

    def __init__(self) -> None:
        self.vol_proc = VolumeProcessor()
        self.mesh_gen = MeshGenerator()

    # ===================================================================
    #  PUBLIC ENTRY POINT
    # ===================================================================

    def run(
        self,
        volume: np.ndarray,
        voxel_spacing: np.ndarray,
        scan_id: str,
        output_dir: str,
        decimate_ratio: float = 0.5,
        smooth_iterations: int = 10,
    ) -> PipelineResult:
        """
        Execute the full 3-phase pipeline with automatic failsafe.

        Args:
            volume:  3D numpy array in Hounsfield Units (z, y, x)
            voxel_spacing: [z, y, x] in mm
            scan_id: unique identifier for file naming
            output_dir: base directory for mesh outputs
            decimate_ratio: fraction of faces to keep for low-poly (0.5 = 50%)
            smooth_iterations: number of Taubin smoothing passes
        """
        result = PipelineResult(success=False, pipeline_used="new")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        volume = volume.astype(np.float32, copy=False)
        if volume.ndim != 3:
            result.error = f"Expected 3D volume, got shape {volume.shape}"
            return self._fallback(volume, voxel_spacing, scan_id, output_dir, result)

        # ── Phase 1 ───────────────────────────────────────────
        try:
            t0 = time.perf_counter()
            phase1 = self._phase1_preprocess_segment(volume, voxel_spacing)
            dt = time.perf_counter() - t0
            result.phases.append(PhaseResult(phase=1, success=True, duration_sec=dt, details=phase1.get("details", {})))
            result.segmentation_masks = phase1["masks"]
            result.segmentation_thresholds = phase1.get("thresholds")
            result.data_quality = phase1.get("data_quality")
            processed_volume = phase1["processed_volume"]
            logger.info(f"Phase 1 completed in {dt:.1f}s")
        except Exception as exc:
            logger.error(f"Phase 1 failed: {exc}")
            result.phases.append(PhaseResult(phase=1, success=False, error=str(exc)))
            return self._fallback(volume, voxel_spacing, scan_id, output_dir, result)

        # ── Phase 2 ───────────────────────────────────────────
        try:
            t0 = time.perf_counter()
            phase2 = self._phase2_mesh_extract_postprocess(
                processed_volume, voxel_spacing, scan_id, output_dir,
                result.segmentation_masks, smooth_iterations,
            )
            dt = time.perf_counter() - t0
            result.phases.append(PhaseResult(phase=2, success=True, duration_sec=dt, details=phase2.get("details", {})))
            result.meshes = phase2["meshes"]
            result.primary_mesh_path = phase2.get("primary_glb")
            result.obj_mesh_path = phase2.get("primary_obj")
            result.stl_mesh_path = phase2.get("primary_stl")
            result.layer_mesh_paths = phase2.get("layer_glb_paths", {})
            result.layer_obj_paths = phase2.get("layer_obj_paths", {})
            result.mesh_quality = phase2.get("quality")
            logger.info(f"Phase 2 completed in {dt:.1f}s")
        except Exception as exc:
            logger.error(f"Phase 2 failed: {exc}")
            result.phases.append(PhaseResult(phase=2, success=False, error=str(exc)))
            return self._fallback(volume, voxel_spacing, scan_id, output_dir, result)

        # ── Phase 3 ───────────────────────────────────────────
        try:
            t0 = time.perf_counter()
            phase3 = self._phase3_low_poly(
                result.meshes, scan_id, output_dir, decimate_ratio,
            )
            dt = time.perf_counter() - t0
            result.phases.append(PhaseResult(phase=3, success=True, duration_sec=dt, details=phase3.get("details", {})))
            result.low_poly_mesh_path = phase3.get("low_poly_glb")
            result.low_poly_obj_path = phase3.get("low_poly_obj")
            result.low_poly_stl_path = phase3.get("low_poly_stl")
            result.low_poly_quality = phase3.get("quality")
            logger.info(f"Phase 3 completed in {dt:.1f}s")
        except Exception as exc:
            logger.error(f"Phase 3 failed: {exc}")
            result.phases.append(PhaseResult(phase=3, success=False, error=str(exc)))
            # Phase 3 failure is non-fatal — we still have the full-res mesh
            logger.warning("Phase 3 failed but full-res mesh is available")

        result.success = True
        total = sum(p.duration_sec for p in result.phases)
        logger.info(f"Pipeline complete: {total:.1f}s total, {len(result.meshes)} meshes")
        return result

    # ===================================================================
    #  PHASE 1: Pre-process → Segment → During-process
    # ===================================================================

    def _phase1_preprocess_segment(
        self,
        volume: np.ndarray,
        voxel_spacing: np.ndarray,
    ) -> dict:
        """
        Phase 1 (Mamdouh §3):
        a) Pre-process: bilateral filter, median filter, body mask
        b) Segmentation: multi-OTSU + HU threshold masks
        c) During-process: trim, smooth boundaries, fill holes
        """
        details: dict = {}

        # ── 1a. Assess data quality ────────────────────────────
        data_quality = self.vol_proc.assess_data_quality(volume)
        details["data_quality"] = data_quality

        # ── 1a. Pre-process ────────────────────────────────────
        # Clip HU range
        vol = self.vol_proc.clip_hu(volume)

        # Body mask (separate body from scanner bed / air)
        body_mask = self.vol_proc.extract_body_mask(vol, threshold=-400.0)
        details["body_voxels"] = int(body_mask.sum())

        # Bilateral filter (edge-preserving denoise)
        vol = self.vol_proc.bilateral_filter_3d(
            vol,
            sigma_spatial=settings.BILATERAL_SIGMA_SPATIAL,
            sigma_range=settings.BILATERAL_SIGMA_RANGE,
        )

        # Median filter (salt-pepper)
        vol = self.vol_proc.median_filter_3d(vol, size=settings.MEDIAN_FILTER_SIZE)

        # ── 1b. Segmentation division ──────────────────────────
        # Multi-OTSU for automatic tissue class discovery
        label_volume, thresholds = self.vol_proc.multi_otsu_segment(
            vol,
            n_classes=settings.OTSU_NUM_CLASSES,
            body_mask=body_mask,
        )
        details["otsu_thresholds"] = thresholds

        # Also compute HU-based tissue masks (clinically grounded)
        tissue_masks = self.vol_proc.hu_threshold_segment(vol, body_mask=body_mask)
        details["tissue_classes"] = list(tissue_masks.keys())

        # ── 1c. During-process ─────────────────────────────────
        # For each tissue mask: trim small components, fill holes, smooth boundaries
        cleaned_masks: dict[str, np.ndarray] = {}
        for name, mask in tissue_masks.items():
            m = self.vol_proc.trim_small_components(mask, min_voxels=settings.MIN_COMPONENT_VOXELS)
            m = self.vol_proc.fill_segment_holes(m)
            m = self.vol_proc.smooth_segment_boundary(m, sigma=1.0)
            cleaned_masks[name] = m

        details["mask_voxel_counts"] = {
            name: int((m > 0.5).sum()) for name, m in cleaned_masks.items()
        }

        return {
            "processed_volume": vol,
            "masks": cleaned_masks,
            "thresholds": thresholds,
            "data_quality": data_quality,
            "details": details,
        }

    # ===================================================================
    #  PHASE 2: Mesh extraction + Post-processing + OBJ export
    # ===================================================================

    def _phase2_mesh_extract_postprocess(
        self,
        volume: np.ndarray,
        voxel_spacing: np.ndarray,
        scan_id: str,
        output_dir: str,
        seg_masks: dict[str, np.ndarray],
        smooth_iterations: int = 10,
    ) -> dict:
        """
        Phase 2 (Mamdouh §4):
        a) Extract mesh per tissue using adaptive iso-levels + segmentation masks
        b) Post-process: Taubin smooth, remove degenerate, recompute normals
        c) Export OBJ + STL + GLB
        """
        out = Path(output_dir)
        meshes: dict[str, MeshResult] = {}
        layer_glb: dict[str, str] = {}
        layer_obj: dict[str, str] = {}
        details: dict = {}

        # We need a common spatial reference so layers align.
        # Compute a single center/scale from the overall volume.
        global_center = None
        global_scale = None

        # ── Extract primary mesh (composite of all tissues) ────
        primary_verts, primary_faces, primary_normals = self._extract_composite_mesh(
            volume, voxel_spacing,
        )

        if primary_verts is not None and len(primary_faces) > 0:
            # Post-process
            primary_verts, primary_faces, primary_normals = postprocess_mesh(
                primary_verts, primary_faces, primary_normals,
                smooth_iterations=smooth_iterations,
            )

            # Compute global center/scale from primary mesh
            global_center = (primary_verts.max(axis=0) + primary_verts.min(axis=0)) / 2
            max_extent = np.abs(primary_verts - global_center).max()
            global_scale = 100.0 / max_extent if max_extent > 0 else 1.0

            # Apply center/scale
            primary_verts = (primary_verts - global_center) * global_scale

            quality = validate_mesh(primary_verts, primary_faces)

            meshes["primary"] = MeshResult(
                name="primary", vertices=primary_verts,
                faces=primary_faces, normals=primary_normals,
                quality=quality,
            )

            # Save GLB
            glb_path = str(out / f"{scan_id}.glb")
            self.mesh_gen.save_glb(primary_verts, primary_faces, primary_normals, glb_path)

            # Save OBJ
            obj_path = str(out / f"{scan_id}.obj")
            save_obj(primary_verts, primary_faces, primary_normals, obj_path)

            # Save STL
            stl_path = str(out / f"{scan_id}.stl")
            save_stl(primary_verts, primary_faces, primary_normals, stl_path)

            details["primary_quality"] = quality

        # ── Extract per-tissue layer meshes ─────────────────────
        for tissue_name, config in TISSUE_CONFIGS.items():
            try:
                mask = seg_masks.get(tissue_name)
                if mask is None or (mask > 0.5).sum() < 100:
                    continue

                verts, faces, normals = self._extract_tissue_mesh(
                    volume, mask, config, voxel_spacing,
                )
                if verts is None or len(faces) == 0:
                    continue

                # Post-process
                verts, faces, normals = postprocess_mesh(
                    verts, faces, normals,
                    smooth_iterations=max(3, smooth_iterations // 2),
                )

                # Apply SAME center/scale as primary mesh for alignment
                if global_center is not None and global_scale is not None:
                    verts = (verts - global_center) * global_scale

                quality = validate_mesh(verts, faces)
                meshes[tissue_name] = MeshResult(
                    name=tissue_name, vertices=verts,
                    faces=faces, normals=normals,
                    quality=quality,
                )

                # Save GLB
                glb_path = str(out / f"{scan_id}_{tissue_name}.glb")
                self.mesh_gen.save_glb(verts, faces, normals, glb_path)
                layer_glb[tissue_name] = glb_path

                # Save OBJ
                obj_path = str(out / f"{scan_id}_{tissue_name}.obj")
                save_obj(verts, faces, normals, obj_path)
                layer_obj[tissue_name] = obj_path

                logger.info(f"Layer '{tissue_name}': {len(verts)} verts, {len(faces)} faces")

            except Exception as exc:
                logger.warning(f"Layer '{tissue_name}' extraction failed: {exc}")
                continue

        result = {
            "meshes": meshes,
            "layer_glb_paths": layer_glb,
            "layer_obj_paths": layer_obj,
            "details": details,
        }

        if "primary" in meshes:
            result["primary_glb"] = str(out / f"{scan_id}.glb")
            result["primary_obj"] = str(out / f"{scan_id}.obj")
            result["primary_stl"] = str(out / f"{scan_id}.stl")
            result["quality"] = meshes["primary"].quality

        return result

    # ===================================================================
    #  PHASE 3: Low-poly optimisation + validation + export
    # ===================================================================

    def _phase3_low_poly(
        self,
        meshes: dict[str, MeshResult],
        scan_id: str,
        output_dir: str,
        decimate_ratio: float = 0.5,
    ) -> dict:
        """
        Phase 3 (Mamdouh §5):
        a) Decimate primary mesh → low-poly
        b) Constrained Laplacian smoothing
        c) Validate mesh integrity (no self-intersections, no degenerates)
        d) Export low-poly OBJ + STL + GLB
        """
        out = Path(output_dir)

        primary = meshes.get("primary")
        if primary is None:
            return {"details": {"skipped": "no primary mesh"}}

        # ── 3a. Decimation ────────────────────────────────────
        lp_verts, lp_faces = decimate_mesh(
            primary.vertices, primary.faces,
            target_ratio=decimate_ratio,
        )

        # ── 3b. Constrained smoothing on decimated mesh ───────
        lp_verts, lp_faces, lp_normals = postprocess_mesh(
            lp_verts, lp_faces,
            smooth_iterations=5,  # lighter smoothing for low-poly
            smooth_lambda=0.3,
        )

        # ── 3c. Validate ─────────────────────────────────────
        quality = validate_mesh(lp_verts, lp_faces)

        # ── 3d. Export ───────────────────────────────────────
        result: dict = {"quality": quality, "details": {}}

        glb_path = str(out / f"{scan_id}_lowpoly.glb")
        self.mesh_gen.save_glb(lp_verts, lp_faces, lp_normals, glb_path)
        result["low_poly_glb"] = glb_path

        obj_path = str(out / f"{scan_id}_lowpoly.obj")
        save_obj(lp_verts, lp_faces, lp_normals, obj_path)
        result["low_poly_obj"] = obj_path

        stl_path = str(out / f"{scan_id}_lowpoly.stl")
        save_stl(lp_verts, lp_faces, lp_normals, stl_path)
        result["low_poly_stl"] = stl_path

        result["details"]["original_faces"] = len(primary.faces)
        result["details"]["low_poly_faces"] = len(lp_faces)
        result["details"]["reduction_pct"] = f"{(1 - len(lp_faces)/len(primary.faces))*100:.0f}%"

        logger.info(
            f"Low-poly: {len(primary.faces)} → {len(lp_faces)} faces "
            f"({result['details']['reduction_pct']} reduction)"
        )

        return result

    # ===================================================================
    #  MESH EXTRACTION HELPERS
    # ===================================================================

    def _extract_composite_mesh(
        self,
        volume: np.ndarray,
        voxel_spacing: np.ndarray,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract a composite mesh representing the whole body using
        multiple tissue-adaptive iso-levels, merged into one mesh.
        """
        vol = volume.copy()

        # Downsample for performance
        if max(vol.shape) > 256:
            zoom = [256 / s for s in vol.shape]
            vol = ndimage.zoom(vol, zoom, order=1)
            spacing = voxel_spacing / np.array(zoom)
        else:
            spacing = voxel_spacing.copy()

        # Apply mild Gaussian (gentler than previous σ=1.0)
        vol = ndimage.gaussian_filter(vol, sigma=0.5)

        # Try multiple iso-levels and pick the one with the best surface
        best_verts, best_faces, best_normals = None, None, None
        best_score = -1

        # Adaptive: try the 75th percentile of the body region
        body = vol > -400
        if body.any():
            percentiles = [50, 65, 75]
            body_vals = vol[body]
            for pct in percentiles:
                iso = float(np.percentile(body_vals, pct))
                try:
                    verts, faces, normals, _ = measure.marching_cubes(
                        vol, level=iso, step_size=settings.MARCHING_CUBES_STEP_SIZE,
                        allow_degenerate=False,
                    )
                    # Score: prefer meshes with more faces (more detail)
                    # but penalise extremely large meshes (noise)
                    score = len(faces) if len(faces) < 500000 else 500000 / len(faces) * 500000
                    if score > best_score:
                        best_verts, best_faces, best_normals = verts, faces, normals
                        best_score = score
                except ValueError:
                    continue

        if best_verts is None:
            # Last resort: auto-threshold
            threshold = float(np.percentile(vol, 70))
            try:
                best_verts, best_faces, best_normals, _ = measure.marching_cubes(
                    vol, level=threshold, step_size=2, allow_degenerate=False,
                )
            except ValueError:
                return None, None, None

        # Apply voxel spacing
        best_verts = best_verts * spacing

        return best_verts.astype(np.float32), best_faces.astype(np.int32), best_normals.astype(np.float32)

    def _extract_tissue_mesh(
        self,
        volume: np.ndarray,
        mask: np.ndarray,
        config: dict,
        voxel_spacing: np.ndarray,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract mesh for a specific tissue type using its segmentation mask
        and adaptive iso-level.
        """
        # Apply mask to volume
        tissue_vol = np.where(mask > 0.5, volume, config["hu_min"] - 100)

        # Downsample if large
        if max(tissue_vol.shape) > 192:
            zoom = [192 / s for s in tissue_vol.shape]
            tissue_vol = ndimage.zoom(tissue_vol, zoom, order=1)
            spacing = voxel_spacing / np.array(zoom)
        else:
            spacing = voxel_spacing.copy()

        # Gentle smoothing
        tissue_vol = ndimage.gaussian_filter(tissue_vol, sigma=0.8)

        # Extract surface at tissue-specific iso-level
        try:
            verts, faces, normals, _ = measure.marching_cubes(
                tissue_vol,
                level=config["iso_level"],
                step_size=settings.MARCHING_CUBES_STEP_SIZE,
                allow_degenerate=False,
            )
        except ValueError:
            # Auto-threshold fallback
            body = tissue_vol > (config["hu_min"] - 50)
            if body.sum() < 50:
                return None, None, None
            iso = float(np.percentile(tissue_vol[body], 50))
            try:
                verts, faces, normals, _ = measure.marching_cubes(
                    tissue_vol, level=iso, step_size=2, allow_degenerate=False,
                )
            except ValueError:
                return None, None, None

        # Apply spacing
        verts = verts * spacing

        return verts.astype(np.float32), faces.astype(np.int32), normals.astype(np.float32)

    # ===================================================================
    #  LEGACY FALLBACK
    # ===================================================================

    def _fallback(
        self,
        volume: np.ndarray,
        voxel_spacing: np.ndarray,
        scan_id: str,
        output_dir: str,
        result: PipelineResult,
    ) -> PipelineResult:
        """
        Fall back to the legacy marching-cubes-only pipeline.
        This ensures the user always gets a 3D model even if the
        new pipeline encounters an error.
        """
        logger.warning("Falling back to legacy reconstruction pipeline")
        result.pipeline_used = "legacy"

        try:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            vol = volume.astype(np.float32)

            # Clip and denoise
            vol = np.clip(vol, -1024, 3071)
            vol = ndimage.gaussian_filter(vol, sigma=0.5)

            # Downsample
            if max(vol.shape) > 256:
                zoom = [256 / s for s in vol.shape]
                vol = ndimage.zoom(vol, zoom, order=1)
                spacing = voxel_spacing / np.array(zoom)
            else:
                spacing = voxel_spacing.copy()

            vol = ndimage.gaussian_filter(vol, sigma=1.0)

            # Marching cubes with auto threshold
            try:
                iso = 300.0
                verts, faces, normals, _ = measure.marching_cubes(
                    vol, level=iso, step_size=2, allow_degenerate=False,
                )
            except ValueError:
                iso = float(np.percentile(vol, 75))
                verts, faces, normals, _ = measure.marching_cubes(
                    vol, level=iso, step_size=2, allow_degenerate=False,
                )

            verts = verts * spacing
            center = (verts.max(axis=0) + verts.min(axis=0)) / 2
            verts -= center
            max_ext = np.abs(verts).max()
            if max_ext > 0:
                verts = verts / max_ext * 100.0

            glb_path = str(out / f"{scan_id}.glb")
            self.mesh_gen.save_glb(verts, faces, normals, glb_path)
            result.primary_mesh_path = glb_path

            # Also try OBJ export in legacy mode
            try:
                obj_path = str(out / f"{scan_id}.obj")
                save_obj(verts, faces, normals, obj_path)
                result.obj_mesh_path = obj_path
            except Exception:
                pass

            result.success = True
            logger.info(f"Legacy fallback succeeded: {len(verts)} verts, {len(faces)} faces")

        except Exception as exc:
            logger.error(f"Legacy fallback also failed: {exc}")
            result.error = f"Both new and legacy pipelines failed: {exc}"
            result.success = False

        return result
