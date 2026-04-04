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
    validate_mesh,
)
from app.core.volume_processor import VolumeProcessor
from app.ai.layer_dissector import LayerDissector
from app.ai.anomaly_graph import create_anomaly_graph

# ---------------------------------------------------------------------------
#  Atlas configuration
# ---------------------------------------------------------------------------

ATLAS_PATH = Path(settings.DATA_DIR) / "atlas_chest_128.npz"

@dataclass
class AtlasData:
    """Loaded anatomical atlas."""
    labels: np.ndarray
    probabilities: np.ndarray
    volume_hu: np.ndarray
    metadata: dict = field(default_factory=dict)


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
    layer_mesh_paths: dict[str, str] = field(default_factory=dict)
    # Phase 3 outputs
    low_poly_mesh_path: Optional[str] = None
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
        self.layer_dissector = LayerDissector()
        self._atlas: Optional[AtlasData] = None
        self._anomaly_graph = None # Lazy load

    def _load_atlas(self) -> AtlasData:
        """Lazy load the anatomical atlas."""
        if self._atlas is not None:
            return self._atlas
        
        if not ATLAS_PATH.exists():
            logger.warning(f"Atlas not found at {ATLAS_PATH}. Generating on the fly...")
            from app.atlas.generate_atlas import generate_atlas
            atlas_dict = generate_atlas(size=128)
            self._atlas = AtlasData(
                labels=atlas_dict["labels"],
                probabilities=atlas_dict["probabilities"],
                volume_hu=atlas_dict["volume_hu"],
                metadata=atlas_dict["metadata"]
            )
        else:
            data = np.load(ATLAS_PATH, allow_pickle=True)
            self._atlas = AtlasData(
                labels=data["labels"],
                probabilities=data["probabilities"],
                volume_hu=data["volume_hu"]
            )
        return self._atlas

    # ===================================================================
    #  SYNTHETIC DATA GENERATION
    # ===================================================================

    def generate_synthetic_volume(
        self, 
        shape: tuple[int, int, int], 
        tissue_type: str = "chest",
        voxel_spacing: np.ndarray = np.array([1.0, 1.0, 1.0])
    ) -> tuple[np.ndarray, dict[str, dict]]:
        """
        Generate a synthetic 3D medical volume using the layer dissector.
        Useful for testing, demonstration, or synthetic data generation.

        Args:
            shape: (D, H, W) volume dimensions
            tissue_type: Type of anatomy to generate ('chest', 'head', 'abdomen')
            voxel_spacing: Voxel spacing in mm [z, y, x]

        Returns:
            tuple: (synthetic_volume, layer_decomposition)
        """
        logger.info(f"Generating synthetic {tissue_type} volume with shape {shape}")
        
        # Generate synthetic layer decomposition (this creates and decomposes a synthetic volume)
        layer_data = self.layer_dissector.decompose_without_images(shape, tissue_type, "ct_chest")
        
        # Create synthetic volume from layer data using predefined HU values
        volume = np.zeros(shape, dtype=np.float32)
        
        # Map layer data back to HU values based on tissue type
        tissue_hu_map = {
            "air": -1000,
            "lung": -700,
            "fat": -50,
            "soft_tissue": 40,
            "blood_muscle": 45,
            "bone": 800,
            "contrast": 3000,
            "hyperdense": 5000,
        }
        
        for layer_name, layer_info in layer_data.items():
            mask = layer_info["mask"]
            hu_value = tissue_hu_map.get(layer_name, 0)
            volume[mask > 0.5] = hu_value
        
        logger.info(f"Synthetic volume generated: HU range [{volume.min():.1f}, {volume.max():.1f}]")
        
        return volume, layer_data

    def run_synthetic_pipeline(
        self,
        shape: tuple[int, int, int],
        tissue_type: str,
        scan_id: str,
        output_dir: str,
        voxel_spacing: np.ndarray = np.array([1.0, 1.0, 1.0]),
        decimate_ratio: float = 0.5,
        smooth_iterations: int = 10,
    ) -> PipelineResult:
        """
        Generate synthetic volume and run the full 3-phase pipeline.
        Useful for testing, demonstration, or synthetic data generation.

        Args:
            shape: (D, H, W) volume dimensions
            tissue_type: Type of anatomy to generate ('chest', 'head', 'abdomen')
            scan_id: unique identifier for file naming
            output_dir: base directory for mesh outputs
            voxel_spacing: Voxel spacing in mm [z, y, x]
            decimate_ratio: fraction of faces to keep for low-poly (0.5 = 50%)
            smooth_iterations: number of Taubin smoothing passes

        Returns:
            PipelineResult with synthetic volume processing results
        """
        logger.info(f"Running synthetic pipeline for {tissue_type} with shape {shape}")
        
        # Generate synthetic volume
        volume, layer_data = self.generate_synthetic_volume(shape, tissue_type, voxel_spacing)
        
        # Run the full pipeline
        result = self.run(
            volume=volume,
            voxel_spacing=voxel_spacing,
            scan_id=scan_id,
            output_dir=output_dir,
            decimate_ratio=decimate_ratio,
            smooth_iterations=smooth_iterations,
            use_synthetic=False,  # Already generated
        )
        
        # Add synthetic layer data to result
        if result.data_quality is None:
            result.data_quality = {}
        result.data_quality["synthetic_layers"] = layer_data
        
        return result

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
        use_synthetic: bool = False,
        synthetic_shape: Optional[tuple[int, int, int]] = None,
        synthetic_tissue_type: str = "chest",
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
            use_synthetic: if True, generate synthetic volume instead of using provided volume
            synthetic_shape: shape for synthetic volume generation (D, H, W)
            synthetic_tissue_type: tissue type for synthetic generation ('chest', 'head', 'abdomen')
        """
        result = PipelineResult(success=False, pipeline_used="new")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Generate synthetic volume if requested
        if use_synthetic:
            if synthetic_shape is None:
                synthetic_shape = (64, 128, 128)  # Default shape
            volume, layer_data = self.generate_synthetic_volume(
                synthetic_shape, synthetic_tissue_type, voxel_spacing
            )
            logger.info(f"Using synthetic {synthetic_tissue_type} volume for processing")

        volume = volume.astype(np.float32, copy=False)
        if volume.ndim != 3:
            result.error = f"Expected 3D volume, got shape {volume.shape}"
            return self._fallback(volume, voxel_spacing, scan_id, output_dir, result)

        # ── 2D to 3D Lifting (Expansion) ───────────────────────
        if volume.shape[0] == 1:
            logger.info("Single slice detected. Performing Atlas-guided 2D-to-3D expansion.")
            volume = self._expand_2d_to_3d(volume[0], voxel_spacing)
            # Update spacing for the expanded volume
            voxel_spacing[0] = 1.0 # default thickness for atlas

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
            result.layer_mesh_paths = phase2.get("layer_glb_paths", {})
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
            result.low_poly_quality = phase3.get("quality")
            logger.info(f"Phase 3 completed in {dt:.1f}s")
        except Exception as exc:
            logger.error(f"Phase 3 failed: {exc}")
            result.phases.append(PhaseResult(phase=3, success=False, error=str(exc)))
            # Phase 3 failure is non-fatal — we still have the full-res mesh
            logger.warning("Phase 3 failed but full-res mesh is available")

        result.success = True
        
        # ── Volumetric Export ─────────────────────────────────
        vol_data = self._save_volumetric_data(processed_volume, result.segmentation_masks, scan_id, output_dir)
        result.details["density_path"] = vol_data["density_path"]
        result.details["label_path"] = vol_data["label_path"]

        total = sum(p.duration_sec for p in result.phases)
        logger.info(f"Pipeline core complete: {total:.1f}s")

        # ── Phase 4: Anomaly Detection (AI) ───────────────────
        try:
            t0 = time.perf_counter()
            findings = self._phase4_detect_anomalies(processed_volume, result.segmentation_masks, scan_id, output_dir)
            dt = time.perf_counter() - t0
            result.phases.append(PhaseResult(phase=4, success=True, duration_sec=dt))
            result.data_quality["findings"] = findings
            logger.info(f"Phase 4 (Anomaly Detection) completed in {dt:.1f}s")
        except Exception as exc:
            logger.error(f"Phase 4 failed: {exc}")
            result.phases.append(PhaseResult(phase=4, success=False, error=str(exc)))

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
        logger.info("Phase 2: Extracting primary mesh...")
        primary_start = time.perf_counter()
        primary_verts, primary_faces, primary_normals = self._extract_composite_mesh(
            volume, voxel_spacing,
        )
        logger.info(f"Primary mesh extraction: {time.perf_counter() - primary_start:.2f}s")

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

            details["primary_quality"] = quality

        # ── Extract per-tissue layer meshes ─────────────────────
        # Limit to high-priority tissues to improve performance
        priority_tissues = ["bone", "soft_tissue", "lung_fat"]  # Skip vessel and air for speed
        logger.info(f"Phase 2: Extracting {len(priority_tissues)} tissue layers...")
        layer_start = time.perf_counter()
        for tissue_name in priority_tissues:
            config = TISSUE_CONFIGS[tissue_name]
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
                    smooth_iterations=max(2, smooth_iterations // 3),  # Reduce smoothing for speed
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

                logger.info(f"Layer '{tissue_name}': {len(verts)} verts, {len(faces)} faces")

            except Exception as exc:
                logger.warning(f"Layer '{tissue_name}' extraction failed: {exc}")
                continue

        logger.info(f"Tissue layer extraction: {time.perf_counter() - layer_start:.2f}s")

        result = {
            "meshes": meshes,
            "layer_glb_paths": layer_glb,
            "details": details,
        }

        if "primary" in meshes:
            result["primary_glb"] = str(out / f"{scan_id}.glb")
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

        # Adaptive: try fewer iso-levels for speed (just 75th percentile)
        body = vol > -400
        if body.any():
            percentiles = [75]  # Reduced from [50, 65, 75] for speed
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

    def _phase4_detect_anomalies(
        self,
        volume: np.ndarray,
        seg_masks: dict[str, np.ndarray],
        scan_id: str,
        output_dir: str
    ) -> dict:
        """
        Phase 4: Run the AnomalyGraph (GAAT) to detect diseases.
        """
        if self._anomaly_graph is None:
            self._anomaly_graph = create_anomaly_graph().to("cpu").eval()
        
        # Prepare inputs: volume normalized to [0, 1]
        vol_min, vol_max = volume.min(), volume.max()
        vol_norm = (volume - vol_min) / (vol_max - vol_min + 1e-8)
        
        # Rescale to 128^3 for the model if needed
        if vol_norm.shape != (128, 128, 128):
            from scipy.ndimage import zoom
            z = [128/s for s in vol_norm.shape]
            vol_model = zoom(vol_norm, z, order=1)
        else:
            vol_model = vol_norm
            
        vol_tensor = torch.from_numpy(vol_model).float().unsqueeze(0).unsqueeze(0) # (1, 1, 128, 128, 128)
        
        with torch.no_grad():
            out = self._anomaly_graph(vol_tensor)
            
        # Extract findings
        probs = out["disease_probs"][0].cpu().numpy()
        labels = out["disease_labels"]
        
        active_findings = []
        for i, prob in enumerate(probs):
            if prob > 0.4: # Threshold for detection
                active_findings.append({
                    "label": labels[i],
                    "confidence": float(prob),
                    "severity": "mild" if prob < 0.6 else ("moderate" if prob < 0.8 else "severe")
                })
        
        # Save anomaly map
        anomaly_map = out["anomaly_map_3d"][0].cpu().numpy()
        map_path = Path(output_dir) / f"{scan_id}_anomaly_map.npy"
        np.save(map_path, anomaly_map)
        
        return {
            "active_findings": active_findings,
            "anomaly_map_path": str(map_path)
        }

    # ===================================================================
    #  LEGACY FALLBACK
    # ===================================================================

    def _fallback(self, volume: np.ndarray, voxel_spacing: np.ndarray, scan_id: str, output_dir: str, result: PipelineResult) -> PipelineResult:
        logger.warning("Falling back to legacy reconstruction pipeline")
        result.pipeline_used = "legacy"
        try:
            out, vol = Path(output_dir), np.clip(volume.astype(np.float32), -1024, 3071)
            vol = ndimage.gaussian_filter(vol, sigma=0.5)
            if max(vol.shape) > 256:
                z = [256/s for s in vol.shape]
                vol, spacing = ndimage.zoom(vol, z, order=1), voxel_spacing/np.array(z)
            else: spacing = voxel_spacing.copy()
            vol = ndimage.gaussian_filter(vol, sigma=1.0)
            try: v, f, n, _ = measure.marching_cubes(vol, level=300.0, step_size=2, allow_degenerate=False)
            except ValueError: v, f, n, _ = measure.marching_cubes(vol, level=float(np.percentile(vol, 75)), step_size=2, allow_degenerate=False)
            v = v * spacing
            v, f, n = postprocess_mesh((v - (v.max(axis=0)+v.min(axis=0))/2)*(100.0/np.abs(v-(v.max(axis=0)+v.min(axis=0))/2).max()), f, n)
            glb_p = str(out / f"{scan_id}.glb")
            self.mesh_gen.save_glb(v, f, n, glb_p)
            result.primary_mesh_path, result.success = glb_p, True
        except Exception as e:
            logger.error(f"Fallback failed: {e}")
            result.error, result.success = str(e), False
        return result

    def _save_volumetric_data(self, volume: np.ndarray, masks: dict, scan_id: str, output_dir: str) -> dict:
        out = Path(output_dir)
        vp, lp = out / f"{scan_id}_density.npy", out / f"{scan_id}_labels.npy"
        np.save(vp, volume.astype(np.float32))
        lbls = np.zeros(volume.shape, dtype=np.uint8)
        for t, v in {"skin": 1, "muscle": 2, "bone": 3, "lung_fat": 5}.items():
            if t in masks: lbls[masks[t] > 0.5] = v
        np.save(lp, lbls)
        return {"density_path": str(vp), "label_path": str(lp)}

    def _expand_2d_to_3d(self, s2d: np.ndarray, vs: np.ndarray) -> np.ndarray:
        atl = self._load_atlas()
        av, ts = atl.volume_hu, (128, s2d.shape[0], s2d.shape[1])
        ra = ndimage.zoom(av, (ts[0]/av.shape[0], ts[1]/av.shape[1], ts[2]/av.shape[2]), order=1)
        ex, mz = np.zeros(ts, dtype=np.float32), ts[0] // 2
        for z in range(ts[0]):
            w = np.exp(-0.5 * ((z - mz) / 25.0)**2)
            ex[z] = ra[z] * 0.4 + s2d * 0.6 * w
        return ex
