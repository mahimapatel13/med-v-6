"""
MedSpatial AI — Reconstruction Service (Refactored)
Orchestrates 3D volume reconstruction using the new 3-phase pipeline
with automatic fallback to legacy marching-cubes-only approach.
"""

import base64
import io
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image
from scipy import ndimage

from app.config import settings
from app.core.mesh_generator import MeshGenerator
from app.core.transformation_pipeline import TransformationPipeline, PipelineResult
from app.core.volume_processor import VolumeProcessor
from app.schemas import SliceResponse
from app.services.dicom_service import DicomService, DicomDiagnostic


class ReconstructionService:
    """Orchestrates 3D volume reconstruction from DICOM series."""

    def __init__(self):
        self.dicom_svc = DicomService()
        self.volume_proc = VolumeProcessor()
        self.mesh_gen = MeshGenerator()
        self.pipeline = TransformationPipeline()

    def build_volume(self, upload_dir: str) -> tuple[np.ndarray, np.ndarray, DicomDiagnostic]:
        """
        Load DICOM files from upload directory and construct a 3D HU volume.

        Returns:
            volume: 3D numpy array (z, y, x) in Hounsfield units
            voxel_spacing: array [z, y, x] spacing in mm
            diagnostics: per-file load diagnostics
        """
        volume, voxel_spacing, diag = self.dicom_svc.load_dicom_series(upload_dir)

        # Enforce 3D volume format
        if volume.ndim == 4 and volume.shape[0] == 1:
            volume = volume[0]

        if volume.ndim != 3:
            raise ValueError(f"Expected a 3D volume, got shape {volume.shape}")

        volume = volume.astype(np.float32, copy=False)

        logger.info(
            f"Volume built: {volume.shape}, range [{volume.min():.0f}, {volume.max():.0f}] HU, "
            f"loaded {diag.loaded_files}/{diag.total_files} files"
        )
        return volume, voxel_spacing, diag

    def save_volume(self, volume: np.ndarray, path: str) -> None:
        """Save volume as compressed numpy file."""
        np.save(path, volume)
        logger.info(f"Volume saved to {path}")

    def run_pipeline(
        self,
        volume: np.ndarray,
        voxel_spacing: np.ndarray,
        scan_id: str,
        output_dir: str,
        decimate_ratio: float = 0.5,
        smooth_iterations: int = 10,
    ) -> PipelineResult:
        """
        Run the full 3-phase transformation pipeline with automatic failsafe.

        This replaces the old generate_mesh() + generate_layer_meshes() flow.
        """
        return self.pipeline.run(
            volume=volume,
            voxel_spacing=voxel_spacing,
            scan_id=scan_id,
            output_dir=output_dir,
            decimate_ratio=decimate_ratio,
            smooth_iterations=smooth_iterations,
        )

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
        """
        return self.pipeline.run_synthetic_pipeline(
            shape=shape,
            tissue_type=tissue_type,
            scan_id=scan_id,
            output_dir=output_dir,
            voxel_spacing=voxel_spacing,
            decimate_ratio=decimate_ratio,
            smooth_iterations=smooth_iterations,
        )

    def extract_slice(self, volume_path: str, axis: str, index: int) -> SliceResponse:
        """
        Extract a 2D slice from the volume and return as base64-encoded PNG.
        """
        volume = np.load(volume_path)

        axis_map = {"axial": 0, "coronal": 1, "sagittal": 2}
        axis_idx = axis_map.get(axis, 0)
        total_slices = volume.shape[axis_idx]

        index = max(0, min(index, total_slices - 1))

        if axis_idx == 0:
            slice_2d = volume[index, :, :]
        elif axis_idx == 1:
            slice_2d = volume[:, index, :]
        else:
            slice_2d = volume[:, :, index]

        # Apply windowing for display
        window_center = 40.0
        window_width = 400.0
        img = self.volume_proc.apply_window(slice_2d, window_center, window_width)

        # Convert to 8-bit image
        img_normalized = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
        pil_image = Image.fromarray(img_normalized, mode="L")

        # Encode as PNG base64
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return SliceResponse(
            image_data=img_base64,
            axis=axis,
            index=index,
            total_slices=total_slices,
            window_center=window_center,
            window_width=window_width,
        )
