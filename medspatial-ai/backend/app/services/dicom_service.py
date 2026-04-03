"""
MedSpatial AI — DICOM Service (Hardened)
Parses DICOM files, extracts metadata, and constructs 3D numpy volumes.

Improvements over original:
  - Compressed transfer syntax support (JPEG2000, JPEG-LS, RLE)
  - Multi-strategy slice sorting with fallback chain
  - Per-file error tracking & diagnostics
  - Mismatched slice dimension handling
  - Enhanced multi-frame DICOM support
  - Anatomically-aware pseudo-volume for single X-rays (via DepthLifter)
"""

import os
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pydicom
from loguru import logger


# Ensure compressed DICOM handlers are registered
try:
    import pylibjpeg  # noqa: F401 — registers JPEG handlers
except ImportError:
    logger.debug("pylibjpeg not available — compressed DICOMs may fail")

try:
    import pylibjpeg_openjpeg  # noqa: F401 — JPEG2000
except ImportError:
    logger.debug("pylibjpeg-openjpeg not available — JPEG2000 DICOMs may fail")


class DicomDiagnostic:
    """Tracks per-file success/failure during DICOM loading."""

    def __init__(self) -> None:
        self.total_files: int = 0
        self.loaded_files: int = 0
        self.skipped_files: list[dict[str, str]] = []
        self.warnings: list[str] = []
        self.sort_strategy: str = "unknown"

    def skip(self, filename: str, reason: str) -> None:
        self.skipped_files.append({"file": filename, "reason": reason})

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def to_dict(self) -> dict:
        return {
            "total_files": self.total_files,
            "loaded_files": self.loaded_files,
            "skipped_files": self.skipped_files,
            "warnings": self.warnings,
            "sort_strategy": self.sort_strategy,
            "success_rate": f"{self.loaded_files}/{self.total_files}" if self.total_files else "0/0",
        }


class DicomService:
    """Handles DICOM file parsing, metadata extraction, and volume assembly."""

    def extract_metadata(self, file_paths: list[Path]) -> dict[str, Any]:
        """Extract representative metadata from a set of DICOM files."""
        if not file_paths:
            return {}

        # Read the first file for series-level metadata
        ds = pydicom.dcmread(str(file_paths[0]), stop_before_pixels=True)

        metadata: dict[str, Any] = {
            "patient_id": str(getattr(ds, "PatientID", "")),
            "patient_name": str(getattr(ds, "PatientName", "")),
            "study_description": str(getattr(ds, "StudyDescription", "")),
            "series_description": str(getattr(ds, "SeriesDescription", "")),
            "modality": str(getattr(ds, "Modality", "")),
            "body_part": str(getattr(ds, "BodyPartExamined", "")),
            "study_date": str(getattr(ds, "StudyDate", "")),
            "institution": str(getattr(ds, "InstitutionName", "")),
            "manufacturer": str(getattr(ds, "Manufacturer", "")),
            "rows": int(getattr(ds, "Rows", 0)),
            "columns": int(getattr(ds, "Columns", 0)),
        }

        # Pixel spacing
        pixel_spacing = getattr(ds, "PixelSpacing", None)
        if pixel_spacing:
            metadata["pixel_spacing_x"] = float(pixel_spacing[0])
            metadata["pixel_spacing_y"] = float(pixel_spacing[1])

        # Slice thickness
        metadata["slice_thickness"] = float(getattr(ds, "SliceThickness", 1.0))

        # Window center/width for display — handle multi-valued
        wc = getattr(ds, "WindowCenter", 0)
        ww = getattr(ds, "WindowWidth", 1000)
        metadata["window_center"] = float(wc[0]) if isinstance(wc, (list, pydicom.multival.MultiValue)) else float(wc)
        metadata["window_width"] = float(ww[0]) if isinstance(ww, (list, pydicom.multival.MultiValue)) else float(ww)

        # Bits stored
        metadata["bits_stored"] = int(getattr(ds, "BitsStored", 16))

        # Transfer syntax (for diagnostics)
        metadata["transfer_syntax"] = str(getattr(ds.file_meta, "TransferSyntaxUID", "unknown")) if hasattr(ds, "file_meta") else "unknown"

        logger.info(f"Extracted metadata: modality={metadata['modality']}, body_part={metadata['body_part']}")
        return metadata

    def load_dicom_series(
        self, directory: str
    ) -> tuple[np.ndarray, np.ndarray, DicomDiagnostic]:
        """
        Load all DICOM files from a directory, sort by slice position,
        and assemble into a 3D numpy volume.

        Returns:
            volume: 3D numpy array in Hounsfield Units (HU)
            voxel_spacing: array [z_spacing, y_spacing, x_spacing]
            diagnostics: per-file load results
        """
        diag = DicomDiagnostic()
        dicom_files: list[tuple[pydicom.Dataset, str]] = []
        dir_path = Path(directory)

        # ── Scan directory for DICOM files ─────────────────────
        all_files = sorted(os.listdir(directory))
        diag.total_files = len(all_files)

        for fname in all_files:
            fpath = dir_path / fname
            if not fpath.is_file():
                continue

            try:
                ds = pydicom.dcmread(str(fpath), force=True)

                # Verify it has pixel data
                if not hasattr(ds, "pixel_array"):
                    # Try to decompress for compressed syntaxes
                    try:
                        ds.decompress()
                    except Exception:
                        pass

                if not hasattr(ds, "pixel_array"):
                    diag.skip(fname, "No pixel data found")
                    continue

                # Attempt to read pixel_array to verify it works
                _ = ds.pixel_array

                dicom_files.append((ds, fname))
                diag.loaded_files += 1

            except Exception as exc:
                diag.skip(fname, f"Read error: {type(exc).__name__}: {exc}")
                continue

        if not dicom_files:
            diag.warn("No valid DICOM files found in directory")
            raise ValueError(
                f"No valid DICOM files in {directory}. "
                f"Diagnostics: {diag.to_dict()}"
            )

        # ── Multi-strategy slice sorting ───────────────────────
        datasets = [ds for ds, _ in dicom_files]
        filenames = [fn for _, fn in dicom_files]
        datasets, filenames, diag.sort_strategy = self._sort_slices(datasets, filenames)

        # ── Extract voxel spacing ──────────────────────────────
        first = datasets[0]
        pixel_spacing = getattr(first, "PixelSpacing", [1.0, 1.0])
        slice_thickness = float(getattr(first, "SliceThickness", 1.0))

        # Compute actual z-spacing from positions if available
        if len(datasets) > 1 and hasattr(datasets[0], "ImagePositionPatient"):
            try:
                z0 = float(datasets[0].ImagePositionPatient[2])
                z1 = float(datasets[1].ImagePositionPatient[2])
                z_spacing = abs(z1 - z0)
                if z_spacing > 0:
                    slice_thickness = z_spacing
            except (IndexError, TypeError, ValueError):
                pass

        voxel_spacing = np.array([
            slice_thickness,
            float(pixel_spacing[0]),
            float(pixel_spacing[1]),
        ])

        # ── Build 3D volume ────────────────────────────────────
        # Handle mismatched slice dimensions by resampling to modal size
        modal_shape = self._get_modal_shape(datasets)
        slices: list[np.ndarray] = []

        for ds in datasets:
            try:
                pixel_array = ds.pixel_array

                # Apply modality LUT (rescale slope/intercept → HU)
                slope = float(getattr(ds, "RescaleSlope", 1.0))
                intercept = float(getattr(ds, "RescaleIntercept", 0.0))

                # Handle photometric interpretation
                photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))

                if pixel_array.ndim == 2:
                    hu_slice = pixel_array.astype(np.float32) * slope + intercept
                    if photometric == "MONOCHROME1":
                        hu_slice = hu_slice.max() - hu_slice  # Invert

                    # Resize if dimensions don't match modal
                    if hu_slice.shape != modal_shape:
                        hu_slice = self._resize_slice(hu_slice, modal_shape)
                    slices.append(hu_slice)

                elif pixel_array.ndim == 3:
                    # Multi-frame DICOM — can be (frames, H, W) or (H, W, channels)
                    if pixel_array.shape[2] <= 4:
                        # (H, W, channels) — convert to grayscale
                        gray = pixel_array.mean(axis=2).astype(np.float32) * slope + intercept
                        if gray.shape != modal_shape:
                            gray = self._resize_slice(gray, modal_shape)
                        slices.append(gray)
                    else:
                        # (frames, H, W) — multi-frame
                        for frame in pixel_array:
                            hu_frame = frame.astype(np.float32) * slope + intercept
                            if photometric == "MONOCHROME1":
                                hu_frame = hu_frame.max() - hu_frame
                            if hu_frame.shape != modal_shape:
                                hu_frame = self._resize_slice(hu_frame, modal_shape)
                            slices.append(hu_frame)

                elif pixel_array.ndim == 4:
                    # Enhanced multi-frame: (frames, H, W, channels) or similar
                    for fi in range(pixel_array.shape[0]):
                        frame = pixel_array[fi]
                        if frame.ndim == 3 and frame.shape[2] <= 4:
                            frame = frame.mean(axis=2)
                        hu_frame = frame.astype(np.float32) * slope + intercept
                        if hu_frame.shape != modal_shape:
                            hu_frame = self._resize_slice(hu_frame, modal_shape)
                        slices.append(hu_frame)

                else:
                    diag.warn(f"Unsupported pixel array dims {pixel_array.shape}")

            except Exception as exc:
                diag.warn(f"Frame extraction error: {exc}")
                continue

        if not slices:
            raise ValueError(f"No image frames extracted. Diagnostics: {diag.to_dict()}")

        volume = np.stack(slices, axis=0).astype(np.float32)

        if volume.ndim != 3:
            raise ValueError(f"Expected 3D volume but got shape {volume.shape}")

        logger.info(
            f"Built volume: shape={volume.shape}, spacing={voxel_spacing}, "
            f"loaded={diag.loaded_files}/{diag.total_files}, sort={diag.sort_strategy}"
        )
        return volume, voxel_spacing, diag

    def load_single_image(self, file_path: str) -> tuple[np.ndarray, dict, DicomDiagnostic]:
        """
        Load a single DICOM image (e.g., X-ray) and return as pseudo-3D volume.

        Uses DepthLifter module for anatomically-aware depth synthesis.
        Falls back to gradient-based depth if DepthLifter is unavailable.
        """
        diag = DicomDiagnostic()
        diag.total_files = 1

        ds = pydicom.dcmread(file_path, force=True)

        try:
            pixel_array = ds.pixel_array.astype(np.float32)
        except Exception as exc:
            try:
                ds.decompress()
                pixel_array = ds.pixel_array.astype(np.float32)
            except Exception:
                diag.skip(str(file_path), f"Cannot read pixel data: {exc}")
                raise ValueError(f"Cannot read DICOM pixel data: {exc}")

        diag.loaded_files = 1

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        image_hu = pixel_array * slope + intercept

        # Handle photometric
        photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
        if photometric == "MONOCHROME1":
            image_hu = image_hu.max() - image_hu

        metadata = self.extract_metadata([Path(file_path)])

        # For X-rays, create a pseudo-volume
        if len(image_hu.shape) == 2:
            pseudo_volume = self._create_pseudo_volume(image_hu)
            return pseudo_volume, metadata, diag

        return image_hu, metadata, diag

    # ── Private helpers ────────────────────────────────────────

    def _sort_slices(
        self,
        datasets: list[pydicom.Dataset],
        filenames: list[str],
    ) -> tuple[list[pydicom.Dataset], list[str], str]:
        """
        Multi-strategy slice sorting with fallback chain:
        1. ImagePositionPatient[2] (z-coordinate)
        2. SliceLocation
        3. InstanceNumber
        4. ContentTime
        5. Natural filename sort
        """
        strategies = [
            ("ImagePositionPatient_z", lambda ds: float(ds.ImagePositionPatient[2])),
            ("SliceLocation", lambda ds: float(ds.SliceLocation)),
            ("InstanceNumber", lambda ds: int(ds.InstanceNumber)),
            ("ContentTime", lambda ds: float(ds.ContentTime)),
        ]

        for name, key_fn in strategies:
            try:
                # Test that all datasets have the attribute
                keys = [key_fn(ds) for ds in datasets]
                order = np.argsort(keys)
                sorted_ds = [datasets[i] for i in order]
                sorted_fn = [filenames[i] for i in order]
                logger.info(f"Sorted {len(datasets)} slices by {name}")
                return sorted_ds, sorted_fn, name
            except (AttributeError, TypeError, ValueError, IndexError):
                continue

        # Fallback: natural filename sort
        def natural_key(s: str):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

        pairs = list(zip(filenames, datasets))
        pairs.sort(key=lambda p: natural_key(p[0]))
        sorted_fn = [p[0] for p in pairs]
        sorted_ds = [p[1] for p in pairs]

        logger.info(f"Sorted {len(datasets)} slices by filename (natural sort)")
        return sorted_ds, sorted_fn, "filename_natural"

    def _get_modal_shape(self, datasets: list[pydicom.Dataset]) -> tuple[int, int]:
        """Get the most common (rows, cols) shape among datasets."""
        shapes: dict[tuple[int, int], int] = {}
        for ds in datasets:
            try:
                r = int(ds.Rows)
                c = int(ds.Columns)
                shapes[(r, c)] = shapes.get((r, c), 0) + 1
            except (AttributeError, TypeError):
                pass

        if shapes:
            modal = max(shapes, key=shapes.get)
            if len(shapes) > 1:
                logger.warning(
                    f"Mismatched slice dimensions: {shapes}. Using modal {modal}"
                )
            return modal

        # Fallback: just use the first dataset's shape
        return (int(datasets[0].Rows), int(datasets[0].Columns))

    def _resize_slice(
        self, slice_2d: np.ndarray, target_shape: tuple[int, int]
    ) -> np.ndarray:
        """Resize a 2D slice to target shape using scipy zoom."""
        from scipy import ndimage as ndi

        if slice_2d.shape == target_shape:
            return slice_2d
        zoom_y = target_shape[0] / slice_2d.shape[0]
        zoom_x = target_shape[1] / slice_2d.shape[1]
        return ndi.zoom(slice_2d, (zoom_y, zoom_x), order=1).astype(np.float32)

    def _create_pseudo_volume(self, image_2d: np.ndarray, depth: int = 64) -> np.ndarray:
        """
        Create pseudo-3D volume from a single 2D X-ray.

        Attempts to use the DepthLifter neural network for anatomically-aware
        depth estimation. Falls back to gradient-based depth synthesis.
        """
        # Try DepthLifter first
        try:
            import torch
            from app.ai.depth_lifter import create_depth_lifter

            lifter = create_depth_lifter(out_depth=depth)
            lifter.eval()

            # Normalize image to [0, 1]
            img_min, img_max = image_2d.min(), image_2d.max()
            if img_max - img_min > 1e-8:
                img_norm = (image_2d - img_min) / (img_max - img_min)
            else:
                img_norm = np.zeros_like(image_2d)

            # Resize for model if too large
            from scipy import ndimage as ndi
            h, w = img_norm.shape
            max_dim = 256
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                img_small = ndi.zoom(img_norm, scale, order=1)
            else:
                img_small = img_norm

            tensor = torch.from_numpy(img_small).float().unsqueeze(0).unsqueeze(0)

            with torch.no_grad():
                volume_tensor = lifter.lift_to_hu(tensor)

            pseudo_vol = volume_tensor.cpu().numpy()[0, 0]  # (D, H', W')

            # Resize back to original spatial dims
            if pseudo_vol.shape[1:] != (h, w):
                zoom_factors = [1.0, h / pseudo_vol.shape[1], w / pseudo_vol.shape[2]]
                pseudo_vol = ndi.zoom(pseudo_vol, zoom_factors, order=1)

            logger.info(f"DepthLifter pseudo-volume: {pseudo_vol.shape}")
            return pseudo_vol.astype(np.float32)

        except Exception as exc:
            logger.warning(f"DepthLifter unavailable ({exc}), using gradient-based depth")

        # Fallback: gradient-based depth synthesis
        # More sophisticated than simple exponential attenuation
        pseudo_volume = np.zeros((depth, image_2d.shape[0], image_2d.shape[1]), dtype=np.float32)

        # Normalize to [0, 1]
        img_min, img_max = image_2d.min(), image_2d.max()
        if img_max - img_min > 1e-8:
            img_norm = (image_2d - img_min) / (img_max - img_min)
        else:
            img_norm = np.zeros_like(image_2d)

        # Create depth profile based on image intensity gradients
        # Edges (high gradient) get more depth variation
        from scipy import ndimage as ndi
        gradient_mag = ndi.gaussian_gradient_magnitude(img_norm, sigma=2.0)
        gradient_norm = gradient_mag / (gradient_mag.max() + 1e-8)

        for i in range(depth):
            # Gaussian depth profile centered at depth/2
            z_norm = (i - depth / 2) / (depth / 4)
            depth_weight = np.exp(-0.5 * z_norm ** 2)

            # Structure-aware: dense structures (high intensity) get more depth spread
            # while air/low-density gets compressed depth range
            structure_weight = img_norm * 0.7 + gradient_norm * 0.3
            attenuation = depth_weight * (0.3 + 0.7 * structure_weight)

            pseudo_volume[i] = image_2d * attenuation

        logger.info(f"Gradient-based pseudo-volume: {pseudo_volume.shape}")
        return pseudo_volume
