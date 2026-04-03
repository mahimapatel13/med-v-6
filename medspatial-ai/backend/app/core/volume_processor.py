"""
MedSpatial AI — Volume Processor (Extended)
Windowing, normalization, preprocessing, segmentation, and ROI utilities
for 3D HU volumes.

Extended with methods from Mamdouh et al. (WSEAS 2020):
  - Bilateral filtering (edge-preserving denoising)
  - Multi-level OTSU segmentation
  - Watershed segmentation
  - ROI extraction, component trimming, hole filling
"""

import numpy as np
from scipy import ndimage
from loguru import logger
from typing import Optional


class VolumeProcessor:
    """Utilities for processing 3D medical image volumes in Hounsfield Units."""

    # Standard CT window presets (center, width)
    WINDOW_PRESETS = {
        "lung": (-600, 1500),
        "mediastinum": (40, 400),
        "bone": (400, 1800),
        "brain": (40, 80),
        "soft_tissue": (50, 350),
        "liver": (60, 150),
        "abdomen": (60, 400),
    }

    # ── Original methods (unchanged) ──────────────────────────

    def apply_window(
        self,
        data: np.ndarray,
        window_center: float = 40.0,
        window_width: float = 400.0,
    ) -> np.ndarray:
        """
        Apply CT windowing to convert HU values to display values.

        Args:
            data: numpy array in HU
            window_center: center of the display window
            window_width: width of the display window

        Returns:
            Windowed array in [0, 1] range
        """
        lower = window_center - window_width / 2
        upper = window_center + window_width / 2
        windowed = np.clip(data, lower, upper)
        windowed = (windowed - lower) / (upper - lower)
        return windowed

    def apply_preset(self, data: np.ndarray, preset_name: str) -> np.ndarray:
        """Apply a named window preset."""
        if preset_name not in self.WINDOW_PRESETS:
            raise ValueError(f"Unknown preset '{preset_name}'. Available: {list(self.WINDOW_PRESETS.keys())}")
        center, width = self.WINDOW_PRESETS[preset_name]
        return self.apply_window(data, center, width)

    def normalize(self, volume: np.ndarray) -> np.ndarray:
        """Normalize volume to [0, 1] range."""
        vmin, vmax = volume.min(), volume.max()
        if vmax - vmin < 1e-8:
            return np.zeros_like(volume, dtype=np.float32)
        return ((volume - vmin) / (vmax - vmin)).astype(np.float32)

    def clip_hu(
        self, volume: np.ndarray, hu_min: float = -1024.0, hu_max: float = 3071.0
    ) -> np.ndarray:
        """Clip HU values to a valid range."""
        return np.clip(volume, hu_min, hu_max)

    def denoise(self, volume: np.ndarray, sigma: float = 0.5) -> np.ndarray:
        """Apply mild Gaussian denoising."""
        return ndimage.gaussian_filter(volume, sigma=sigma)

    def resample(
        self,
        volume: np.ndarray,
        current_spacing: np.ndarray,
        target_spacing: np.ndarray = np.array([1.0, 1.0, 1.0]),
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Resample volume to isotropic spacing.

        Args:
            volume: 3D array
            current_spacing: [z, y, x] voxel spacing in mm
            target_spacing: desired [z, y, x] spacing

        Returns:
            Resampled volume and new spacing
        """
        zoom_factors = current_spacing / target_spacing
        resampled = ndimage.zoom(volume, zoom_factors, order=1)
        return resampled, target_spacing

    def resize_volume(
        self, volume: np.ndarray, target_size: int = 128
    ) -> np.ndarray:
        """Resize volume to target_size^3 for model input."""
        zoom_factors = [target_size / s for s in volume.shape]
        return ndimage.zoom(volume, zoom_factors, order=1)

    def extract_body_mask(self, volume: np.ndarray, threshold: float = -400.0) -> np.ndarray:
        """
        Create a binary mask separating body from air/background.
        Useful for focusing analysis on the patient's body.
        """
        binary = volume > threshold
        # Fill holes
        binary = ndimage.binary_fill_holes(binary)
        # Remove small objects
        labeled, num_features = ndimage.label(binary)
        if num_features > 0:
            sizes = ndimage.sum(binary, labeled, range(1, num_features + 1))
            largest = np.argmax(sizes) + 1
            binary = labeled == largest
        return binary.astype(np.float32)

    def compute_histogram(
        self, volume: np.ndarray, bins: int = 256, mask: np.ndarray = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute HU histogram, optionally within a mask."""
        data = volume[mask > 0.5] if mask is not None else volume.ravel()
        hist, edges = np.histogram(data, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        return hist, centers

    # ── New methods (Phase 1: Pre-processing) ────────────────

    def bilateral_filter_3d(
        self,
        volume: np.ndarray,
        sigma_spatial: int = 3,
        sigma_range: int = 50,
    ) -> np.ndarray:
        """
        Edge-preserving bilateral filter applied slice-by-slice.

        Uses OpenCV bilateralFilter on each 2D axial slice.
        Falls back to Gaussian if OpenCV unavailable.

        Reference: Mamdouh et al. §3.1 — "remove noises while preserving edges"

        Args:
            sigma_spatial: spatial neighbourhood diameter
            sigma_range: range sigma (HU intensity similarity)
        """
        try:
            import cv2

            filtered = np.empty_like(volume)
            # Normalize to uint8-compatible range for bilateral filter
            vmin, vmax = volume.min(), volume.max()
            if vmax - vmin < 1e-8:
                return volume.copy()

            for z in range(volume.shape[0]):
                slice_norm = ((volume[z] - vmin) / (vmax - vmin) * 255).astype(np.uint8)
                smoothed = cv2.bilateralFilter(
                    slice_norm, d=sigma_spatial * 2 + 1,
                    sigmaColor=sigma_range, sigmaSpace=sigma_spatial,
                )
                filtered[z] = smoothed.astype(np.float32) / 255.0 * (vmax - vmin) + vmin

            logger.debug(f"Bilateral filter applied: σ_s={sigma_spatial}, σ_r={sigma_range}")
            return filtered

        except ImportError:
            logger.warning("OpenCV not available, falling back to Gaussian denoise")
            return ndimage.gaussian_filter(volume, sigma=sigma_spatial * 0.5)

    def median_filter_3d(self, volume: np.ndarray, size: int = 3) -> np.ndarray:
        """
        3D median filter for salt-and-pepper noise removal.

        Reference: Mamdouh et al. §3.1
        """
        return ndimage.median_filter(volume, size=size).astype(volume.dtype)

    def multi_otsu_segment(
        self,
        volume: np.ndarray,
        n_classes: int = 4,
        body_mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, list[float]]:
        """
        Multi-level OTSU thresholding.

        Returns:
            label_volume: (D, H, W) int array with values 0..n_classes-1
            thresholds:   list of threshold values used

        Reference: Mamdouh et al. §3.2 — "multi-layer OTSU technique"

        Classes (for CT with 4 classes):
            0: Air          (HU < t0)
            1: Lung/Fat     (t0 ≤ HU < t1)
            2: Soft tissue  (t1 ≤ HU < t2)
            3: Bone         (HU ≥ t2)
        """
        from skimage.filters import threshold_multiotsu

        # Use only body voxels for threshold computation
        if body_mask is not None:
            data = volume[body_mask > 0.5]
        else:
            data = volume.ravel()

        # Compute thresholds
        try:
            thresholds = threshold_multiotsu(data, classes=n_classes)
        except ValueError:
            # Fallback: evenly spaced thresholds
            vmin, vmax = float(data.min()), float(data.max())
            thresholds = np.linspace(vmin, vmax, n_classes + 1)[1:-1]
            logger.warning(f"Multi-OTSU failed, using linear thresholds: {thresholds}")

        thresholds = list(thresholds)

        # Apply thresholds
        label_volume = np.digitize(volume, thresholds).astype(np.int32)

        logger.info(f"Multi-OTSU segmentation: {n_classes} classes, thresholds={[f'{t:.0f}' for t in thresholds]}")
        return label_volume, thresholds

    def hu_threshold_segment(
        self,
        volume: np.ndarray,
        body_mask: Optional[np.ndarray] = None,
    ) -> dict[str, np.ndarray]:
        """
        Segment volume into tissue classes using standard CT HU ranges.

        Returns dict of tissue_name → binary mask.
        This is a clinically-grounded alternative to OTSU.

        HU Ranges (standard CT):
            Air:          HU < -500
            Lung/Fat:     -500 ≤ HU < -100
            Soft tissue:  -100 ≤ HU < 200
            Bone:         200 ≤ HU < 3000
            Metal:        HU ≥ 3000
        """
        masks = {}
        if body_mask is not None:
            vol = np.where(body_mask > 0.5, volume, -1024.0)
        else:
            vol = volume

        thresholds = {
            "air":         (-1024.0, -500.0),
            "lung_fat":    (-500.0,  -100.0),
            "soft_tissue": (-100.0,   200.0),
            "bone":        ( 200.0,  3000.0),
            "metal":       (3000.0, 10000.0),
        }

        for name, (lo, hi) in thresholds.items():
            mask = ((vol >= lo) & (vol < hi)).astype(np.float32)
            masks[name] = mask

        return masks

    def watershed_segment(
        self,
        volume: np.ndarray,
        markers: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Watershed segmentation for separating touching structures.

        If markers are not provided, generates them from local maxima
        of the distance transform of the thresholded volume.

        Reference: Mamdouh et al. §3.2 — "masks, points, and lines for division"
        """
        from skimage.segmentation import watershed
        from skimage.feature import peak_local_max

        # Normalize to [0, 1] for processing
        vol_norm = self.normalize(volume)

        if markers is None:
            # Generate markers from distance transform peaks
            binary = vol_norm > 0.3
            distance = ndimage.distance_transform_edt(binary)
            # Find local maxima as seed points — handle 3D carefully
            coords = peak_local_max(distance, min_distance=10, labels=binary)
            markers = np.zeros_like(volume, dtype=np.int32)
            for i, coord in enumerate(coords):
                markers[coord[0], coord[1], coord[2]] = i + 1

        if markers.max() == 0:
            logger.warning("No markers found for watershed, returning zeros")
            return np.zeros_like(volume, dtype=np.int32)

        labels = watershed(-vol_norm, markers, mask=vol_norm > 0.1)
        logger.info(f"Watershed segmentation: {labels.max()} regions")
        return labels.astype(np.int32)

    # ── New methods (Phase 1: During-processing) ──────────────

    def trim_small_components(
        self,
        mask: np.ndarray,
        min_voxels: int = 100,
    ) -> np.ndarray:
        """
        Remove connected components smaller than min_voxels.

        Reference: Mamdouh et al. §3.3 — "trimming artefacts"
        """
        labeled, num_features = ndimage.label(mask > 0.5)
        if num_features == 0:
            return mask

        sizes = ndimage.sum(mask > 0.5, labeled, range(1, num_features + 1))
        clean_mask = mask.copy()

        removed = 0
        for i, size in enumerate(sizes):
            if size < min_voxels:
                clean_mask[labeled == (i + 1)] = 0
                removed += 1

        if removed > 0:
            logger.debug(f"Trimmed {removed} small components (< {min_voxels} voxels)")

        return clean_mask

    def fill_segment_holes(self, mask: np.ndarray) -> np.ndarray:
        """
        Fill interior holes in a binary segmentation mask.

        Reference: Mamdouh et al. §3.3 — "sculpting"
        """
        binary = mask > 0.5
        filled = ndimage.binary_fill_holes(binary)
        return filled.astype(np.float32)

    def smooth_segment_boundary(
        self,
        mask: np.ndarray,
        sigma: float = 1.0,
    ) -> np.ndarray:
        """
        Smooth segmentation mask boundaries using Gaussian filter
        followed by re-thresholding.

        Only affects the boundary — interior is preserved.

        Reference: Mamdouh et al. §3.3 — "boundary smoothing"
        """
        smoothed = ndimage.gaussian_filter(mask.astype(np.float64), sigma=sigma)
        return (smoothed > 0.5).astype(np.float32)

    # ── New methods (Clinical measurements) ───────────────────

    def compute_volume_ml(
        self,
        mask: np.ndarray,
        voxel_spacing: np.ndarray,
    ) -> float:
        """
        Compute volume in millilitres from a binary mask and voxel spacing.

        Args:
            mask: binary mask (D, H, W)
            voxel_spacing: [z, y, x] in mm

        Returns:
            Volume in mL (= cm³)
        """
        voxel_volume_mm3 = float(np.prod(voxel_spacing))
        n_voxels = float((mask > 0.5).sum())
        volume_mm3 = n_voxels * voxel_volume_mm3
        return volume_mm3 / 1000.0  # mm³ → mL

    def compute_region_stats(
        self,
        volume: np.ndarray,
        mask: np.ndarray,
        voxel_spacing: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Compute comprehensive statistics for a masked region.

        Returns:
            dict with mean_hu, std_hu, min_hu, max_hu, voxel_count,
            volume_ml (if spacing given), center_of_mass, bounding_box
        """
        binary = mask > 0.5
        masked_vals = volume[binary]

        stats: dict = {
            "voxel_count": int(binary.sum()),
            "mean_hu": float(masked_vals.mean()) if len(masked_vals) > 0 else 0.0,
            "std_hu": float(masked_vals.std()) if len(masked_vals) > 0 else 0.0,
            "min_hu": float(masked_vals.min()) if len(masked_vals) > 0 else 0.0,
            "max_hu": float(masked_vals.max()) if len(masked_vals) > 0 else 0.0,
        }

        if voxel_spacing is not None:
            stats["volume_ml"] = self.compute_volume_ml(mask, voxel_spacing)

        if binary.any():
            com = ndimage.center_of_mass(binary)
            stats["center_of_mass"] = [float(c) for c in com]

            # Bounding box in voxels
            coords = np.argwhere(binary)
            bb_min = coords.min(axis=0).tolist()
            bb_max = coords.max(axis=0).tolist()
            stats["bounding_box"] = {"min": bb_min, "max": bb_max}

            # Size in mm if spacing available
            if voxel_spacing is not None:
                size_mm = [(bb_max[i] - bb_min[i]) * float(voxel_spacing[i]) for i in range(3)]
                stats["size_mm"] = size_mm

        return stats

    def assess_data_quality(self, volume: np.ndarray) -> dict:
        """
        Assess the quality of the input volume data.

        Returns dict with noise_level, dynamic_range, completeness_score,
        has_artifacts, quality_grade.
        """
        # Noise estimation: std of background region
        # (assume corners are air/background)
        d, h, w = volume.shape
        corner_size = max(5, min(d, h, w) // 10)
        corners = [
            volume[:corner_size, :corner_size, :corner_size],
            volume[:corner_size, :corner_size, -corner_size:],
            volume[:corner_size, -corner_size:, :corner_size],
            volume[-corner_size:, :corner_size, :corner_size],
        ]
        noise_stds = [c.std() for c in corners]
        noise_level = float(np.median(noise_stds))

        # Dynamic range
        p1, p99 = np.percentile(volume, [1, 99])
        dynamic_range = float(p99 - p1)

        # Check for ring artifacts (high-frequency radial patterns)
        mid_slice = volume[d // 2]
        mid_fft = np.fft.fft2(mid_slice)
        magnitude = np.abs(np.fft.fftshift(mid_fft))
        # Ring artifacts show as bright rings in FFT
        center_h, center_w = h // 2, w // 2
        radial_profile = []
        for r in range(1, min(center_h, center_w)):
            ring_mask = np.zeros((h, w), dtype=bool)
            y, x = np.ogrid[:h, :w]
            ring_mask[((y - center_h)**2 + (x - center_w)**2 >= (r-1)**2) &
                      ((y - center_h)**2 + (x - center_w)**2 < r**2)] = True
            if ring_mask.any():
                radial_profile.append(float(magnitude[ring_mask].mean()))
        has_ring_artifacts = False
        if len(radial_profile) > 10:
            profile = np.array(radial_profile)
            profile_diff = np.abs(np.diff(profile))
            has_ring_artifacts = bool(profile_diff.max() > 5 * profile_diff.mean())

        # Completeness (fraction of non-background voxels)
        body = volume > -500
        completeness = float(body.sum() / volume.size)

        # Quality grade
        if noise_level < 15 and dynamic_range > 1500 and completeness > 0.15:
            grade = "excellent"
        elif noise_level < 30 and dynamic_range > 1000 and completeness > 0.10:
            grade = "good"
        elif noise_level < 60 and dynamic_range > 500:
            grade = "acceptable"
        else:
            grade = "poor"

        return {
            "noise_level_hu": noise_level,
            "dynamic_range_hu": dynamic_range,
            "completeness_fraction": completeness,
            "has_ring_artifacts": has_ring_artifacts,
            "quality_grade": grade,
            "volume_shape": list(volume.shape),
            "hu_range": [float(volume.min()), float(volume.max())],
        }
