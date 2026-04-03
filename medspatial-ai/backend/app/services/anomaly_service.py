"""
MedSpatial AI — Anomaly Service (Hardened)
Orchestrates AI models for anomaly detection, segmentation, and layer dissection.

Improvements:
  - Statistical fallback when models fail to load
  - Staged failure handling (each model can fail independently)
  - Memory-aware model loading
  - Structured error reporting with partial results
"""

import numpy as np
import psutil
import torch
from loguru import logger
from typing import Optional

from app.ai.anomaly_detector import AnomalyDetector3D, create_anomaly_detector
from app.ai.layer_dissector import LayerDissector
from app.ai.segmentation_net import SegmentationNet3D, create_segmentation_net
from app.ai.spatial_transformer import SpatialTransformer3D, create_spatial_transformer
from app.config import settings
from app.core.volume_processor import VolumeProcessor


class AnalysisError:
    """Structured error for analysis failures."""

    def __init__(self, phase: str, error: str, fallback_used: str = ""):
        self.phase = phase
        self.error = error
        self.fallback_used = fallback_used

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "error": self.error,
            "fallback_used": self.fallback_used,
        }


class AnomalyService:
    """
    Orchestrates AI-powered analysis of 3D medical volumes.
    Manages model loading, inference, and result formatting.

    Robustness features:
      - If AI models fail to load → statistical anomaly detection
      - If spatial transformer fails → skip and run detection/segmentation independently
      - If segmentation fails → use HU-threshold masks
      - If anomaly detection fails → use z-score statistical method
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.volume_proc = VolumeProcessor()
        self.layer_dissector = LayerDissector(device=str(self.device))

        # Lazy-load models
        self._spatial_transformer: Optional[SpatialTransformer3D] = None
        self._segmentation_net: Optional[SegmentationNet3D] = None
        self._anomaly_detector: Optional[AnomalyDetector3D] = None
        self._models_loaded = False
        self._model_errors: list[AnalysisError] = []

    def _check_memory(self) -> bool:
        """Check if sufficient memory is available for model loading."""
        available_mb = psutil.virtual_memory().available / (1024 * 1024)
        min_required = settings.ANALYSIS_MIN_MEMORY_MB
        if available_mb < min_required:
            logger.warning(
                f"Low memory: {available_mb:.0f}MB available, {min_required}MB required. "
                "Will use reduced volume size or statistical fallback."
            )
            return False
        return True

    def _load_models(self):
        """Lazy-load AI models with graceful per-model failure handling."""
        if self._models_loaded:
            return

        self._model_errors = []
        has_memory = self._check_memory()

        # Spatial Transformer
        if self._spatial_transformer is None:
            try:
                logger.info("Loading SpatialTransformer3D...")
                self._spatial_transformer = create_spatial_transformer(
                    embed_dim=settings.EMBED_DIM,
                    num_heads=settings.NUM_HEADS,
                    num_layers=settings.NUM_LAYERS,
                    pretrained_path=settings.SPATIAL_TRANSFORMER_WEIGHTS,
                ).to(self.device).eval()
            except Exception as exc:
                logger.warning(f"SpatialTransformer3D failed to load: {exc}")
                self._model_errors.append(
                    AnalysisError("spatial_transformer", str(exc), "skipped")
                )

        # Anomaly Detector
        if self._anomaly_detector is None:
            try:
                logger.info("Loading AnomalyDetector3D...")
                self._anomaly_detector = create_anomaly_detector(
                    latent_dim=256,
                    input_size=settings.VOLUME_SIZE,
                    transformer_dim=settings.EMBED_DIM,
                    pretrained_path=settings.ANOMALY_DETECTOR_WEIGHTS,
                ).to(self.device).eval()
            except Exception as exc:
                logger.warning(f"AnomalyDetector3D failed to load: {exc}")
                self._model_errors.append(
                    AnalysisError("anomaly_detector", str(exc), "statistical_fallback")
                )

        # Segmentation Net
        if self._segmentation_net is None:
            try:
                logger.info("Loading SegmentationNet3D...")
                self._segmentation_net = create_segmentation_net(
                    num_classes=6,
                    transformer_dim=settings.EMBED_DIM,
                    pretrained_path=settings.SEGMENTATION_WEIGHTS,
                ).to(self.device).eval()
            except Exception as exc:
                logger.warning(f"SegmentationNet3D failed to load: {exc}")
                self._model_errors.append(
                    AnalysisError("segmentation_net", str(exc), "hu_threshold_fallback")
                )

        self._models_loaded = True

    def _prepare_volume(self, volume: np.ndarray) -> torch.Tensor:
        """Normalize and resize volume for model input."""
        vol = self.volume_proc.clip_hu(volume)
        vol = self.volume_proc.normalize(vol)

        # Reduce size if memory is low
        target_size = settings.VOLUME_SIZE
        if not self._check_memory():
            target_size = min(64, target_size)
            logger.warning(f"Reducing volume size to {target_size} due to low memory")

        vol = self.volume_proc.resize_volume(vol, target_size=target_size)
        tensor = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
        return tensor.to(self.device)

    def detect_anomalies(self, volume: np.ndarray) -> dict:
        """
        Run full anomaly detection pipeline with staged fallback.

        Returns:
            dict with heatmap, findings, overall_confidence, summary,
            errors (list), fallback_used (bool), phases_completed (list)
        """
        self._load_models()

        result = {
            "heatmap": None,
            "findings": {"anomalies": []},
            "overall_confidence": 0.0,
            "summary": "",
            "errors": [e.to_dict() for e in self._model_errors],
            "fallback_used": False,
            "phases_completed": [],
        }

        vol_tensor = None
        cls_features = None

        # ── Stage 1: Spatial feature extraction ────────────────
        if self._spatial_transformer is not None:
            try:
                vol_tensor = self._prepare_volume(volume)
                with torch.no_grad():
                    cls_features, spatial_features = self._spatial_transformer.extract_features(vol_tensor)
                result["phases_completed"].append("spatial_features")
            except Exception as exc:
                logger.warning(f"Spatial feature extraction failed: {exc}")
                result["errors"].append({"phase": "spatial_features", "error": str(exc), "fallback_used": "skipped"})

        # ── Stage 2: Anomaly detection (AI or statistical) ─────
        anomaly_map = None
        anomaly_score = 0.0

        if self._anomaly_detector is not None:
            try:
                if vol_tensor is None:
                    vol_tensor = self._prepare_volume(volume)

                with torch.no_grad():
                    anomaly_output = self._anomaly_detector(
                        vol_tensor,
                        transformer_features=cls_features,
                    )
                    anomaly_map = anomaly_output["anomaly_map"].cpu().numpy()[0, 0]
                    anomaly_score = float(anomaly_output["anomaly_score"].cpu().item())

                # Resize heatmap back to original volume
                from scipy import ndimage
                zoom_factors = [s / h for s, h in zip(volume.shape, anomaly_map.shape)]
                anomaly_map = ndimage.zoom(anomaly_map, zoom_factors, order=1)
                result["phases_completed"].append("anomaly_detection_ai")

            except Exception as exc:
                logger.warning(f"AI anomaly detection failed: {exc}, using statistical fallback")
                result["errors"].append({"phase": "anomaly_detection", "error": str(exc), "fallback_used": "statistical"})
                anomaly_map = None

        # Statistical fallback
        if anomaly_map is None:
            anomaly_map, anomaly_score = self._statistical_anomaly_detection(volume)
            result["fallback_used"] = True
            result["phases_completed"].append("anomaly_detection_statistical")

        result["heatmap"] = anomaly_map
        result["overall_confidence"] = anomaly_score

        # ── Stage 3: Extract findings ─────────────────────────
        findings = self._extract_findings(anomaly_map, volume, anomaly_score)
        result["findings"] = {"anomalies": findings}
        result["phases_completed"].append("findings_extraction")

        # ── Stage 4: Generate summary ─────────────────────────
        result["summary"] = self._generate_summary(findings, anomaly_score, volume)
        result["phases_completed"].append("summary")

        return result

    def segment_organs(self, volume: np.ndarray) -> dict:
        """Run organ segmentation with HU-threshold fallback."""
        self._load_models()

        # Try AI segmentation first
        if self._segmentation_net is not None and self._spatial_transformer is not None:
            try:
                vol_tensor = self._prepare_volume(volume)
                with torch.no_grad():
                    cls_features, spatial_features = self._spatial_transformer.extract_features(vol_tensor)
                    seg_output = self._segmentation_net(vol_tensor, transformer_features=spatial_features)
                    seg_logits = seg_output["segmentation"]
                    seg_mask = torch.argmax(seg_logits, dim=1).cpu().numpy()[0]

                from scipy import ndimage
                zoom_factors = [s / m for s, m in zip(volume.shape, seg_mask.shape)]
                seg_mask_full = ndimage.zoom(seg_mask.astype(float), zoom_factors, order=0).astype(int)

                class_names = ["background", "bone", "soft_tissue", "air", "vessel", "anomaly"]
                stats = {}
                for i, name in enumerate(class_names):
                    count = int((seg_mask_full == i).sum())
                    stats[name] = {
                        "voxel_count": count,
                        "percentage": float(count / seg_mask_full.size * 100),
                    }
                return {"mask": seg_mask_full, "class_names": class_names, "statistics": stats, "method": "ai"}

            except Exception as exc:
                logger.warning(f"AI segmentation failed: {exc}, using HU-threshold fallback")

        # HU-threshold fallback
        return self._hu_threshold_segmentation(volume)

    def dissect_layers(self, volume: np.ndarray, use_refinement: bool = True) -> dict:
        """Decompose volume into tissue layers."""
        return self.layer_dissector.decompose(volume, use_refinement=use_refinement)

    def generate_synthetic_layers(
        self, shape: tuple = (128, 128, 128), tissue_type: str = "chest"
    ) -> dict:
        """Generate layers without images (synthetic anatomy)."""
        return self.layer_dissector.decompose_without_images(shape, tissue_type)

    # ── Statistical fallback methods ──────────────────────────

    def _statistical_anomaly_detection(
        self, volume: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """
        Statistical anomaly detection using z-score analysis.
        Used when AI models are unavailable.

        Compares each voxel against the global mean/std and flags
        regions with |z| > threshold as anomalous.
        """
        logger.info("Running statistical anomaly detection (z-score method)")

        # Body mask to exclude scanner bed / air
        body_mask = self.volume_proc.extract_body_mask(volume)
        body_voxels = volume[body_mask > 0.5]

        if len(body_voxels) == 0:
            return np.zeros_like(volume), 0.0

        mean_hu = body_voxels.mean()
        std_hu = body_voxels.std()

        if std_hu < 1e-8:
            return np.zeros_like(volume), 0.0

        # Z-score map
        z_scores = np.abs((volume - mean_hu) / std_hu)
        z_scores = np.where(body_mask > 0.5, z_scores, 0.0)

        # Normalize to [0, 1] range
        z_threshold = settings.STATISTICAL_ANOMALY_ZSCORE
        anomaly_map = np.clip(z_scores / (z_threshold * 2), 0, 1).astype(np.float32)

        # Smooth to reduce noise
        from scipy import ndimage
        anomaly_map = ndimage.gaussian_filter(anomaly_map, sigma=2.0)

        # Overall score: fraction of voxels above threshold
        anomalous_fraction = float((z_scores > z_threshold).sum() / max(body_voxels.size, 1))
        overall_score = min(anomalous_fraction * 10, 1.0)  # Scale up

        return anomaly_map, overall_score

    def _hu_threshold_segmentation(self, volume: np.ndarray) -> dict:
        """HU-threshold-based organ segmentation fallback."""
        logger.info("Running HU-threshold segmentation fallback")

        masks = self.volume_proc.hu_threshold_segment(volume)

        # Convert to integer label map
        seg_mask = np.zeros(volume.shape, dtype=np.int32)
        label_map = {"air": 3, "lung_fat": 3, "soft_tissue": 2, "bone": 1, "metal": 1}

        for name, label in label_map.items():
            if name in masks:
                seg_mask[masks[name] > 0.5] = label

        class_names = ["background", "bone", "soft_tissue", "air", "vessel", "anomaly"]
        stats = {}
        for i, name in enumerate(class_names):
            count = int((seg_mask == i).sum())
            stats[name] = {
                "voxel_count": count,
                "percentage": float(count / seg_mask.size * 100),
            }

        return {
            "mask": seg_mask,
            "class_names": class_names,
            "statistics": stats,
            "method": "hu_threshold_fallback",
        }

    # ── Finding extraction (shared) ───────────────────────────

    def _extract_findings(
        self, heatmap: np.ndarray, volume: np.ndarray, overall_score: float
    ) -> list[dict]:
        """Extract structured findings from the anomaly heatmap."""
        from scipy import ndimage

        findings = []

        threshold = np.percentile(heatmap, 95)
        binary_mask = heatmap > threshold

        if not binary_mask.any():
            if overall_score < settings.ANOMALY_THRESHOLD:
                findings.append({
                    "region": "global",
                    "description": "No significant anomalies detected. The scan appears within normal limits.",
                    "confidence": float(1 - overall_score),
                    "location": None,
                    "severity": "normal",
                    "mean_hu": float(volume.mean()),
                })
            return findings

        labeled, num_features = ndimage.label(binary_mask)

        for i in range(1, min(num_features + 1, 11)):
            component_mask = labeled == i
            component_size = component_mask.sum()

            if component_size < 10:
                continue

            center = ndimage.center_of_mass(component_mask)
            max_score = float(heatmap[component_mask].max())

            z_frac = center[0] / volume.shape[0]
            y_frac = center[1] / volume.shape[1]
            x_frac = center[2] / volume.shape[2]

            region = self._determine_region(z_frac, y_frac, x_frac)
            severity = self._determine_severity(max_score, component_size, volume.size)

            mean_hu = float(volume[component_mask].mean()) if component_mask.any() else 0.0
            description = self._describe_finding(region, severity, mean_hu, component_size)

            # Compute size in mm if we can estimate
            coords = np.argwhere(component_mask)
            extent = coords.max(axis=0) - coords.min(axis=0)
            size_voxels = extent.tolist()

            findings.append({
                "region": region,
                "description": description,
                "confidence": float(min(max_score, 1.0)),
                "location": {
                    "x": float(center[2]),
                    "y": float(center[1]),
                    "z": float(center[0]),
                },
                "severity": severity,
                "mean_hu": mean_hu,
                "size_voxels": size_voxels,
                "voxel_count": int(component_size),
            })

        findings.sort(key=lambda f: f["confidence"], reverse=True)
        return findings

    def _determine_region(self, z_frac: float, y_frac: float, x_frac: float) -> str:
        lr = "left" if x_frac < 0.5 else "right"
        ud = "upper" if z_frac < 0.4 else "lower" if z_frac > 0.6 else "middle"
        ap = "anterior" if y_frac < 0.5 else "posterior"
        if 0.3 < x_frac < 0.7 and 0.3 < y_frac < 0.7:
            return f"{ud} central region"
        return f"{ud} {lr} {ap} region"

    def _determine_severity(self, score: float, size: int, total_size: int) -> str:
        size_ratio = size / total_size
        if score > 0.85 or size_ratio > 0.05:
            return "severe"
        elif score > 0.7 or size_ratio > 0.02:
            return "moderate"
        elif score > 0.5:
            return "mild"
        return "minimal"

    def _describe_finding(self, region: str, severity: str, mean_hu: float, size: int) -> str:
        if mean_hu < -500:
            tissue_type = "air-density"
            possible = "emphysematous change or pneumothorax"
        elif mean_hu < -100:
            tissue_type = "low-density"
            possible = "fatty or fluid-filled lesion"
        elif mean_hu < 200:
            tissue_type = "soft-tissue density"
            possible = "mass, consolidation, or inflammation"
        else:
            tissue_type = "high-density"
            possible = "calcification, bone lesion, or foreign body"

        return (
            f"{severity.capitalize()} {tissue_type} anomaly detected in the {region}. "
            f"Mean density: {mean_hu:.0f} HU. Size: {size} voxels. "
            f"Differential includes {possible}. Clinical correlation recommended."
        )

    def _generate_summary(self, findings: list[dict], overall_score: float, volume: np.ndarray) -> str:
        if not findings:
            return "Analysis complete. No significant abnormalities identified."

        summary_parts = [f"Analysis detected {len(findings)} region(s) of interest."]

        severe = [f for f in findings if f.get("severity") in ("severe", "moderate")]
        if severe:
            summary_parts.append(f"{len(severe)} finding(s) warrant clinical attention.")

        for i, finding in enumerate(findings[:3], 1):
            summary_parts.append(f"Finding {i}: {finding['description']}")

        summary_parts.append(
            f"Overall anomaly confidence: {overall_score:.1%}. "
            "This is an AI-assisted analysis and should be reviewed by a qualified radiologist."
        )

        return " ".join(summary_parts)
