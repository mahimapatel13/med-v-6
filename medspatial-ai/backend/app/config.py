"""
MedSpatial AI — Application Configuration
Centralized settings management via pydantic-settings.
"""

import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application-wide configuration loaded from environment variables / .env file."""

    # ── App Meta ──────────────────────────────────────────────
    APP_NAME: str = "MedSpatial AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # ── Server ────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1

    # ── Database ──────────────────────────────────────────────
    DATABASE_URL: str = "sqlite+aiosqlite:///./medspatial.db"

    # ── File Storage ──────────────────────────────────────────
    UPLOAD_DIR: str = "./data/uploads"
    VOLUME_DIR: str = "./data/volumes"
    MESH_DIR: str = "./data/meshes"
    ANALYSIS_DIR: str = "./data/analysis"

    # ── AI Model Paths ────────────────────────────────────────
    MODEL_DIR: str = "./models"
    SPATIAL_TRANSFORMER_WEIGHTS: Optional[str] = None
    SEGMENTATION_WEIGHTS: Optional[str] = None
    ANOMALY_DETECTOR_WEIGHTS: Optional[str] = None

    # ── AI Model Hyperparams ──────────────────────────────────
    VOLUME_SIZE: int = 128  # resize volumes to NxNxN for model input
    PATCH_SIZE: int = 16
    EMBED_DIM: int = 512
    NUM_HEADS: int = 8
    NUM_LAYERS: int = 6
    ANOMALY_THRESHOLD: float = 0.65

    # ── Reconstruction ────────────────────────────────────────
    MARCHING_CUBES_STEP_SIZE: int = 2
    MESH_SIMPLIFY_RATIO: float = 0.3

    # ── Transformation Pipeline (3-Phase) ─────────────────────
    # Phase 1: Pre-processing
    BILATERAL_SIGMA_SPATIAL: int = 3
    BILATERAL_SIGMA_RANGE: int = 50
    MEDIAN_FILTER_SIZE: int = 3
    OTSU_NUM_CLASSES: int = 4
    MIN_COMPONENT_VOXELS: int = 100
    # Phase 2: Post-processing mesh smoothing
    MESH_SMOOTH_ITERATIONS: int = 10
    MESH_SMOOTH_LAMBDA: float = 0.5
    MESH_TAUBIN_MU: float = -0.53
    # Phase 3: Low-poly optimization
    MESH_DECIMATE_RATIO: float = 0.5
    LOW_POLY_TARGET_FACES: int = 50000
    PRESERVE_BOUNDARY_EDGES: bool = True
    SHARP_EDGE_ANGLE: float = 30.0

    # ── Analysis Robustness ───────────────────────────────────
    ANALYSIS_TIMEOUT_CPU: int = 120
    ANALYSIS_TIMEOUT_GPU: int = 30
    ANALYSIS_MIN_MEMORY_MB: int = 1500
    ANALYSIS_MAX_RETRIES: int = 2
    STATISTICAL_ANOMALY_ZSCORE: float = 2.5

    # ── Export Formats ────────────────────────────────────────
    EXPORT_OBJ: bool = True
    EXPORT_STL: bool = True
    EXPORT_GLB: bool = True
    REPORT_DIR: str = "./data/reports"

    # ── CORS ──────────────────────────────────────────────────
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True

    def ensure_directories(self) -> None:
        """Create all required data directories on startup."""
        for dir_path in [
            self.UPLOAD_DIR,
            self.VOLUME_DIR,
            self.MESH_DIR,
            self.ANALYSIS_DIR,
            self.MODEL_DIR,
            self.REPORT_DIR,
        ]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)


settings = Settings()
