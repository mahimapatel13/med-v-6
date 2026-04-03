"""
MedSpatial AI — Pydantic Schemas
Request / response models for the API layer.
"""

import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────────
#  Scan Schemas
# ──────────────────────────────────────────────────────────────

class ScanUploadResponse(BaseModel):
    scan_id: str
    status: str
    message: str
    num_slices: int = 0
    diagnostics: Optional[dict] = None  # per-file load diagnostics


class ScanMetadata(BaseModel):
    id: str
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    study_description: Optional[str] = None
    series_description: Optional[str] = None
    modality: Optional[str] = None
    body_part: Optional[str] = None
    num_slices: int = 0
    slice_thickness: Optional[float] = None
    pixel_spacing_x: Optional[float] = None
    pixel_spacing_y: Optional[float] = None
    rows: Optional[int] = None
    columns: Optional[int] = None
    status: str
    created_at: datetime.datetime

    class Config:
        from_attributes = True


class ScanListResponse(BaseModel):
    scans: list[ScanMetadata]
    total: int


# ──────────────────────────────────────────────────────────────
#  Volume / Reconstruction Schemas
# ──────────────────────────────────────────────────────────────

class ReconstructionRequest(BaseModel):
    scan_id: str
    iso_level: Optional[float] = None
    step_size: Optional[int] = None
    generate_layers: bool = True
    decimate_ratio: Optional[float] = Field(0.5, ge=0.1, le=1.0, description="Low-poly face retention ratio")
    smooth_iterations: Optional[int] = Field(10, ge=0, le=50, description="Mesh smoothing iterations")


class PhaseInfo(BaseModel):
    """Status of a single pipeline phase."""
    phase: int
    success: bool
    duration_sec: float = 0.0
    error: Optional[str] = None
    details: Optional[dict] = None


class ReconstructionResponse(BaseModel):
    scan_id: str
    volume_id: str
    status: str
    message: Optional[str] = None
    pipeline_used: Optional[str] = None  # "new" | "legacy"
    phases: Optional[list[PhaseInfo]] = None
    mesh_url: Optional[str] = None
    obj_url: Optional[str] = None
    stl_url: Optional[str] = None
    low_poly_url: Optional[str] = None
    low_poly_obj_url: Optional[str] = None
    low_poly_stl_url: Optional[str] = None
    layer_urls: Optional[dict[str, str]] = None
    layer_obj_urls: Optional[dict[str, str]] = None
    dimensions: Optional[dict[str, int]] = None
    mesh_quality: Optional[dict] = None
    low_poly_quality: Optional[dict] = None
    data_quality: Optional[dict] = None


class SliceRequest(BaseModel):
    scan_id: str
    axis: str = Field("axial", pattern="^(axial|coronal|sagittal)$")
    index: int = 0


class SliceResponse(BaseModel):
    image_data: str  # base64 encoded PNG
    axis: str
    index: int
    total_slices: int
    window_center: float = 0.0
    window_width: float = 1.0


# ──────────────────────────────────────────────────────────────
#  Analysis Schemas
# ──────────────────────────────────────────────────────────────

class AnalysisRequest(BaseModel):
    scan_id: str
    analysis_type: str = Field("full", pattern="^(anomaly|segmentation|layer|full)$")


class AnomalyFinding(BaseModel):
    region: str
    description: str
    confidence: float
    location: Optional[dict[str, float]] = None
    severity: str = "unknown"
    mean_hu: Optional[float] = None
    size_voxels: Optional[list[int]] = None
    voxel_count: Optional[int] = None


class ExplainabilityPanel(BaseModel):
    """Per-finding explainability information."""
    why_flagged: str = ""
    contributing_features: list[str] = []
    confidence_decomposition: Optional[dict] = None


class FindingReportSchema(BaseModel):
    """Structured report for a single finding."""
    finding_id: str
    location: str
    location_coordinates: Optional[dict] = None
    morphology: Optional[dict] = None
    severity: str
    severity_info: Optional[dict] = None
    confidence: float
    confidence_pct: str = ""
    differential_diagnosis: list[dict] = []
    clinical_correlation: str = ""
    visual_reference_slices: list[int] = []
    explainability: Optional[ExplainabilityPanel] = None


class ExplainableReportSchema(BaseModel):
    """Complete structured medical analysis report."""
    scan_overview: dict = {}
    data_quality: dict = {}
    anatomical_inventory: list[dict] = []
    findings: list[FindingReportSchema] = []
    summary: str = ""
    recommendations: list[str] = []
    limitations: list[str] = []
    generated_at: str = ""
    disclaimer: str = ""


class AnalysisResponse(BaseModel):
    analysis_id: str
    scan_id: str
    status: str
    analysis_type: str
    findings: Optional[list[AnomalyFinding]] = None
    heatmap_url: Optional[str] = None
    segmentation_url: Optional[str] = None
    summary: Optional[str] = None
    confidence: Optional[float] = None
    # Robustness fields
    error_detail: Optional[list[dict]] = None
    fallback_used: Optional[bool] = None
    phases_completed: Optional[list[str]] = None
    # Explainable report
    report: Optional[ExplainableReportSchema] = None
    report_pdf_url: Optional[str] = None


class AnalysisRetryRequest(BaseModel):
    """Request to retry a failed analysis."""
    analysis_id: str


# ──────────────────────────────────────────────────────────────
#  Chat / Q&A Schemas
# ──────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str
    timestamp: Optional[datetime.datetime] = None


class ChatRequest(BaseModel):
    scan_id: str
    session_id: Optional[str] = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    response: str
    referenced_slices: Optional[list[int]] = None
    referenced_regions: Optional[list[dict[str, Any]]] = None
    findings_mentioned: Optional[list[AnomalyFinding]] = None


# ──────────────────────────────────────────────────────────────
#  WebSocket Schemas
# ──────────────────────────────────────────────────────────────

class ProcessingUpdate(BaseModel):
    scan_id: str
    stage: str  # upload, reconstruction, analysis, complete
    progress: float  # 0.0 - 1.0
    message: str
    error: Optional[str] = None
    phase: Optional[int] = None  # pipeline phase number
