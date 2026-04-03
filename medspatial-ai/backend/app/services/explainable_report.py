"""
MedSpatial AI — Explainable Medical Report Service
Generates structured, human-readable medical analysis reports with:
  - Scan overview & data quality assessment
  - Anatomical inventory with atlas comparison
  - Per-finding structured reports with differential diagnosis
  - Explainability panels ("Why was this flagged?")
  - PDF export via reportlab
"""

from __future__ import annotations

import datetime
import io
from pathlib import Path
from typing import Any, Optional

import numpy as np
from loguru import logger


# ---------------------------------------------------------------------------
#  Standard radiological nomenclature for anatomical localization
# ---------------------------------------------------------------------------

ANATOMICAL_REGIONS = {
    "lung_right_upper": "Right upper lobe",
    "lung_right_middle": "Right middle lobe",
    "lung_right_lower": "Right lower lobe",
    "lung_left_upper": "Left upper lobe",
    "lung_left_lower": "Left lower lobe",
    "mediastinum_anterior": "Anterior mediastinum",
    "mediastinum_middle": "Middle mediastinum",
    "mediastinum_posterior": "Posterior mediastinum",
    "cardiac": "Cardiac silhouette",
    "spine_cervical": "Cervical spine",
    "spine_thoracic": "Thoracic spine",
    "spine_lumbar": "Lumbar spine",
    "abdomen_right_upper": "Right upper quadrant",
    "abdomen_left_upper": "Left upper quadrant",
    "abdomen_right_lower": "Right lower quadrant",
    "abdomen_left_lower": "Left lower quadrant",
}

SEVERITY_SCALE = {
    "normal": {"level": 0, "color": "#10b981", "label": "Normal"},
    "mild": {"level": 1, "color": "#f59e0b", "label": "Mild"},
    "moderate": {"level": 2, "color": "#f97316", "label": "Moderate"},
    "severe": {"level": 3, "color": "#ef4444", "label": "Severe"},
    "critical": {"level": 4, "color": "#dc2626", "label": "Critical"},
}

# Differential diagnosis decision trees
DIFFERENTIAL_DIAGNOSIS = {
    "lung_nodule": {
        "description": "Pulmonary nodule",
        "differentials": [
            {"name": "Granuloma", "likelihood": "common", "key_features": "Small, calcified, well-defined margins"},
            {"name": "Primary lung cancer", "likelihood": "must-exclude", "key_features": "Spiculated margins, >8mm, growth on follow-up"},
            {"name": "Metastasis", "likelihood": "consider", "key_features": "Multiple nodules, known primary malignancy"},
            {"name": "Hamartoma", "likelihood": "less-common", "key_features": "Popcorn calcification, fat density"},
        ],
        "follow_up": "Follow Fleischner Society guidelines based on size and risk factors",
    },
    "consolidation": {
        "description": "Pulmonary consolidation",
        "differentials": [
            {"name": "Bacterial pneumonia", "likelihood": "common", "key_features": "Lobar distribution, air bronchograms"},
            {"name": "Atelectasis", "likelihood": "common", "key_features": "Volume loss, mediastinal shift"},
            {"name": "Pulmonary hemorrhage", "likelihood": "consider", "key_features": "Diffuse, clinical context of anticoagulation"},
            {"name": "Organizing pneumonia", "likelihood": "consider", "key_features": "Peripheral, migratory pattern"},
        ],
        "follow_up": "Clinical correlation with symptoms, CBC, sputum culture",
    },
    "pleural_effusion": {
        "description": "Pleural effusion",
        "differentials": [
            {"name": "Heart failure (transudative)", "likelihood": "common", "key_features": "Bilateral, cardiomegaly"},
            {"name": "Parapneumonic effusion", "likelihood": "common", "key_features": "Unilateral, adjacent consolidation"},
            {"name": "Malignant effusion", "likelihood": "must-exclude", "key_features": "Bloody, nodular pleural thickening"},
            {"name": "Hepatic hydrothorax", "likelihood": "consider", "key_features": "Right-sided, cirrhosis history"},
        ],
        "follow_up": "Diagnostic thoracentesis if clinically indicated",
    },
    "density_anomaly": {
        "description": "Density anomaly",
        "differentials": [
            {"name": "Soft tissue lesion", "likelihood": "common", "key_features": "Well-defined, homogeneous density"},
            {"name": "Calcification", "likelihood": "common", "key_features": "Very high density (>200 HU)"},
            {"name": "Foreign body", "likelihood": "consider", "key_features": "Metallic density, clinical history"},
        ],
        "follow_up": "Correlate with clinical history and prior imaging",
    },
}


# ---------------------------------------------------------------------------
#  Report data structures
# ---------------------------------------------------------------------------

class FindingReport:
    """Structured report for a single finding."""

    def __init__(
        self,
        finding_id: str,
        location_description: str,
        location_coordinates: Optional[dict] = None,
        morphology: Optional[dict] = None,
        severity: str = "mild",
        confidence: float = 0.5,
        confidence_decomposition: Optional[dict] = None,
        differential_diagnosis: Optional[list[dict]] = None,
        clinical_correlation: str = "",
        visual_reference_slices: Optional[list[int]] = None,
        why_flagged: str = "",
        contributing_features: Optional[list[str]] = None,
    ):
        self.finding_id = finding_id
        self.location_description = location_description
        self.location_coordinates = location_coordinates or {}
        self.morphology = morphology or {}
        self.severity = severity
        self.confidence = confidence
        self.confidence_decomposition = confidence_decomposition or {}
        self.differential_diagnosis = differential_diagnosis or []
        self.clinical_correlation = clinical_correlation
        self.visual_reference_slices = visual_reference_slices or []
        self.why_flagged = why_flagged
        self.contributing_features = contributing_features or []

    def to_dict(self) -> dict:
        return {
            "finding_id": self.finding_id,
            "location": self.location_description,
            "location_coordinates": self.location_coordinates,
            "morphology": self.morphology,
            "severity": self.severity,
            "severity_info": SEVERITY_SCALE.get(self.severity, SEVERITY_SCALE["mild"]),
            "confidence": self.confidence,
            "confidence_pct": f"{self.confidence * 100:.0f}%",
            "confidence_decomposition": self.confidence_decomposition,
            "differential_diagnosis": self.differential_diagnosis,
            "clinical_correlation": self.clinical_correlation,
            "visual_reference_slices": self.visual_reference_slices,
            "explainability": {
                "why_flagged": self.why_flagged,
                "contributing_features": self.contributing_features,
            },
        }


class ExplainableReport:
    """Complete structured medical analysis report."""

    def __init__(self):
        self.scan_overview: dict = {}
        self.data_quality: dict = {}
        self.anatomical_inventory: list[dict] = []
        self.findings: list[FindingReport] = []
        self.summary: str = ""
        self.recommendations: list[str] = []
        self.limitations: list[str] = []
        self.generated_at: str = datetime.datetime.utcnow().isoformat()

    def to_dict(self) -> dict:
        return {
            "scan_overview": self.scan_overview,
            "data_quality": self.data_quality,
            "anatomical_inventory": self.anatomical_inventory,
            "findings": [f.to_dict() for f in self.findings],
            "summary": self.summary,
            "recommendations": self.recommendations,
            "limitations": self.limitations,
            "generated_at": self.generated_at,
            "disclaimer": (
                "This report is generated by an AI system and is intended for "
                "research and educational purposes only. All findings must be "
                "reviewed and confirmed by a qualified radiologist before any "
                "clinical decision-making."
            ),
        }


# ---------------------------------------------------------------------------
#  Report generation service
# ---------------------------------------------------------------------------

class ExplainableReportService:
    """Generates structured medical analysis reports."""

    def generate_report(
        self,
        scan_context: dict,
        volume_context: Optional[dict],
        analysis_results: Optional[list[dict]],
        data_quality: Optional[dict] = None,
        segmentation_masks: Optional[dict] = None,
        voxel_spacing: Optional[np.ndarray] = None,
    ) -> ExplainableReport:
        """
        Generate a complete explainable medical report.

        Args:
            scan_context: metadata about the scan (modality, body_part, etc.)
            volume_context: volume dimensions, HU range, spacing
            analysis_results: list of analysis results with findings
            data_quality: VolumeProcessor.assess_data_quality() output
            segmentation_masks: tissue segmentation masks
            voxel_spacing: [z, y, x] in mm
        """
        report = ExplainableReport()

        # ── 1. Scan Overview ──────────────────────────────────
        report.scan_overview = self._build_scan_overview(scan_context, volume_context)

        # ── 2. Data Quality ───────────────────────────────────
        report.data_quality = data_quality or {"quality_grade": "unknown"}

        # ── 3. Anatomical Inventory ───────────────────────────
        if segmentation_masks and voxel_spacing is not None:
            report.anatomical_inventory = self._build_anatomical_inventory(
                segmentation_masks, voxel_spacing,
            )

        # ── 4. Findings ──────────────────────────────────────
        if analysis_results:
            report.findings = self._build_findings(
                analysis_results, scan_context, volume_context, voxel_spacing,
            )

        # ── 5. Summary & Recommendations ─────────────────────
        report.summary = self._build_summary(report, scan_context)
        report.recommendations = self._build_recommendations(report)
        report.limitations = self._build_limitations(report)

        return report

    def _build_scan_overview(self, scan_ctx: dict, vol_ctx: Optional[dict]) -> dict:
        overview = {
            "modality": scan_ctx.get("modality", "Unknown"),
            "body_region": scan_ctx.get("body_part", "Unknown"),
            "study_description": scan_ctx.get("study_description", "Not specified"),
            "patient_id": scan_ctx.get("patient_id", "Anonymous"),
        }

        if vol_ctx:
            dims = vol_ctx.get("dimensions", {})
            spacing = vol_ctx.get("voxel_spacing", {})
            overview.update({
                "volume_dimensions": f"{dims.get('x', '?')} × {dims.get('y', '?')} × {dims.get('z', '?')}",
                "voxel_spacing_mm": f"{spacing.get('x', '?'):.2f} × {spacing.get('y', '?'):.2f} × {spacing.get('z', '?'):.2f}",
                "hu_range": f"{vol_ctx.get('hu_min', '?'):.0f} to {vol_ctx.get('hu_max', '?'):.0f} HU",
            })

        return overview

    def _build_anatomical_inventory(
        self,
        masks: dict[str, np.ndarray],
        voxel_spacing: np.ndarray,
    ) -> list[dict]:
        """Build per-tissue statistics with volume measurements."""
        from app.core.volume_processor import VolumeProcessor
        vp = VolumeProcessor()

        inventory = []
        for tissue_name, mask in masks.items():
            voxel_count = int((mask > 0.5).sum())
            if voxel_count < 10:
                continue

            volume_ml = vp.compute_volume_ml(mask, voxel_spacing)

            entry = {
                "tissue": tissue_name.replace("_", " ").title(),
                "voxel_count": voxel_count,
                "volume_ml": round(volume_ml, 1),
                "volume_display": f"{volume_ml:.1f} mL" if volume_ml >= 1 else f"{volume_ml*1000:.0f} µL",
                "fraction_pct": round(voxel_count / mask.size * 100, 2),
            }

            # Symmetry analysis for bilateral structures
            if "lung" in tissue_name.lower() or "fat" in tissue_name.lower():
                mid_x = mask.shape[2] // 2
                left_vol = float((mask[:, :, :mid_x] > 0.5).sum())
                right_vol = float((mask[:, :, mid_x:] > 0.5).sum())
                total = left_vol + right_vol
                if total > 0:
                    entry["symmetry_ratio"] = round(left_vol / (right_vol + 1e-8), 2)
                    entry["symmetry_note"] = (
                        "Symmetric" if 0.8 <= left_vol / (right_vol + 1e-8) <= 1.2
                        else "Asymmetric — clinical correlation advised"
                    )

            inventory.append(entry)

        return inventory

    def _build_findings(
        self,
        analysis_results: list[dict],
        scan_ctx: dict,
        vol_ctx: Optional[dict],
        voxel_spacing: Optional[np.ndarray],
    ) -> list[FindingReport]:
        """Convert raw analysis anomalies into structured finding reports."""
        findings: list[FindingReport] = []

        for analysis in analysis_results:
            raw_findings = analysis.get("findings", {})
            if isinstance(raw_findings, dict):
                anomalies = raw_findings.get("anomalies", [])
            elif isinstance(raw_findings, list):
                anomalies = raw_findings
            else:
                continue

            for i, anomaly in enumerate(anomalies):
                finding_id = f"F{len(findings) + 1}"

                # Location
                location = anomaly.get("location", {})
                region = anomaly.get("region", "Unknown region")
                loc_desc = ANATOMICAL_REGIONS.get(region, region.replace("_", " ").title())

                # Morphology
                morphology = {}
                if "size_mm" in anomaly:
                    morphology["size_mm"] = anomaly["size_mm"]
                    morphology["size_display"] = f"{anomaly['size_mm']:.1f} mm"
                if "mean_hu" in anomaly:
                    morphology["density_hu"] = anomaly["mean_hu"]
                    morphology["density_display"] = f"{anomaly['mean_hu']:.0f} HU"

                # Severity
                severity = anomaly.get("severity", "mild")

                # Confidence
                confidence = float(anomaly.get("confidence", 0.5))

                # Confidence decomposition
                conf_decomp = {}
                if "reconstruction_score" in anomaly:
                    conf_decomp["reconstruction_anomaly"] = anomaly["reconstruction_score"]
                if "density_score" in anomaly:
                    conf_decomp["density_deviation"] = anomaly["density_score"]
                if "graph_context_score" in anomaly:
                    conf_decomp["anatomical_context"] = anomaly["graph_context_score"]

                # Differential diagnosis
                diff_dx = self._get_differential_diagnosis(anomaly, severity)

                # Why flagged
                why_flagged = self._explain_why_flagged(anomaly, confidence)
                contributing = anomaly.get("contributing_features", [])
                if not contributing:
                    contributing = self._infer_contributing_features(anomaly)

                # Clinical correlation
                clinical = self._suggest_clinical_correlation(anomaly, severity, scan_ctx)

                # Visual reference
                ref_slices = []
                if location and "z" in location:
                    center_z = int(location["z"])
                    ref_slices = [max(0, center_z - 2), center_z, center_z + 2]

                finding = FindingReport(
                    finding_id=finding_id,
                    location_description=loc_desc,
                    location_coordinates=location,
                    morphology=morphology,
                    severity=severity,
                    confidence=confidence,
                    confidence_decomposition=conf_decomp,
                    differential_diagnosis=diff_dx,
                    clinical_correlation=clinical,
                    visual_reference_slices=ref_slices,
                    why_flagged=why_flagged,
                    contributing_features=contributing,
                )
                findings.append(finding)

        return findings

    def _get_differential_diagnosis(self, anomaly: dict, severity: str) -> list[dict]:
        """Look up differential diagnosis based on anomaly characteristics."""
        region = anomaly.get("region", "").lower()
        desc = anomaly.get("description", "").lower()

        # Match to a differential diagnosis category
        for key, ddx in DIFFERENTIAL_DIAGNOSIS.items():
            if key.replace("_", " ") in desc or key.replace("_", " ") in region:
                return ddx["differentials"]

        # Default: density anomaly
        if "density" in desc or severity in ("moderate", "severe"):
            return DIFFERENTIAL_DIAGNOSIS["density_anomaly"]["differentials"]

        return []

    def _explain_why_flagged(self, anomaly: dict, confidence: float) -> str:
        """Generate human-readable explanation for why this was flagged."""
        reasons = []

        desc = anomaly.get("description", "")
        if desc:
            reasons.append(f"AI detected: {desc}")

        if anomaly.get("reconstruction_score", 0) > 0.5:
            reasons.append("High reconstruction error indicates unusual tissue pattern")
        if anomaly.get("density_score", 0) > 0.5:
            reasons.append("Density deviates significantly from expected normal range")
        if anomaly.get("graph_context_score", 0) > 0.5:
            reasons.append("Anatomical context analysis shows abnormal spatial relationships")

        if "mean_hu" in anomaly:
            reasons.append(f"Region has mean density of {anomaly['mean_hu']:.0f} HU")

        if not reasons:
            reasons.append("Statistical deviation from normal atlas reference detected")

        return " | ".join(reasons)

    def _infer_contributing_features(self, anomaly: dict) -> list[str]:
        """Infer which features contributed to the detection."""
        features = []
        if anomaly.get("reconstruction_score", 0) > 0.3:
            features.append("Reconstruction error (autoencoder)")
        if anomaly.get("density_score", 0) > 0.3:
            features.append("Density deviation from atlas")
        if anomaly.get("graph_context_score", 0) > 0.3:
            features.append("Graph-based anatomical context")
        if anomaly.get("mean_hu") is not None:
            features.append("Hounsfield unit analysis")
        if not features:
            features.append("Statistical z-score analysis")
        return features

    def _suggest_clinical_correlation(
        self, anomaly: dict, severity: str, scan_ctx: dict,
    ) -> str:
        """Suggest clinical follow-up based on finding."""
        suggestions = []

        if severity in ("severe", "critical"):
            suggestions.append("Urgent radiologist review recommended")
        elif severity == "moderate":
            suggestions.append("Radiologist review advised")

        modality = scan_ctx.get("modality", "")
        if modality == "CT" and "nodule" in anomaly.get("description", "").lower():
            suggestions.append("Consider Fleischner Society guidelines for pulmonary nodule management")

        if not suggestions:
            suggestions.append("Correlate with clinical history and prior imaging if available")

        return ". ".join(suggestions)

    def _build_summary(self, report: ExplainableReport, scan_ctx: dict) -> str:
        """Generate overall impression in medical language."""
        modality = scan_ctx.get("modality", "imaging")
        body_part = scan_ctx.get("body_part", "scanned region")

        n_findings = len(report.findings)
        if n_findings == 0:
            return (
                f"{modality} study of the {body_part}: "
                "No significant abnormalities detected by AI analysis. "
                "Normal anatomical structures are identified."
            )

        # Count by severity
        severity_counts: dict[str, int] = {}
        for f in report.findings:
            sev = f.severity
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

        parts = [f"{modality} study of the {body_part}:"]

        if severity_counts.get("critical", 0) > 0:
            parts.append(f"{severity_counts['critical']} critical finding(s) requiring urgent attention.")
        if severity_counts.get("severe", 0) > 0:
            parts.append(f"{severity_counts['severe']} severe finding(s).")
        if severity_counts.get("moderate", 0) > 0:
            parts.append(f"{severity_counts['moderate']} moderate finding(s).")
        if severity_counts.get("mild", 0) > 0:
            parts.append(f"{severity_counts['mild']} mild finding(s).")

        parts.append("See individual finding reports for detailed analysis.")

        return " ".join(parts)

    def _build_recommendations(self, report: ExplainableReport) -> list[str]:
        recs = []
        has_critical = any(f.severity in ("critical", "severe") for f in report.findings)

        if has_critical:
            recs.append("Priority: Urgent radiologist review for critical/severe findings")

        if report.findings:
            recs.append("Correlate AI findings with clinical presentation and patient history")
            recs.append("Consider follow-up imaging if findings are new or changed")

        recs.append("This AI analysis does not replace professional radiological interpretation")
        return recs

    def _build_limitations(self, report: ExplainableReport) -> list[str]:
        limitations = [
            "AI model has not been validated on all scanner manufacturers and protocols",
            "Small or subtle findings may be below detection threshold",
            "Motion artifacts may produce false positive findings",
        ]

        quality_grade = report.data_quality.get("quality_grade", "unknown")
        if quality_grade in ("poor", "acceptable"):
            limitations.append(
                f"Input data quality is rated '{quality_grade}' which may affect analysis accuracy"
            )

        return limitations

    # ── PDF Export ─────────────────────────────────────────────

    def export_pdf(self, report: ExplainableReport, output_path: str) -> str:
        """Export the report as a PDF document using reportlab."""
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import mm
            from reportlab.lib.colors import HexColor
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                HRFlowable,
            )
        except ImportError:
            logger.warning("reportlab not installed, PDF export unavailable")
            return ""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(
            str(path), pagesize=A4,
            topMargin=20 * mm, bottomMargin=20 * mm,
            leftMargin=15 * mm, rightMargin=15 * mm,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle", parent=styles["Title"],
            fontSize=18, spaceAfter=12,
            textColor=HexColor("#1e293b"),
        )
        heading_style = ParagraphStyle(
            "SectionHead", parent=styles["Heading2"],
            fontSize=14, spaceAfter=8, spaceBefore=16,
            textColor=HexColor("#334155"),
        )
        body_style = ParagraphStyle(
            "ReportBody", parent=styles["Normal"],
            fontSize=10, spaceAfter=6, leading=14,
        )
        finding_style = ParagraphStyle(
            "FindingStyle", parent=styles["Normal"],
            fontSize=10, spaceAfter=4, leftIndent=10,
        )
        disclaimer_style = ParagraphStyle(
            "Disclaimer", parent=styles["Normal"],
            fontSize=8, textColor=HexColor("#94a3b8"),
            spaceAfter=6, spaceBefore=12,
        )

        elements = []

        # Title
        elements.append(Paragraph("MedSpatial AI — Medical Analysis Report", title_style))
        elements.append(Spacer(1, 6))
        elements.append(HRFlowable(width="100%", color=HexColor("#e2e8f0")))
        elements.append(Spacer(1, 10))

        # Scan Overview
        overview = report.scan_overview
        elements.append(Paragraph("1. Scan Overview", heading_style))
        for key, val in overview.items():
            label = key.replace("_", " ").title()
            elements.append(Paragraph(f"<b>{label}</b>: {val}", body_style))

        # Data Quality
        elements.append(Paragraph("2. Data Quality", heading_style))
        grade = report.data_quality.get("quality_grade", "unknown")
        elements.append(Paragraph(f"<b>Quality Grade</b>: {grade.upper()}", body_style))
        if "noise_level_hu" in report.data_quality:
            elements.append(Paragraph(
                f"Noise Level: {report.data_quality['noise_level_hu']:.1f} HU | "
                f"Dynamic Range: {report.data_quality.get('dynamic_range_hu', 0):.0f} HU",
                body_style,
            ))

        # Anatomical Inventory
        if report.anatomical_inventory:
            elements.append(Paragraph("3. Anatomical Inventory", heading_style))
            table_data = [["Tissue", "Volume", "Fraction"]]
            for inv in report.anatomical_inventory:
                table_data.append([
                    inv["tissue"],
                    inv.get("volume_display", "N/A"),
                    f"{inv.get('fraction_pct', 0):.1f}%",
                ])
            t = Table(table_data, colWidths=[150, 100, 80])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#1e293b")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(t)

        # Findings
        elements.append(Paragraph("4. Findings", heading_style))
        if not report.findings:
            elements.append(Paragraph("No significant findings detected.", body_style))
        else:
            for f in report.findings:
                sev_info = SEVERITY_SCALE.get(f.severity, SEVERITY_SCALE["mild"])
                elements.append(Paragraph(
                    f"<b>[{f.finding_id}]</b> {f.location_description} — "
                    f"<font color='{sev_info['color']}'><b>{sev_info['label']}</b></font> "
                    f"(Confidence: {f.confidence * 100:.0f}%)",
                    body_style,
                ))
                if f.morphology:
                    morph_parts = []
                    if "size_display" in f.morphology:
                        morph_parts.append(f"Size: {f.morphology['size_display']}")
                    if "density_display" in f.morphology:
                        morph_parts.append(f"Density: {f.morphology['density_display']}")
                    if morph_parts:
                        elements.append(Paragraph(" | ".join(morph_parts), finding_style))

                elements.append(Paragraph(f"<i>Why flagged:</i> {f.why_flagged}", finding_style))

                if f.differential_diagnosis:
                    ddx_text = ", ".join(d["name"] for d in f.differential_diagnosis[:3])
                    elements.append(Paragraph(f"<i>Differential:</i> {ddx_text}", finding_style))

                if f.clinical_correlation:
                    elements.append(Paragraph(
                        f"<i>Clinical correlation:</i> {f.clinical_correlation}", finding_style,
                    ))

                elements.append(Spacer(1, 6))

        # Summary
        elements.append(Paragraph("5. Summary", heading_style))
        elements.append(Paragraph(report.summary, body_style))

        # Recommendations
        if report.recommendations:
            elements.append(Paragraph("6. Recommendations", heading_style))
            for rec in report.recommendations:
                elements.append(Paragraph(f"• {rec}", body_style))

        # Limitations
        if report.limitations:
            elements.append(Paragraph("7. Limitations", heading_style))
            for lim in report.limitations:
                elements.append(Paragraph(f"• {lim}", body_style))

        # Disclaimer
        elements.append(Spacer(1, 20))
        elements.append(HRFlowable(width="100%", color=HexColor("#e2e8f0")))
        report_dict = report.to_dict()
        elements.append(Paragraph(report_dict["disclaimer"], disclaimer_style))
        elements.append(Paragraph(f"Generated: {report.generated_at}", disclaimer_style))

        doc.build(elements)
        logger.info(f"PDF report saved: {output_path}")
        return str(path)
