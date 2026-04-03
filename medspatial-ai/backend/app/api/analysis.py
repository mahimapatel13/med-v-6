"""
MedSpatial AI — Analysis API
Endpoints for AI-powered anomaly detection, segmentation, and layer dissection.
Now with retry support, explainable report generation, and PDF export.
"""

import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import Analysis, Scan, ScanStatus, Volume
from app.models.database import get_db
from app.schemas import (
    AnalysisRequest, AnalysisResponse, AnalysisRetryRequest, AnomalyFinding,
)
from app.services.anomaly_service import AnomalyService
from app.services.explainable_report import ExplainableReportService

router = APIRouter(prefix="/api/analysis", tags=["Analysis"])
anomaly_svc = AnomalyService()
report_svc = ExplainableReportService()


async def _run_analysis(scan_id: str, analysis_id: str, analysis_type: str):
    """Background task: run AI analysis on reconstructed volume."""
    from app.models.database import async_session_factory
    import numpy as np

    async with async_session_factory() as db:
        try:
            result = await db.execute(select(Analysis).where(Analysis.id == analysis_id))
            analysis = result.scalar_one_or_none()
            if not analysis:
                return

            result = await db.execute(select(Volume).where(Volume.scan_id == scan_id))
            volume = result.scalar_one_or_none()
            if not volume:
                analysis.status = "failed"
                analysis.error_detail = {"error": "Volume not found"}
                await db.commit()
                return

            # Get scan context for report generation
            result = await db.execute(select(Scan).where(Scan.id == scan_id))
            scan = result.scalar_one_or_none()

            analysis.status = "running"
            await db.commit()

            volume_data = np.load(volume.volume_path)

            all_errors = []
            phases_completed = []

            # ── Anomaly Detection ────────────────────────────
            if analysis_type in ("anomaly", "full"):
                anomaly_result = anomaly_svc.detect_anomalies(volume_data)

                heatmap_path = Path(settings.ANALYSIS_DIR) / f"{analysis_id}_heatmap.npy"
                np.save(str(heatmap_path), anomaly_result["heatmap"])
                analysis.heatmap_path = str(heatmap_path)

                analysis.findings = anomaly_result["findings"]
                analysis.confidence = anomaly_result.get("overall_confidence", 0.0)
                analysis.summary = anomaly_result.get("summary", "Analysis complete.")
                analysis.fallback_used = anomaly_result.get("fallback_used", False)

                all_errors.extend(anomaly_result.get("errors", []))
                phases_completed.extend(anomaly_result.get("phases_completed", []))

            # ── Segmentation ─────────────────────────────────
            if analysis_type in ("segmentation", "full"):
                try:
                    seg_result = anomaly_svc.segment_organs(volume_data)
                    seg_path = Path(settings.ANALYSIS_DIR) / f"{analysis_id}_segmentation.npy"
                    np.save(str(seg_path), seg_result["mask"])
                    analysis.segmentation_mask_path = str(seg_path)
                    phases_completed.append(f"segmentation_{seg_result.get('method', 'unknown')}")
                except Exception as exc:
                    logger.warning(f"Segmentation failed: {exc}")
                    all_errors.append({"phase": "segmentation", "error": str(exc)})

            # ── Explainable Report ────────────────────────────
            try:
                scan_context = {
                    "modality": scan.modality if scan else "",
                    "body_part": scan.body_part if scan else "",
                    "study_description": scan.study_description if scan else "",
                    "patient_id": scan.patient_id if scan else "",
                    "num_slices": scan.num_slices if scan else 0,
                }
                volume_context = {
                    "dimensions": volume.dimensions,
                    "voxel_spacing": volume.voxel_spacing,
                    "hu_min": volume.hu_min,
                    "hu_max": volume.hu_max,
                }

                # Build analysis results list for the report
                analysis_results = []
                if analysis.findings:
                    analysis_results.append({
                        "findings": analysis.findings,
                        "summary": analysis.summary,
                        "confidence": analysis.confidence,
                    })

                # Get voxel spacing as numpy array
                voxel_spacing = None
                if volume.voxel_spacing:
                    vs = volume.voxel_spacing
                    voxel_spacing = np.array([
                        vs.get("x", 1.0), vs.get("y", 1.0), vs.get("z", 1.0)
                    ])

                report = report_svc.generate_report(
                    scan_context=scan_context,
                    volume_context=volume_context,
                    analysis_results=analysis_results,
                    data_quality=volume.data_quality,
                    voxel_spacing=voxel_spacing,
                )

                analysis.report_json = report.to_dict()
                phases_completed.append("explainable_report")

                # PDF export
                try:
                    pdf_path = Path(settings.REPORT_DIR) / f"{analysis_id}_report.pdf"
                    pdf_path.parent.mkdir(parents=True, exist_ok=True)
                    report_svc.export_pdf(report, str(pdf_path))
                    analysis.report_pdf_path = str(pdf_path)
                    phases_completed.append("pdf_export")
                except Exception as pdf_exc:
                    logger.warning(f"PDF export failed: {pdf_exc}")
                    all_errors.append({"phase": "pdf_export", "error": str(pdf_exc)})

            except Exception as report_exc:
                logger.warning(f"Report generation failed: {report_exc}")
                all_errors.append({"phase": "explainable_report", "error": str(report_exc)})

            # ── Save results ─────────────────────────────────
            analysis.error_detail = all_errors if all_errors else None
            analysis.phases_completed = phases_completed
            analysis.status = "completed"
            await db.commit()
            logger.info(f"Analysis {analysis_id} completed: phases={phases_completed}")

        except Exception as exc:
            logger.error(f"Analysis failed: {exc}")
            analysis.status = "failed"
            analysis.error_detail = [{"phase": "global", "error": str(exc)}]
            await db.commit()


@router.post("/run", response_model=AnalysisResponse)
async def run_analysis(
    req: AnalysisRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """Trigger AI analysis on a reconstructed scan."""
    result = await db.execute(select(Scan).where(Scan.id == req.scan_id))
    scan = result.scalar_one_or_none()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found.")

    result = await db.execute(select(Volume).where(Volume.scan_id == req.scan_id))
    volume = result.scalar_one_or_none()
    if not volume:
        raise HTTPException(status_code=409, detail="Scan must be reconstructed before analysis.")

    analysis = Analysis(
        id=str(uuid.uuid4()),
        scan_id=req.scan_id,
        analysis_type=req.analysis_type,
        status="pending",
    )
    db.add(analysis)
    await db.flush()

    background_tasks.add_task(_run_analysis, req.scan_id, analysis.id, req.analysis_type)

    return AnalysisResponse(
        analysis_id=analysis.id,
        scan_id=req.scan_id,
        status="pending",
        analysis_type=req.analysis_type,
    )


@router.post("/retry", response_model=AnalysisResponse)
async def retry_analysis(
    req: AnalysisRetryRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """Retry a failed analysis."""
    result = await db.execute(select(Analysis).where(Analysis.id == req.analysis_id))
    old_analysis = result.scalar_one_or_none()
    if not old_analysis:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    if old_analysis.status not in ("failed", "completed"):
        raise HTTPException(status_code=409, detail=f"Analysis is {old_analysis.status}, cannot retry.")

    # Create new analysis record
    new_analysis = Analysis(
        id=str(uuid.uuid4()),
        scan_id=old_analysis.scan_id,
        analysis_type=old_analysis.analysis_type,
        status="pending",
    )
    db.add(new_analysis)
    await db.flush()

    background_tasks.add_task(
        _run_analysis, old_analysis.scan_id, new_analysis.id, old_analysis.analysis_type,
    )

    return AnalysisResponse(
        analysis_id=new_analysis.id,
        scan_id=old_analysis.scan_id,
        status="pending",
        analysis_type=old_analysis.analysis_type,
    )


@router.get("/results/{scan_id}", response_model=list[AnalysisResponse])
async def get_analysis_results(scan_id: str, db: AsyncSession = Depends(get_db)):
    """Get all analysis results for a scan."""
    result = await db.execute(
        select(Analysis).where(Analysis.scan_id == scan_id).order_by(Analysis.created_at.desc())
    )
    analyses = result.scalars().all()

    responses = []
    for a in analyses:
        findings = None
        if a.findings and isinstance(a.findings, dict) and "anomalies" in a.findings:
            findings = []
            for f in a.findings["anomalies"]:
                try:
                    findings.append(AnomalyFinding(**{
                        k: v for k, v in f.items()
                        if k in AnomalyFinding.model_fields
                    }))
                except Exception:
                    continue

        responses.append(AnalysisResponse(
            analysis_id=a.id,
            scan_id=a.scan_id,
            status=a.status,
            analysis_type=a.analysis_type,
            findings=findings,
            heatmap_url=f"/api/analysis/heatmap/{a.id}" if a.heatmap_path else None,
            segmentation_url=f"/api/analysis/segmentation/{a.id}" if a.segmentation_mask_path else None,
            summary=a.summary,
            confidence=a.confidence,
            error_detail=a.error_detail if isinstance(a.error_detail, list) else None,
            fallback_used=a.fallback_used,
            phases_completed=a.phases_completed if isinstance(a.phases_completed, list) else None,
            report=a.report_json,
            report_pdf_url=f"/api/analysis/report/{a.id}/pdf" if a.report_pdf_path else None,
        ))

    return responses


@router.get("/heatmap/{analysis_id}")
async def get_heatmap(analysis_id: str, db: AsyncSession = Depends(get_db)):
    """Download the 3D anomaly heatmap as a numpy array."""
    result = await db.execute(select(Analysis).where(Analysis.id == analysis_id))
    analysis = result.scalar_one_or_none()
    if not analysis or not analysis.heatmap_path:
        raise HTTPException(status_code=404, detail="Heatmap not found.")

    return FileResponse(analysis.heatmap_path, media_type="application/octet-stream")


@router.get("/segmentation/{analysis_id}")
async def get_segmentation(analysis_id: str, db: AsyncSession = Depends(get_db)):
    """Download the segmentation mask."""
    result = await db.execute(select(Analysis).where(Analysis.id == analysis_id))
    analysis = result.scalar_one_or_none()
    if not analysis or not analysis.segmentation_mask_path:
        raise HTTPException(status_code=404, detail="Segmentation mask not found.")

    return FileResponse(analysis.segmentation_mask_path, media_type="application/octet-stream")


@router.get("/report/{analysis_id}")
async def get_report(analysis_id: str, db: AsyncSession = Depends(get_db)):
    """Get the structured explainable report as JSON."""
    result = await db.execute(select(Analysis).where(Analysis.id == analysis_id))
    analysis = result.scalar_one_or_none()
    if not analysis or not analysis.report_json:
        raise HTTPException(status_code=404, detail="Report not found.")

    return analysis.report_json


@router.get("/report/{analysis_id}/pdf")
async def get_report_pdf(analysis_id: str, db: AsyncSession = Depends(get_db)):
    """Download the analysis report as PDF."""
    result = await db.execute(select(Analysis).where(Analysis.id == analysis_id))
    analysis = result.scalar_one_or_none()
    if not analysis or not analysis.report_pdf_path:
        raise HTTPException(status_code=404, detail="PDF report not found.")

    if not Path(analysis.report_pdf_path).exists():
        raise HTTPException(status_code=404, detail="PDF report file missing.")

    return FileResponse(
        analysis.report_pdf_path,
        media_type="application/pdf",
        filename=f"medspatial_report_{analysis_id[:8]}.pdf",
    )
