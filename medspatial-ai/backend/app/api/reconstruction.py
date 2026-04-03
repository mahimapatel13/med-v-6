"""
MedSpatial AI — 3D Reconstruction API
Endpoints for converting DICOM volumes into 3D meshes with layer separation.
Now uses the 3-phase transformation pipeline with automatic legacy fallback.
"""

import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import Scan, ScanStatus, Volume
from app.models.database import get_db
from app.schemas import (
    ReconstructionRequest, ReconstructionResponse, PhaseInfo,
    SliceRequest, SliceResponse,
)
from app.services.reconstruction_service import ReconstructionService

router = APIRouter(prefix="/api/reconstruction", tags=["Reconstruction"])
recon_svc = ReconstructionService()


async def _run_reconstruction(
    scan_id: str,
    generate_layers: bool,
    decimate_ratio: float,
    smooth_iterations: int,
):
    """Background task: build volume + run 3-phase pipeline."""
    from app.models.database import async_session_factory
    import numpy as np

    async with async_session_factory() as db:
        try:
            result = await db.execute(select(Scan).where(Scan.id == scan_id))
            scan = result.scalar_one_or_none()
            if not scan:
                return

            scan.status = ScanStatus.PROCESSING
            await db.commit()

            # 1. Build 3D volume from DICOM slices
            volume_array, voxel_spacing, diag = recon_svc.build_volume(scan.upload_path)
            volume_path = Path(settings.VOLUME_DIR) / f"{scan_id}.npy"
            volume_path.parent.mkdir(parents=True, exist_ok=True)
            recon_svc.save_volume(volume_array, str(volume_path))

            # Log DICOM diagnostics
            diag_dict = diag.to_dict()
            if diag_dict.get("skipped_files"):
                logger.warning(f"DICOM diagnostics: {diag_dict['success_rate']} files loaded, "
                              f"{len(diag_dict['skipped_files'])} skipped")

            # 2. Run 3-phase transformation pipeline
            mesh_dir = str(Path(settings.MESH_DIR))
            pipeline_result = recon_svc.run_pipeline(
                volume=volume_array,
                voxel_spacing=voxel_spacing,
                scan_id=scan_id,
                output_dir=mesh_dir,
                decimate_ratio=decimate_ratio,
                smooth_iterations=smooth_iterations,
            )

            # 3. Save volume record
            vol = Volume(
                id=str(uuid.uuid4()),
                scan_id=scan_id,
                volume_path=str(volume_path),
                mesh_path=pipeline_result.primary_mesh_path,
                obj_mesh_path=pipeline_result.obj_mesh_path,
                stl_mesh_path=pipeline_result.stl_mesh_path,
                low_poly_mesh_path=pipeline_result.low_poly_mesh_path,
                low_poly_obj_path=pipeline_result.low_poly_obj_path,
                low_poly_stl_path=pipeline_result.low_poly_stl_path,
                dimensions={
                    "x": int(volume_array.shape[0]),
                    "y": int(volume_array.shape[1]),
                    "z": int(volume_array.shape[2]),
                },
                voxel_spacing={
                    "x": float(voxel_spacing[0]),
                    "y": float(voxel_spacing[1]),
                    "z": float(voxel_spacing[2]),
                },
                hu_min=float(volume_array.min()),
                hu_max=float(volume_array.max()),
                pipeline_used=pipeline_result.pipeline_used,
                mesh_quality=pipeline_result.mesh_quality,
                data_quality=pipeline_result.data_quality,
                bone_mesh_path=pipeline_result.layer_mesh_paths.get("bone"),
                soft_tissue_mesh_path=pipeline_result.layer_mesh_paths.get("soft_tissue"),
                air_mesh_path=pipeline_result.layer_mesh_paths.get("air"),
                vessel_mesh_path=pipeline_result.layer_mesh_paths.get("vessel"),
                lung_fat_mesh_path=pipeline_result.layer_mesh_paths.get("lung_fat"),
                layer_obj_paths=pipeline_result.layer_obj_paths if pipeline_result.layer_obj_paths else None,
            )
            db.add(vol)

            if pipeline_result.success:
                scan.status = ScanStatus.RECONSTRUCTED
            else:
                scan.status = ScanStatus.FAILED

            await db.commit()
            logger.info(
                f"Reconstruction complete for scan {scan_id}: "
                f"pipeline={pipeline_result.pipeline_used}, "
                f"phases={[p.phase for p in pipeline_result.phases if p.success]}"
            )

        except Exception as exc:
            logger.error(f"Reconstruction failed for {scan_id}: {exc}")
            scan.status = ScanStatus.FAILED
            await db.commit()


@router.post("/build", response_model=ReconstructionResponse)
async def start_reconstruction(
    req: ReconstructionRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """Trigger 3D reconstruction from uploaded DICOM slices."""
    result = await db.execute(select(Scan).where(Scan.id == req.scan_id))
    scan = result.scalar_one_or_none()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found.")
    if scan.status not in (ScanStatus.UPLOADED, ScanStatus.RECONSTRUCTED):
        raise HTTPException(status_code=409, detail=f"Scan is {scan.status.value}, cannot reconstruct.")

    decimate_ratio = req.decimate_ratio if req.decimate_ratio is not None else settings.MESH_DECIMATE_RATIO
    smooth_iterations = req.smooth_iterations if req.smooth_iterations is not None else settings.MESH_SMOOTH_ITERATIONS

    background_tasks.add_task(
        _run_reconstruction, scan.id, req.generate_layers,
        decimate_ratio, smooth_iterations,
    )

    return ReconstructionResponse(
        scan_id=scan.id,
        volume_id="pending",
        status="processing",
        message="3-phase reconstruction pipeline started.",
    )


@router.get("/status/{scan_id}", response_model=ReconstructionResponse)
async def get_reconstruction_status(scan_id: str, db: AsyncSession = Depends(get_db)):
    """Check reconstruction status and get mesh URLs."""
    result = await db.execute(select(Scan).where(Scan.id == scan_id))
    scan = result.scalar_one_or_none()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found.")

    result = await db.execute(select(Volume).where(Volume.scan_id == scan_id))
    volume = result.scalar_one_or_none()

    layer_urls = None
    layer_obj_urls = None
    if volume:
        layer_urls = {}
        layer_obj_urls = {}
        for layer_name, path_attr in [
            ("bone", volume.bone_mesh_path),
            ("soft_tissue", volume.soft_tissue_mesh_path),
            ("air", volume.air_mesh_path),
            ("vessel", volume.vessel_mesh_path),
            ("lung_fat", volume.lung_fat_mesh_path),
        ]:
            if path_attr:
                layer_urls[layer_name] = f"/api/reconstruction/mesh/{scan_id}/{layer_name}"
                layer_obj_urls[layer_name] = f"/api/reconstruction/mesh/{scan_id}/{layer_name}?format=obj"

    return ReconstructionResponse(
        scan_id=scan_id,
        volume_id=volume.id if volume else "pending",
        status=scan.status.value,
        pipeline_used=volume.pipeline_used if volume else None,
        mesh_url=f"/api/reconstruction/mesh/{scan_id}/primary" if volume and volume.mesh_path else None,
        obj_url=f"/api/reconstruction/mesh/{scan_id}/primary?format=obj" if volume and volume.obj_mesh_path else None,
        stl_url=f"/api/reconstruction/mesh/{scan_id}/primary?format=stl" if volume and volume.stl_mesh_path else None,
        low_poly_url=f"/api/reconstruction/mesh/{scan_id}/low_poly" if volume and volume.low_poly_mesh_path else None,
        low_poly_obj_url=f"/api/reconstruction/mesh/{scan_id}/low_poly?format=obj" if volume and volume.low_poly_obj_path else None,
        low_poly_stl_url=f"/api/reconstruction/mesh/{scan_id}/low_poly?format=stl" if volume and volume.low_poly_stl_path else None,
        layer_urls=layer_urls if layer_urls else None,
        layer_obj_urls=layer_obj_urls if layer_obj_urls else None,
        dimensions=volume.dimensions if volume else None,
        mesh_quality=volume.mesh_quality if volume else None,
        data_quality=volume.data_quality if volume else None,
    )


@router.get("/mesh/{scan_id}/{layer}")
async def get_mesh_file(
    scan_id: str, layer: str,
    format: str = "glb",
    db: AsyncSession = Depends(get_db),
):
    """
    Serve a generated mesh file.

    Query params:
        format: "glb" (default), "obj", or "stl"
    """
    result = await db.execute(select(Volume).where(Volume.scan_id == scan_id))
    volume = result.scalar_one_or_none()
    if not volume:
        raise HTTPException(status_code=404, detail="Volume not found.")

    # Build path map based on format
    if format == "obj":
        path_map = {
            "primary": volume.obj_mesh_path,
            "low_poly": volume.low_poly_obj_path,
        }
        # Add layer OBJ paths
        if volume.layer_obj_paths:
            path_map.update(volume.layer_obj_paths)
        media_type = "text/plain"
        ext = "obj"
    elif format == "stl":
        path_map = {
            "primary": volume.stl_mesh_path,
            "low_poly": volume.low_poly_stl_path,
        }
        media_type = "application/octet-stream"
        ext = "stl"
    else:
        path_map = {
            "primary": volume.mesh_path,
            "low_poly": volume.low_poly_mesh_path,
            "bone": volume.bone_mesh_path,
            "soft_tissue": volume.soft_tissue_mesh_path,
            "air": volume.air_mesh_path,
            "vessel": volume.vessel_mesh_path,
            "lung_fat": volume.lung_fat_mesh_path,
        }
        media_type = "model/gltf-binary"
        ext = "glb"

    mesh_path = path_map.get(layer)
    if not mesh_path or not Path(mesh_path).exists():
        raise HTTPException(status_code=404, detail=f"Mesh '{layer}' ({format}) not found.")

    return FileResponse(
        mesh_path, media_type=media_type,
        filename=f"{scan_id}_{layer}.{ext}",
    )


@router.post("/slice", response_model=SliceResponse)
async def get_slice(req: SliceRequest, db: AsyncSession = Depends(get_db)):
    """Get a 2D slice from the reconstructed volume."""
    result = await db.execute(select(Volume).where(Volume.scan_id == req.scan_id))
    volume = result.scalar_one_or_none()
    if not volume:
        raise HTTPException(status_code=404, detail="Volume not reconstructed yet.")

    slice_data = recon_svc.extract_slice(volume.volume_path, req.axis, req.index)
    return slice_data
