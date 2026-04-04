"""
MedSpatial AI — Layer Dissector
Decomposes 3D medical volumes into tissue layers (bone, soft tissue, air, vessels)
using Hounsfield Unit thresholding refined by a learned neural network.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import ndimage
from typing import Optional
from loguru import logger


class LayerRefinementNet(nn.Module):
    """
    CNN that refines HU-based tissue masks using learned features.
    Supports both 2D and 3D inputs automatically.
    """

    def __init__(self, num_layers: int = 8, is_3d: bool = True):
        super().__init__()
        self.num_layers = num_layers
        self.is_3d = is_3d

        # Takes volume (1 ch) + initial masks (num_layers ch)
        in_ch = 1 + num_layers

        if is_3d:
            self.net = nn.Sequential(
                nn.Conv3d(in_ch, 32, kernel_size=3, padding=1),
                nn.BatchNorm3d(32),
                nn.GELU(),
                nn.Conv3d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm3d(64),
                nn.GELU(),
                nn.Conv3d(64, 64, kernel_size=3, padding=1, groups=4),
                nn.BatchNorm3d(64),
                nn.GELU(),
                nn.Conv3d(64, 32, kernel_size=3, padding=1),
                nn.BatchNorm3d(32),
                nn.GELU(),
                nn.Conv3d(32, num_layers, kernel_size=1),
            )
        else:
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=4),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, num_layers, kernel_size=1),
            )

    def forward(self, volume: torch.Tensor, initial_masks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            volume: (B, 1, [D,] H, W) - 3D or 4D tensor
            initial_masks: (B, num_layers, [D,] H, W)
        Returns:
            refined_masks: (B, num_layers, [D,] H, W) with softmax probabilities
        """
        x = torch.cat([volume, initial_masks], dim=1)
        logits = self.net(x)
        return F.softmax(logits, dim=1)


class LayerDissector:
    """
    Decomposes 2D/3D medical images/volumes into tissue layers using HU thresholds + optional neural refinement.

    Comprehensive tissue layers (Hounsfield Units):
        0 - Air/Background:    HU < -500
        1 - Lung:              -500 ≤ HU < -100
        2 - Fat:               -100 ≤ HU < -30
        3 - Soft Tissue/Water: -30 ≤ HU < 100
        4 - Blood/Muscle:      100 ≤ HU < 200
        5 - Bone:              200 ≤ HU < 3000
        6 - Metal/Contrast:    3000 ≤ HU < 5000
        7 - Hyperdense:        HU ≥ 5000
    """

    LAYER_DEFINITIONS = {
        "air": {
            "index": 0, "hu_min": -1024.0, "hu_max": -500.0,
            "color": [0.2, 0.2, 0.8, 0.3], "description": "Air and background"
        },
        "lung": {
            "index": 1, "hu_min": -500.0, "hu_max": -100.0,
            "color": [0.3, 0.6, 0.9, 0.4], "description": "Lung parenchyma"
        },
        "fat": {
            "index": 2, "hu_min": -100.0, "hu_max": -30.0,
            "color": [0.9, 0.8, 0.6, 0.5], "description": "Fat and adipose tissue"
        },
        "soft_tissue": {
            "index": 3, "hu_min": -30.0, "hu_max": 100.0,
            "color": [0.9, 0.7, 0.6, 0.6], "description": "Soft tissue and water"
        },
        "blood_muscle": {
            "index": 4, "hu_min": 100.0, "hu_max": 200.0,
            "color": [0.8, 0.4, 0.4, 0.7], "description": "Blood vessels and muscle"
        },
        "bone": {
            "index": 5, "hu_min": 200.0, "hu_max": 3000.0,
            "color": [0.95, 0.95, 0.85, 0.9], "description": "Bone and calcifications"
        },
        "contrast": {
            "index": 6, "hu_min": 3000.0, "hu_max": 5000.0,
            "color": [1.0, 1.0, 1.0, 1.0], "description": "Contrast agents and metal"
        },
        "hyperdense": {
            "index": 7, "hu_min": 5000.0, "hu_max": 10000.0,
            "color": [0.5, 0.5, 0.5, 1.0], "description": "Hyperdense materials"
        },
    }

    # Specialized tissue types for different modalities
    MODALITY_SPECIFIC_LAYERS = {
        "ct_chest": ["air", "lung", "fat", "soft_tissue", "blood_muscle", "bone", "contrast"],
        "ct_abdomen": ["air", "fat", "soft_tissue", "blood_muscle", "bone", "contrast"],
        "ct_head": ["air", "fat", "soft_tissue", "bone", "contrast"],
        "mri_t1": ["air", "fat", "soft_tissue", "bone"],  # Simplified for MRI
        "mri_t2": ["air", "fat", "soft_tissue", "bone"],
        "xray": ["air", "soft_tissue", "bone"],  # Simplified for X-ray
    }

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        # Initialize both 2D and 3D networks
        self.refinement_net_3d = LayerRefinementNet(num_layers=len(self.LAYER_DEFINITIONS), is_3d=True)
        self.refinement_net_2d = LayerRefinementNet(num_layers=len(self.LAYER_DEFINITIONS), is_3d=False)
        self.refinement_net_3d.to(self.device)
        self.refinement_net_2d.to(self.device)
        self.refinement_net_3d.eval()
        self.refinement_net_2d.eval()

    def _detect_dimensions(self, volume: np.ndarray) -> tuple[bool, tuple]:
        """Detect if volume is 2D or 3D and return shape info."""
        if volume.ndim == 2:
            return False, volume.shape
        elif volume.ndim == 3:
            return True, volume.shape
        else:
            raise ValueError(f"Unsupported volume dimensions: {volume.ndim}D")

    def threshold_decomposition(
        self, volume: np.ndarray, modality: str = "ct_chest"
    ) -> dict[str, np.ndarray]:
        """
        Decompose volume/image into binary masks using HU thresholds.

        Args:
            volume: 2D or 3D numpy array in Hounsfield Units
            modality: Imaging modality ('ct_chest', 'ct_abdomen', 'mri_t1', etc.)

        Returns:
            dict mapping layer name → binary mask (same shape as volume)
        """
        is_3d, shape = self._detect_dimensions(volume)
        logger.debug(f"Decomposing {'3D' if is_3d else '2D'} volume with shape {shape}, modality: {modality}")

        # Get relevant layers for this modality
        relevant_layers = self.MODALITY_SPECIFIC_LAYERS.get(modality, list(self.LAYER_DEFINITIONS.keys()))

        masks = {}
        for name in relevant_layers:
            if name not in self.LAYER_DEFINITIONS:
                continue

            defn = self.LAYER_DEFINITIONS[name]
            mask = ((volume >= defn["hu_min"]) & (volume < defn["hu_max"])).astype(np.float32)

            # Clean up: remove tiny isolated regions
            min_region_size = 50 if is_3d else 10  # Smaller threshold for 2D
            if mask.sum() > min_region_size:
                # Use appropriate labeling function for 2D/3D
                if is_3d:
                    labeled, num_feat = ndimage.label(mask)
                else:
                    labeled, num_feat = ndimage.label(mask, structure=np.ones((3, 3)))

                if num_feat > 1:
                    sizes = ndimage.sum(mask, labeled, range(1, num_feat + 1))
                    # Keep components larger than 1% of the biggest
                    max_size = max(sizes)
                    for i, size in enumerate(sizes):
                        if size < max_size * 0.01:
                            mask[labeled == (i + 1)] = 0

                # Smooth boundaries (use 2D filter for 2D data)
                if is_3d:
                    mask = ndimage.gaussian_filter(mask, sigma=0.5)
                else:
                    mask = ndimage.gaussian_filter(mask, sigma=0.5, mode='nearest')
                mask = (mask > 0.5).astype(np.float32)

            masks[name] = mask

        logger.debug(f"Generated {len(masks)} tissue masks for {modality}")
        return masks

    def refine_with_network(
        self,
        volume: np.ndarray,
        initial_masks: dict[str, np.ndarray],
        modality: str = "ct_chest",
    ) -> dict[str, np.ndarray]:
        """
        Use the refinement network to improve boundary delineation.

        Args:
            volume: 2D or 3D HU volume/image
            initial_masks: dict of HU-threshold masks
            modality: Imaging modality
        """
        is_3d, shape = self._detect_dimensions(volume)
        logger.debug(f"Refining {'3D' if is_3d else '2D'} masks with neural network")

        # Get relevant layers for this modality
        relevant_layers = self.MODALITY_SPECIFIC_LAYERS.get(modality, list(self.LAYER_DEFINITIONS.keys()))

        # Prepare input tensors
        if is_3d:
            vol_tensor = torch.from_numpy(volume).float().unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)
        else:
            vol_tensor = torch.from_numpy(volume).float().unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

        # Stack masks in layer order, padding to full layer count
        mask_list = []
        for name in self.LAYER_DEFINITIONS.keys():
            mask = initial_masks.get(name, np.zeros_like(volume))
            mask_list.append(mask)
        masks_tensor = torch.from_numpy(np.stack(mask_list)).float().unsqueeze(0)  # (1,N,[D,]H,W)

        # Downsample if too large for GPU
        original_shape = vol_tensor.shape[2:]
        max_dim = 96
        if max(original_shape) > max_dim:
            scale_factors = [max_dim / s for s in original_shape]
            if is_3d:
                vol_small = F.interpolate(vol_tensor, scale_factor=scale_factors, mode="trilinear", align_corners=False)
                masks_small = F.interpolate(masks_tensor, scale_factor=scale_factors, mode="trilinear", align_corners=False)
            else:
                vol_small = F.interpolate(vol_tensor, scale_factor=scale_factors, mode="bilinear", align_corners=False)
                masks_small = F.interpolate(masks_tensor, scale_factor=scale_factors, mode="bilinear", align_corners=False)
        else:
            vol_small = vol_tensor
            masks_small = masks_tensor

        # Run refinement with appropriate network
        with torch.no_grad():
            vol_small = vol_small.to(self.device)
            masks_small = masks_small.to(self.device)

            if is_3d:
                refined = self.refinement_net_3d(vol_small, masks_small)
            else:
                refined = self.refinement_net_2d(vol_small, masks_small)

            # Upsample back
            if max(original_shape) > max_dim:
                if is_3d:
                    refined = F.interpolate(refined, size=original_shape, mode="trilinear", align_corners=False)
                else:
                    refined = F.interpolate(refined, size=original_shape, mode="bilinear", align_corners=False)

        refined_np = refined.cpu().numpy()[0]  # (num_layers, [D,] H, W)

        # Convert back to dict
        refined_masks = {}
        for i, name in enumerate(relevant_layers):
            refined_masks[name] = refined_np[i]

        return refined_masks

    def decompose(
        self, volume: np.ndarray, use_refinement: bool = True, modality: str = "ct_chest"
    ) -> dict[str, dict]:
        """
        Full layer decomposition pipeline for 2D/3D medical images.

        Args:
            volume: 2D or 3D HU volume/image
            use_refinement: whether to use neural refinement
            modality: imaging modality ('ct_chest', 'ct_abdomen', 'mri_t1', etc.)

        Returns:
            dict mapping layer name → {mask, volume_fraction, voxel_count, color, hu_stats}
        """
        is_3d, shape = self._detect_dimensions(volume)
        logger.info(f"Decomposing {'3D' if is_3d else '2D'} {modality} image with shape {shape}")

        # Step 1: HU threshold decomposition
        initial_masks = self.threshold_decomposition(volume, modality)

        # Step 2: Optional neural refinement
        if use_refinement:
            try:
                masks = self.refine_with_network(volume, initial_masks, modality)
                logger.debug("Neural refinement completed")
            except Exception as e:
                logger.warning(f"Neural refinement failed: {e}, using threshold masks")
                masks = initial_masks
        else:
            masks = initial_masks

        # Step 3: Compute statistics per layer
        total_voxels = volume.size
        results = {}

        for name, mask in masks.items():
            binary_mask = (mask > 0.5).astype(np.float32)
            voxel_count = int(binary_mask.sum())
            masked_values = volume[binary_mask > 0.5]

            results[name] = {
                "mask": binary_mask,
                "voxel_count": voxel_count,
                "volume_fraction": float(voxel_count / total_voxels),
                "color": self.LAYER_DEFINITIONS[name]["color"],
                "description": self.LAYER_DEFINITIONS[name]["description"],
                "hu_stats": {
                    "mean": float(masked_values.mean()) if len(masked_values) > 0 else 0.0,
                    "std": float(masked_values.std()) if len(masked_values) > 0 else 0.0,
                    "min": float(masked_values.min()) if len(masked_values) > 0 else 0.0,
                    "max": float(masked_values.max()) if len(masked_values) > 0 else 0.0,
                },
            }

        logger.info(f"Layer decomposition complete: {len(results)} layers identified")
        return results

    def decompose_without_images(
        self, shape: tuple, tissue_type: str = "chest", modality: str = "ct_chest"
    ) -> dict[str, dict]:
        """
        Generate synthetic layer decomposition without actual medical images.
        Creates anatomically plausible synthetic volumes/images for demonstration.

        Args:
            shape: (H, W) for 2D or (D, H, W) for 3D
            tissue_type: 'chest', 'head', 'abdomen', 'extremity', 'spine'
            modality: 'ct_chest', 'ct_abdomen', 'mri_t1', 'xray', etc.
        """
        is_3d = len(shape) == 3
        logger.info(f"Generating synthetic {'3D' if is_3d else '2D'} {modality} decomposition for {tissue_type} with shape {shape}")

        if is_3d:
            D, H, W = shape
            volume = np.zeros(shape, dtype=np.float32)
            z, y, x = np.ogrid[:D, :H, :W]
            cz, cy, cx = D // 2, H // 2, W // 2
        else:
            H, W = shape
            volume = np.zeros(shape, dtype=np.float32)
            y, x = np.ogrid[:H, :W]
            cy, cx = H // 2, W // 2

        # Generate synthetic anatomy based on tissue type and modality
        if tissue_type == "chest" and modality.startswith("ct"):
            logger.debug("Generating synthetic CT chest anatomy")
            if is_3d:
                # Outer body contour (soft tissue) - 3D ellipsoid
                body = (((y - cy) ** 2 / (cy * 0.9) ** 2 +
                         (x - cx) ** 2 / (cx * 0.8) ** 2 +
                         (z - cz) ** 2 / (cz * 0.8) ** 2) < 1)
                volume[body] = 40  # soft tissue HU

                # Lung fields - 3D ellipsoids
                left_lung = (((y - cy) ** 2 / (cy * 0.4) ** 2 +
                             (x - cx + cx * 0.3) ** 2 / (cx * 0.3) ** 2 +
                             (z - cz) ** 2 / (cz * 0.6) ** 2) < 1)
                right_lung = (((y - cy) ** 2 / (cy * 0.4) ** 2 +
                              (x - cx - cx * 0.3) ** 2 / (cx * 0.3) ** 2 +
                              (z - cz) ** 2 / (cz * 0.6) ** 2) < 1)
                volume[left_lung] = -700  # lung tissue HU
                volume[right_lung] = -700

                # Spine - 3D cylinder
                spine_2d = (((y[0] - cy - cy * 0.5) ** 2 / (cy * 0.08) ** 2 +
                            (x[0] - cx) ** 2 / (cx * 0.06) ** 2) < 1)
                spine = np.broadcast_to(spine_2d, (D, H, W))
                volume[spine] = 800  # bone HU

                # Heart - 3D ellipsoid
                heart = (((z - cz) ** 2 / (cz * 0.3) ** 2 +
                         (y - cy + cy * 0.1) ** 2 / (cy * 0.25) ** 2 +
                         (x - cx + cx * 0.15) ** 2 / (cx * 0.2) ** 2) < 1)
                volume[heart] = 45  # blood HU

                # Air outside body
                volume[~body] = -1000
            else:
                # 2D chest slice
                body = (((y - cy) ** 2 / (cy * 0.9) ** 2 + (x - cx) ** 2 / (cx * 0.8) ** 2) < 1)
                volume[body] = 40

                left_lung = (((y - cy) ** 2 / (cy * 0.4) ** 2 + (x - cx + cx * 0.3) ** 2 / (cx * 0.3) ** 2) < 1)
                right_lung = (((y - cy) ** 2 / (cy * 0.4) ** 2 + (x - cx - cx * 0.3) ** 2 / (cx * 0.3) ** 2) < 1)
                volume[left_lung] = -700
                volume[right_lung] = -700

                spine = (((y - cy - cy * 0.5) ** 2 / (cy * 0.08) ** 2 + (x - cx) ** 2 / (cx * 0.06) ** 2) < 1)
                volume[spine] = 800

                volume[~body] = -1000

        elif tissue_type == "head" and modality.startswith("ct"):
            logger.debug("Generating synthetic CT head anatomy")
            if is_3d:
                # Skull - 3D sphere
                skull_outer = ((y - cy) ** 2 + (x - cx) ** 2 + (z - cz) ** 2) < (min(D, H, W) * 0.4) ** 2
                skull_inner = ((y - cy) ** 2 + (x - cx) ** 2 + (z - cz) ** 2) < (min(D, H, W) * 0.35) ** 2
                volume[skull_outer & ~skull_inner] = 1000  # bone
                volume[skull_inner] = 35  # brain tissue
                volume[~skull_outer] = -1000  # air
            else:
                # 2D head slice
                skull_outer = ((y - cy) ** 2 + (x - cx) ** 2) < (min(H, W) * 0.4) ** 2
                skull_inner = ((y - cy) ** 2 + (x - cx) ** 2) < (min(H, W) * 0.35) ** 2
                volume[skull_outer & ~skull_inner] = 1000
                volume[skull_inner] = 35
                volume[~skull_outer] = -1000

        elif tissue_type == "abdomen" and modality.startswith("ct"):
            logger.debug("Generating synthetic CT abdomen anatomy")
            if is_3d:
                # Body contour
                body = (((y - cy) ** 2 / (cy * 0.85) ** 2 +
                         (x - cx) ** 2 / (cx * 0.75) ** 2 +
                         (z - cz) ** 2 / (cz * 0.9) ** 2) < 1)
                volume[body] = 40

                # Liver
                liver = (((z - cz + cz * 0.2) ** 2 / (cz * 0.25) ** 2 +
                         (y - cy + cy * 0.1) ** 2 / (cy * 0.3) ** 2 +
                         (x - cx - cx * 0.2) ** 2 / (cx * 0.25) ** 2) < 1)
                volume[liver] = 60  # liver HU

                # Spine
                spine_2d = (((y[0] - cy - cy * 0.5) ** 2 / (cy * 0.08) ** 2 +
                            (x[0] - cx) ** 2 / (cx * 0.06) ** 2) < 1)
                spine = np.broadcast_to(spine_2d, (D, H, W))
                volume[spine] = 800

                volume[~body] = -1000
            else:
                body = (((y - cy) ** 2 / (cy * 0.85) ** 2 + (x - cx) ** 2 / (cx * 0.75) ** 2) < 1)
                volume[body] = 40

                liver = (((y - cy + cy * 0.1) ** 2 / (cy * 0.3) ** 2 +
                         (x - cx - cx * 0.2) ** 2 / (cx * 0.25) ** 2) < 1)
                volume[liver] = 60

                spine = (((y - cy - cy * 0.5) ** 2 / (cy * 0.08) ** 2 + (x - cx) ** 2 / (cx * 0.06) ** 2) < 1)
                volume[spine] = 800

                volume[~body] = -1000

        elif modality == "xray":
            logger.debug("Generating synthetic X-ray anatomy")
            # Simplified for X-ray (just bones and soft tissue)
            if is_3d:
                body = (((y - cy) ** 2 / (cy * 0.9) ** 2 +
                         (x - cx) ** 2 / (cx * 0.8) ** 2 +
                         (z - cz) ** 2 / (cz * 0.8) ** 2) < 1)
                volume[body] = 50  # soft tissue equivalent

                # Bones
                bones = (((y - cy - cy * 0.5) ** 2 / (cy * 0.08) ** 2 +
                         (x - cx) ** 2 / (cx * 0.06) ** 2) < 1)
                if is_3d:
                    bones = np.broadcast_to(bones, (D, H, W))
                volume[bones] = 800

                volume[~body] = -1000
            else:
                body = (((y - cy) ** 2 / (cy * 0.9) ** 2 + (x - cx) ** 2 / (cx * 0.8) ** 2) < 1)
                volume[body] = 50

                bones = (((y - cy - cy * 0.5) ** 2 / (cy * 0.08) ** 2 + (x - cx) ** 2 / (cx * 0.06) ** 2) < 1)
                volume[bones] = 800

                volume[~body] = -1000

        else:
            logger.debug(f"Generating generic synthetic {tissue_type} anatomy for {modality}")
            # Generic synthetic anatomy
            if is_3d:
                body = (((y - cy) ** 2 / (cy * 0.8) ** 2 +
                         (x - cx) ** 2 / (cx * 0.7) ** 2 +
                         (z - cz) ** 2 / (cz * 0.8) ** 2) < 1)
                volume[body] = 40
                volume[~body] = -1000
            else:
                body = (((y - cy) ** 2 / (cy * 0.8) ** 2 + (x - cx) ** 2 / (cx * 0.7) ** 2) < 1)
                volume[body] = 40
                volume[~body] = -1000

        # Add realistic noise based on modality
        if modality.startswith("ct"):
            noise_level = 5  # CT noise
        elif modality.startswith("mri"):
            noise_level = 2  # MRI noise
        else:
            noise_level = 10  # X-ray noise

        volume += np.random.normal(0, noise_level, shape).astype(np.float32)

        logger.info(f"Synthetic {modality} generation complete for {tissue_type}")
        return self.decompose(volume, use_refinement=False, modality=modality)
