"""Independent parity test for Head CT preprocessing (A2).
Re-implements the training/evaluation preprocessing pipeline independently
and compares tensors against src.preprocess.preprocess_hu_volume_slice (< 1e-5).
"""

import cv2
import numpy as np

from src.config_loader import load_head_config
from src.preprocess import dicom_to_hu, preprocess_hu_volume_slice, read_dicom_bytes
from tests.test_pipeline import create_synthetic_dicom


def _reference_training_preprocess(hu: np.ndarray) -> np.ndarray:
    """Independent reference implementation matching the training/evaluation pipeline."""
    windows = [
        (40.0, 80.0),    # brain
        (80.0, 200.0),   # subdural
        (600.0, 2800.0), # bone
    ]
    chans = []
    for c, w in windows:
        lo = c - w / 2.0
        hi = c + w / 2.0
        clipped = np.clip(hu, lo, hi)
        scaled = (clipped - lo) / (hi - lo)
        chans.append(scaled.astype(np.float32))

    stacked = np.stack(chans, axis=-1)
    u8 = (np.clip(stacked, 0.0, 1.0) * 255.0).astype(np.uint8)
    resized = cv2.resize(u8, (224, 224), interpolation=cv2.INTER_AREA)
    flt = resized.astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normed = (flt - mean) / std
    return np.transpose(normed, (2, 0, 1)).astype(np.float32)


def test_preprocess_parity():
    """Compare preprocess_hu_volume_slice against independent training reference (< 1e-5)."""
    cfg = load_head_config("triase")
    rng = np.random.default_rng(42)

    # Case 1: Synthetic 512x512 gradient + noise HU array
    yy, xx = np.meshgrid(np.linspace(-1000, 1200, 512), np.linspace(-200, 900, 512), indexing="ij")
    hu_grad = (0.5 * yy + 0.5 * xx + rng.normal(0, 15.0, size=(512, 512))).astype(np.float32)

    ref_t1 = _reference_training_preprocess(hu_grad)
    app_t1, disp_1 = preprocess_hu_volume_slice(hu_grad, cfg)

    assert app_t1.shape == (3, 224, 224)
    assert disp_1.shape == (224, 224, 3)
    assert np.max(np.abs(app_t1 - ref_t1)) < 1e-5

    # Case 2: 12-bit RSNA unsigned wrap-around synthetic DICOM
    raw12 = np.zeros((512, 512), dtype=np.uint16)
    raw12[:256, :] = 40      # (40 + 1000) - 1000 = 40 HU
    raw12[256:, :] = 3196    # (3196 + 1000) - 4096 - 1000 = -900 HU
    raw12[128:384, 128:384] = 800  # 800 HU bone-like block
    dcm_bytes = create_synthetic_dicom(raw12, rescale_slope=1.0, rescale_intercept=0.0, z_position=5.0)
    dcm = read_dicom_bytes(dcm_bytes)
    dcm.BitsStored = 12
    dcm.PixelRepresentation = 0

    hu_12 = dicom_to_hu(dcm)
    ref_t2 = _reference_training_preprocess(hu_12)
    app_t2, disp_2 = preprocess_hu_volume_slice(hu_12, cfg)

    assert np.max(np.abs(app_t2 - ref_t2)) < 1e-5

    # Verify display_rgb stays strictly independent of tensor_chw mutations
    disp_copy = disp_2.copy()
    app_t2[0, 0, 0] = 999.0
    assert np.array_equal(disp_2, disp_copy)
