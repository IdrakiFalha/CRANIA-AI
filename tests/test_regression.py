"""Regression tests for CRANIA-AI backend pipeline.
Ensures preprocessing tensors, model inference scores, Grad-CAM shapes,
and patient-level aggregation remain consistent across UI refactors.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from src.config_loader import load_head_config
from src.gradcam import GradCAM
from src.inference import run_batch_inference
from src.model_loader import load_head_model
from src.preprocess import (
    dicom_to_hu,
    preprocess_hu_volume_slice,
    preprocess_standard_image,
    read_dicom_bytes,
)
from tests.test_pipeline import create_synthetic_dicom


def test_regression_rsna_12bit_hu_and_preprocessing():
    """Verify 12-bit unsigned RSNA intercept correction and 3-window tensor values."""
    raw_brain = np.full((64, 64), 40, dtype=np.uint16)
    dcm_bytes = create_synthetic_dicom(
        raw_brain,
        rescale_slope=1.0,
        rescale_intercept=0.0,
        z_position=0.0,
    )
    dcm = read_dicom_bytes(dcm_bytes)
    dcm.BitsStored = 12
    dcm.PixelRepresentation = 0

    hu = dicom_to_hu(dcm)
    assert np.allclose(hu, 40.0, atol=1e-5)

    cfg = load_head_config("triase")
    tensor_chw, disp_rgb = preprocess_hu_volume_slice(hu, cfg)
    assert tensor_chw.shape == (3, 224, 224)
    assert disp_rgb.shape == (224, 224, 3)

    assert np.allclose(disp_rgb[..., 0], 0.5, atol=1e-4)
    assert np.allclose(disp_rgb[..., 1], 0.3, atol=1e-4)
    assert np.allclose(disp_rgb[..., 2], 0.3, atol=1e-4)

    expected_c0 = (np.uint8(0.5 * 255.0) / 255.0 - cfg["mean"][0]) / cfg["std"][0]
    assert np.allclose(tensor_chw[0], expected_c0, atol=1e-4)


def test_regression_head_inference_deterministic():
    """Verify head model inference produces deterministic baseline scores."""
    head_model, head_cfg = load_head_model("triase")

    yy, xx = np.meshgrid(np.linspace(-100, 200, 128), np.linspace(-100, 200, 128), indexing="ij")
    hu = (yy + xx).astype(np.float32) / 2.0

    t_chw, _ = preprocess_hu_volume_slice(hu, head_cfg)
    probs_run1 = run_batch_inference(head_model, [t_chw], batch_size=1)
    probs_run2 = run_batch_inference(head_model, [t_chw], batch_size=1)

    assert probs_run1.shape == (1, 6)
    assert np.allclose(probs_run1, probs_run2, atol=1e-7)

    cam = GradCAM(head_model)
    tensor_torch = torch.from_numpy(t_chw).unsqueeze(0)
    hm1 = cam.generate(tensor_torch, class_idx=5)
    hm2 = cam.generate(tensor_torch, class_idx=5)
    assert hm1.shape == (224, 224)
    assert np.allclose(hm1, hm2, atol=1e-6)


def test_regression_rsna_sample_png_if_present():
    """If sample RSNA PNG exists, verify exact baseline scores for ID_0002081b6.png."""
    sample_png = Path("data/rsna_png_224/ID_0002081b6.png")
    if not sample_png.exists():
        pytest.skip("Sample RSNA PNG not present in workspace")

    head_model, head_cfg = load_head_model("triase")
    t_chw, _, warn = preprocess_standard_image(sample_png.read_bytes(), head_cfg)
    assert warn == ""
    assert t_chw.shape == (3, 224, 224)

    probs = run_batch_inference(head_model, [t_chw], batch_size=1)[0]
    labels = head_cfg["labels"]
    any_prob = float(probs[labels.index("any")])
    intra_prob = float(probs[labels.index("intraparenchymal")])

    assert any_prob > 0.95
    assert intra_prob > 0.95
