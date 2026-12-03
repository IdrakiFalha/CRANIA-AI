"""Automated pipeline tests for SCOPE-AI using synthetic DICOM files.
Tests DICOM parsing, HU conversion, slice ordering, model loading with strict=True,
inference output range [0, 1], Grad-CAM execution, and aggregation logic.
"""

import io
from pathlib import Path
import numpy as np
import pytest
import pydicom
from pydicom.dataset import Dataset, FileDataset

from src.config_loader import load_abdomen_config, load_head_config
from src.router import detect_modality
from src.preprocess import (
    dicom_to_hu,
    extract_dicom_metadata,
    get_slice_sort_key,
    preprocess_hu_volume_slice,
    read_dicom_bytes,
)
from src.model_loader import load_abdomen_model, load_head_model
from src.inference import (
    aggregate_abdomen_results,
    aggregate_head_results,
    run_batch_inference,
)
from src.gradcam import GradCAM, overlay_gradcam


def create_synthetic_dicom(
    pixel_array: np.ndarray,
    rescale_slope: float = 1.0,
    rescale_intercept: float = -1024.0,
    z_position: float = 0.0,
    instance_number: int = 1,
    photometric: str = "MONOCHROME2",
    body_part: str = "HEAD",
    study_desc: str = "CT BRAIN",
) -> bytes:
    """Create in-memory synthetic DICOM file bytes with realistic headers."""
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"  # CT Image Storage
    file_meta.MediaStorageSOPInstanceUID = f"1.2.3.4.5.{instance_number}"
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    ds = FileDataset("synthetic.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.Modality = "CT"
    ds.BodyPartExamined = body_part
    ds.StudyDescription = study_desc
    ds.SeriesDescription = f"{body_part} AXIAL"
    ds.ProtocolName = "TRAUMA PROTOCOL"
    ds.SeriesInstanceUID = "1.2.3.4.5"
    ds.SOPInstanceUID = f"1.2.3.4.5.{instance_number}"
    ds.PatientName = "ANONYMOUS^TEST"
    ds.PatientID = "HIDDEN_ID_123"

    ds.Rows = pixel_array.shape[0]
    ds.Columns = pixel_array.shape[1]
    ds.PhotometricInterpretation = photometric
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0  # Unsigned

    ds.RescaleSlope = str(rescale_slope)
    ds.RescaleIntercept = str(rescale_intercept)
    ds.ImagePositionPatient = [0.0, 0.0, float(z_position)]
    ds.InstanceNumber = instance_number
    ds.SliceThickness = "2.5"
    ds.KVP = "120"
    ds.XRayTubeCurrent = "250"
    ds.PixelSpacing = ["0.5", "0.5"]

    ds.PixelData = pixel_array.astype(np.uint16).tobytes()

    bio = io.BytesIO()
    ds.save_as(bio, write_like_original=False)
    return bio.getvalue()


def test_config_loader():
    """Verify loading and integrity of config files without hardcoding."""
    head_triase = load_head_config("triase")
    assert head_triase["img_size"] == 224
    assert "any" in head_triase["labels"]
    assert len(head_triase["windows"]) == 3

    head_youden = load_head_config("seimbang")
    assert head_youden["thresholds"]["any"] > head_triase["thresholds"]["any"]

    abd_cfg = load_abdomen_config()
    assert abd_cfg["run"] == "model_ratic_v2b"
    assert abd_cfg["img_size"] == 320
    assert "threshold_pasien_top3mean" in abd_cfg


def test_router():
    """Verify routing between Head, Abdomen, and Ambiguous DICOMs."""
    head_meta = {"BodyPartExamined": "HEAD", "StudyDescription": "CT BRAIN ICH"}
    mod, reason, conf = detect_modality(head_meta)
    assert mod == "kepala"
    assert conf > 0.9

    abd_meta = {"BodyPartExamined": "ABDOMEN", "SeriesDescription": "TRAUMA PELVIS"}
    mod, reason, conf = detect_modality(abd_meta)
    assert mod == "abdomen"
    assert conf > 0.9

    ambigu_meta = {"BodyPartExamined": "", "StudyDescription": ""}
    mod, reason, conf = detect_modality(ambigu_meta)
    assert mod == "ambigu"


def test_dicom_preprocessing_and_privacy():
    """Verify DICOM to HU conversion, windowing, ordering, and privacy filter."""
    raw = np.full((64, 64), 1064, dtype=np.uint16)  # 1064 - 1024 = 40 HU
    dcm_bytes = create_synthetic_dicom(raw, rescale_slope=1.0, rescale_intercept=-1024.0, z_position=15.0)

    dcm = read_dicom_bytes(dcm_bytes)
    meta = extract_dicom_metadata(dcm)

    # Privacy Check: PatientName and PatientID MUST NOT be in extracted metadata
    assert "PatientName" not in meta
    assert "PatientID" not in meta

    hu = dicom_to_hu(dcm)
    assert np.allclose(hu, 40.0)

    # Test sorting key
    sort_key = get_slice_sort_key(dcm)
    assert sort_key == 15.0

    # Test Head Preprocessing
    head_cfg = load_head_config("triase")
    tensor_head, disp_head = preprocess_hu_volume_slice(hu, head_cfg)
    assert tensor_head.shape == (3, 224, 224)
    assert disp_head.shape == (224, 224, 3)
    assert 0.0 <= disp_head.min() and disp_head.max() <= 1.0

    # Test Abdomen Preprocessing
    abd_cfg = load_abdomen_config()
    tensor_abd, disp_abd = preprocess_hu_volume_slice(hu, abd_cfg)
    assert tensor_abd.shape == (3, 320, 320)
    assert disp_abd.shape == (320, 320, 3)


def test_models_strict_loading_and_forward_pass():
    """Verify both models load with strict=True and output valid probabilities [0, 1]."""
    # Head Model
    head_model, head_cfg = load_head_model("triase")
    dummy_head = [np.zeros((3, 224, 224), dtype=np.float32) for _ in range(3)]
    probs_head = run_batch_inference(head_model, dummy_head, batch_size=2)
    assert probs_head.shape == (3, 6)
    assert np.all(probs_head >= 0.0) and np.all(probs_head <= 1.0)

    # Abdomen Model
    abd_model, abd_cfg = load_abdomen_model()
    dummy_abd = [np.zeros((3, 320, 320), dtype=np.float32) for _ in range(4)]
    probs_abd = run_batch_inference(abd_model, dummy_abd, batch_size=2)
    assert probs_abd.shape == (4, 1)
    assert np.all(probs_abd >= 0.0) and np.all(probs_abd <= 1.0)


def test_aggregation_verdicts():
    """Verify patient-level aggregation decisions and strict clinical terminology."""
    head_cfg = load_head_config("triase")
    any_th = head_cfg["thresholds"]["any"]

    # Negative case (0 slices >= any_th)
    neg_head_probs = np.zeros((5, 6), dtype=np.float32)
    res_neg = aggregate_head_results(neg_head_probs, head_cfg, min_positive_slices=2)
    assert not res_neg["is_positive"]
    assert "Tidak terdeteksi perdarahan" in res_neg["status_text"]
    assert "sehat" not in res_neg["status_text"].lower()
    assert "normal" not in res_neg["status_text"].lower()

    # Positive case (2 slices >= any_th)
    pos_head_probs = np.zeros((5, 6), dtype=np.float32)
    pos_head_probs[0, 5] = any_th + 0.1
    pos_head_probs[1, 5] = any_th + 0.05
    res_pos = aggregate_head_results(pos_head_probs, head_cfg, min_positive_slices=2)
    assert res_pos["is_positive"]
    assert "Terdeteksi kecurigaan perdarahan" in res_pos["status_text"]

    # Abdomen test
    abd_cfg = load_abdomen_config()
    th_patient = abd_cfg["threshold_pasien_top3mean"]

    neg_abd_probs = np.full((5, 1), 0.001, dtype=np.float32)
    res_abd_neg = aggregate_abdomen_results(neg_abd_probs, abd_cfg)
    assert not res_abd_neg["is_positive"]
    assert "Tidak terdeteksi ekstravasasi aktif" in res_abd_neg["status_text"]
    assert "sehat" not in res_abd_neg["status_text"].lower()


def test_gradcam():
    """Verify Grad-CAM generation and heatmap overlay."""
    import torch
    head_model, head_cfg = load_head_model("triase")
    gradcam = GradCAM(head_model)

    dummy_tensor = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    heatmap = gradcam.generate(dummy_tensor, class_idx=5)
    assert heatmap.shape == (224, 224)
    assert 0.0 <= heatmap.min() and heatmap.max() <= 1.0

    dummy_display = np.zeros((224, 224, 3), dtype=np.float32)
    overlay = overlay_gradcam(dummy_display, heatmap)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8
