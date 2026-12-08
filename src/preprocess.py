"""Preprocessing module for CRANIA-AI.
Processes DICOM slices in memory, applies clinical HU windowing, resizing,
and normalization strictly according to the model configurations.
"""

import io
import re
import zipfile
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import cv2
import pydicom
from PIL import Image

# Suppress pydicom VR UI format warnings on anonymized RSNA UIDs (e.g. 'ID_48e3849d8')
pydicom.config.settings.reading_validation_mode = pydicom.config.IGNORE


def read_dicom_bytes(file_bytes: bytes) -> pydicom.dataset.FileDataset:
    """Read a DICOM file from raw bytes in memory."""
    f = io.BytesIO(file_bytes)
    return pydicom.dcmread(f, force=True)


def extract_dicom_metadata(dcm: pydicom.dataset.FileDataset) -> Dict[str, Any]:
    """Extract anonymized study metadata for routing and clinical display.
    DO NOT extract or return PatientName or PatientID (Privacy rule).
    """
    metadata = {
        "BodyPartExamined": getattr(dcm, "BodyPartExamined", ""),
        "StudyDescription": getattr(dcm, "StudyDescription", ""),
        "SeriesDescription": getattr(dcm, "SeriesDescription", ""),
        "ProtocolName": getattr(dcm, "ProtocolName", ""),
        "Modality": getattr(dcm, "Modality", "CT"),
        "SeriesInstanceUID": getattr(dcm, "SeriesInstanceUID", "Unknown"),
        "SOPInstanceUID": getattr(dcm, "SOPInstanceUID", "Unknown"),
        "SliceThickness": getattr(dcm, "SliceThickness", "N/A"),
        "KVP": getattr(dcm, "KVP", "N/A"),
        "XRayTubeCurrent": getattr(dcm, "XRayTubeCurrent", "N/A"),
        "PixelSpacing": getattr(dcm, "PixelSpacing", ["N/A", "N/A"]),
        "ImagePositionPatient": getattr(dcm, "ImagePositionPatient", None),
        "InstanceNumber": getattr(dcm, "InstanceNumber", 0),
        "PhotometricInterpretation": getattr(dcm, "PhotometricInterpretation", "MONOCHROME2"),
    }
    return metadata


def get_slice_sort_key(dcm: pydicom.dataset.FileDataset) -> float:
    """Return key for sorting slices spatially along patient z-axis,
    falling back to InstanceNumber.
    """
    pos = getattr(dcm, "ImagePositionPatient", None)
    if pos is not None and len(pos) >= 3:
        try:
            return float(pos[2])
        except (ValueError, TypeError):
            pass
    
    inst = getattr(dcm, "InstanceNumber", None)
    if inst is not None:
        try:
            return float(inst)
        except (ValueError, TypeError):
            pass
    return 0.0


def dicom_to_hu(dcm: pydicom.dataset.FileDataset) -> np.ndarray:
    """Convert DICOM pixel_array to Hounsfield Units (HU) using slope and intercept.
    Includes the official RSNA ICH 12-bit unsigned wrap-around intercept fix.
    """
    px = dcm.pixel_array.astype(np.float32)
    slope = float(getattr(dcm, "RescaleSlope", 1.0))
    intercept = float(getattr(dcm, "RescaleIntercept", 0.0))

    bits_stored = getattr(dcm, "BitsStored", None)
    pixel_rep = getattr(dcm, "PixelRepresentation", None)

    # RSNA ICH dataset 12-bit unsigned correction
    if bits_stored == 12 and pixel_rep == 0 and intercept > -100:
        px = px + 1000.0
        px[px >= 4096] -= 4096
        intercept = -1000.0

    hu = px * slope + intercept
    return hu


def apply_window(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    """Apply a single window [center, width] to HU image and scale to [0, 1]."""
    lower = center - (width / 2.0)
    upper = center + (width / 2.0)
    windowed = np.clip(hu, lower, upper)
    scaled = (windowed - lower) / max(upper - lower, 1e-5)
    return scaled.astype(np.float32)


def preprocess_hu_volume_slice(
    hu: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess a single HU slice into model input tensor and display RGB image.

    Returns:
        (tensor_chw, display_rgb)
        - tensor_chw: shape (3, img_size, img_size), normalized with config mean/std
        - display_rgb: shape (img_size, img_size, 3), scaled [0, 1] for visualization
    """
    img_size = int(config["img_size"])
    mean = np.array(config["mean"], dtype=np.float32)
    std = np.array(config["std"], dtype=np.float32)
    windows_dict = config["windows"]

    channels = []
    # Preserve exact key order from config
    for key, (center, width) in windows_dict.items():
        w_img = apply_window(hu, float(center), float(width))
        channels.append(w_img)

    if len(channels) != 3:
        raise ValueError(f"Diharapkan 3 channel windowing, ditemukan {len(channels)} di config.")

    # Stack into (H, W, 3) float32 in [0, 1]
    rgb_img = np.stack(channels, axis=-1)
    flip_h = bool(config.get("flip_horizontal", False))

    # 1. Display branch (separated from model tensor branch)
    if rgb_img.shape[0] != img_size or rgb_img.shape[1] != img_size:
        disp_resized = cv2.resize(rgb_img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    else:
        disp_resized = rgb_img.copy()
    if flip_h:
        disp_resized = np.fliplr(disp_resized)
    display_img = np.clip(disp_resized, 0.0, 1.0).astype(np.float32)

    # 2. Model tensor branch matching training/evaluation pipeline:
    #    stack 3 channels -> uint8 -> cv2.INTER_AREA -> / 255.0 -> ImageNet normalize
    rgb_u8 = (np.clip(rgb_img, 0.0, 1.0) * 255.0).astype(np.uint8)
    if rgb_u8.shape[0] != img_size or rgb_u8.shape[1] != img_size:
        model_u8 = cv2.resize(rgb_u8, (img_size, img_size), interpolation=cv2.INTER_AREA)
    else:
        model_u8 = rgb_u8.copy()
    if flip_h:
        model_u8 = np.fliplr(model_u8)

    model_float = model_u8.astype(np.float32) / 255.0
    norm_img = (model_float - mean) / std
    tensor_chw = np.transpose(norm_img, (2, 0, 1)).astype(np.float32)

    return tensor_chw, display_img


def preprocess_standard_image(
    image_bytes: bytes,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Process standard or preprocessed PNG/JPG image in memory (e.g. from rsna_png_224).

    Returns:
        (tensor_chw, display_rgb, warning_message)
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_size = int(config["img_size"])
    mean = np.array(config["mean"], dtype=np.float32)
    std = np.array(config["std"], dtype=np.float32)

    if img.size != (img_size, img_size):
        img_resized = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
    else:
        img_resized = img

    arr = np.array(img_resized, dtype=np.float32) / 255.0

    display_img = np.clip(arr, 0.0, 1.0)
    norm_img = (display_img - mean) / std
    tensor_chw = np.transpose(norm_img, (2, 0, 1)).astype(np.float32)

    warning = ""
    return tensor_chw, display_img, warning


def unpack_and_group_series(
    file_items: List[Tuple[str, bytes]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Unpack uploaded (.dcm/.dicom/.zip/.png/.jpg/.jpeg) bytes purely in memory
    and group slices by SeriesInstanceUID so distinct series are never mixed.

    Returns:
        (series_groups, warnings)
        Each item in series_groups is a dict:
            {
                "series_uid": str,
                "slices": List[Dict[str, Any]],  # sorted along z-axis / instance
                "n_slices": int,
                "is_dicom_series": bool,
            }
        Sorted descending by slice count (default series = largest slice count).
    """
    raw_slices: List[Dict[str, Any]] = []
    warnings: List[str] = []

    def _ingest_single(filename: str, content: bytes, fallback_idx: int) -> bool:
        fn_lower = filename.lower()
        digits = re.findall(r"\d+", filename)
        seq_sort = float(digits[-1]) if digits else float(fallback_idx)

        if fn_lower.endswith((".png", ".jpg", ".jpeg")):
            try:
                Image.open(io.BytesIO(content)).verify()
                raw_slices.append({
                    "is_dicom": False,
                    "raw_bytes": content,
                    "metadata": {
                        "Modality": "Preprocessed PNG",
                        "SeriesInstanceUID": "NON_DICOM_IMAGE_SERIES",
                    },
                    "sort_key": seq_sort,
                    "filename": filename,
                })
                return True
            except Exception:
                return False

        try:
            dcm = read_dicom_bytes(content)
            # Ensure pixel_array is readable as valid DICOM image
            hu = dicom_to_hu(dcm)
            meta = extract_dicom_metadata(dcm)
            sort_key = get_slice_sort_key(dcm)
            raw_slices.append({
                "is_dicom": True,
                "hu": hu,
                "metadata": meta,
                "sort_key": sort_key,
                "filename": filename,
            })
            return True
        except Exception:
            try:
                Image.open(io.BytesIO(content)).verify()
                raw_slices.append({
                    "is_dicom": False,
                    "raw_bytes": content,
                    "metadata": {
                        "Modality": "Preprocessed Image",
                        "SeriesInstanceUID": "NON_DICOM_IMAGE_SERIES",
                    },
                    "sort_key": seq_sort,
                    "filename": filename,
                })
                return True
            except Exception:
                return False

    for file_name, file_bytes in file_items:
        lower_name = file_name.lower()
        if lower_name.endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                    members = [
                        fn for fn in zf.namelist()
                        if not fn.startswith("__MACOSX") and not fn.endswith("/")
                    ]
                    for idx, member in enumerate(members):
                        _ingest_single(member, zf.read(member), idx)
            except Exception as e:
                warnings.append(f"Gagal mengekstrak berkas ZIP {file_name}: {e}")
        else:
            ok = _ingest_single(file_name, file_bytes, len(raw_slices))
            if not ok:
                warnings.append(f"Berkas {file_name} bukan format DICOM atau citra yang valid.")

    # Group by SeriesInstanceUID preserving discovery order for tie-breaking
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    discovery_order: List[str] = []
    for item in raw_slices:
        uid = str(item["metadata"].get("SeriesInstanceUID") or "UNKNOWN_SERIES")
        if uid not in grouped:
            grouped[uid] = []
            discovery_order.append(uid)
        grouped[uid].append(item)

    series_groups: List[Dict[str, Any]] = []
    for order_idx, uid in enumerate(discovery_order):
        s_list = grouped[uid]
        s_list.sort(key=lambda s: s["sort_key"])
        series_groups.append({
            "series_uid": uid,
            "slices": s_list,
            "n_slices": len(s_list),
            "is_dicom_series": any(s["is_dicom"] for s in s_list),
            "_order": order_idx,
        })

    # Default series = largest slice count (ties broken by discovery order)
    series_groups.sort(key=lambda g: (-g["n_slices"], g["_order"]))
    for idx, grp in enumerate(series_groups):
        grp.pop("_order", None)
        grp["series_index"] = idx

    return series_groups, warnings

