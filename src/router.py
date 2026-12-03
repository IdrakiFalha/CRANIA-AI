"""DICOM Modality Router for SCOPE-AI.
Inspects metadata tags to route CT scans between Head (Kepala) and Abdomen.
"""

from typing import Any, Dict, Optional, Tuple


HEAD_KEYWORDS = [
    "HEAD",
    "BRAIN",
    "SKULL",
    "CRANIO",
    "CRANIAL",
    "CALVARIUM",
    "KEPALA",
    "CT KEPALA",
    "OTAK",
    "ICH",
]

ABDOMEN_KEYWORDS = [
    "ABD",
    "ABDOMEN",
    "ABDOMINAL",
    "PELVIS",
    "PELVIC",
    "RATIC",
    "PERUT",
    "BLUNT",
    "TRAUMA ABDOMEN",
]


def detect_modality(dicom_tags: Dict[str, Any]) -> Tuple[str, str, float]:
    """Detect modality from DICOM metadata.

    Returns:
        (modality, reason, confidence)
        modality: 'kepala', 'abdomen', or 'ambigu'
        reason: Indonesian description of why the modality was chosen
        confidence: score between 0.0 and 1.0
    """
    body_part = str(dicom_tags.get("BodyPartExamined", "") or "").upper()
    study_desc = str(dicom_tags.get("StudyDescription", "") or "").upper()
    series_desc = str(dicom_tags.get("SeriesDescription", "") or "").upper()
    protocol_name = str(dicom_tags.get("ProtocolName", "") or "").upper()

    combined_text = f"{body_part} {study_desc} {series_desc} {protocol_name}".strip()

    if not combined_text:
        return (
            "ambigu",
            "Tag DICOM (BodyPartExamined, StudyDescription, SeriesDescription) kosong.",
            0.0,
        )

    matched_head = [kw for kw in HEAD_KEYWORDS if kw in combined_text]
    matched_abd = [kw for kw in ABDOMEN_KEYWORDS if kw in combined_text]

    if matched_head and not matched_abd:
        reason = f"Terdeteksi kata kunci CT Kepala: {', '.join(matched_head)} pada metadata [{combined_text}]."
        return ("kepala", reason, 0.95)

    if matched_abd and not matched_head:
        reason = f"Terdeteksi kata kunci CT Abdomen: {', '.join(matched_abd)} pada metadata [{combined_text}]."
        return ("abdomen", reason, 0.95)

    if matched_head and matched_abd:
        reason = f"Ambigu: Terdeteksi kata kunci keduanya (Kepala: {matched_head}, Abdomen: {matched_abd})."
        return ("ambigu", reason, 0.5)

    return (
        "ambigu",
        f"Tidak ditemukan kata kunci spesifik kepala maupun abdomen pada: '{combined_text}'.",
        0.2,
    )
