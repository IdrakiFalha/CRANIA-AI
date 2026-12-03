"""DICOM Head-CT Modality Router for CRANIA-AI.
Inspects DICOM metadata tags to verify whether a series is a Head CT,
clearly non-head anatomy, or unverified/ambiguous (common in anonymized RSNA DICOMs).
"""

import re
from typing import Any, Dict, List, Tuple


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
    "INTRACRANIAL",
    "CEREBR",
    "SUBDURAL",
    "EPIDURAL",
    "SUBARACHNOID",
]

# Non-head anatomical keyword patterns (visceral/pelvis, thorax, spine, extremities, neck).
# Matches bounded tokens or stems without relying on retired module terms.
NON_HEAD_PATTERNS = [
    r"(?<![A-Z0-9])ABD(?:OM[A-Z]*)?(?![A-Z0-9])",
    r"(?<![A-Z0-9])PELVI[SC](?![A-Z0-9])",
    r"(?<![A-Z0-9])PERUT(?![A-Z0-9])",
    r"(?<![A-Z0-9])PANGGUL(?![A-Z0-9])",
    r"(?<![A-Z0-9])CHEST(?![A-Z0-9])",
    r"(?<![A-Z0-9])THORA[CX](?:IC)?(?![A-Z0-9])",
    r"(?<![A-Z0-9])DADA(?![A-Z0-9])",
    r"(?<![A-Z0-9])LUNG[S]?(?![A-Z0-9])",
    r"(?<![A-Z0-9])CARDIAC(?![A-Z0-9])",
    r"(?<![A-Z0-9])CORONARY(?![A-Z0-9])",
    r"(?<![A-Z0-9])SPINE(?![A-Z0-9])",
    r"(?<![A-Z0-9])LUMBAR(?![A-Z0-9])",
    r"(?<![A-Z0-9])CERVICAL(?![A-Z0-9])",
    r"(?<![A-Z0-9])NECK(?![A-Z0-9])",
    r"(?<![A-Z0-9])LEHER(?![A-Z0-9])",
    r"(?<![A-Z0-9])LIVER(?![A-Z0-9])",
    r"(?<![A-Z0-9])HEPATIC(?![A-Z0-9])",
    r"(?<![A-Z0-9])RENAL(?![A-Z0-9])",
    r"(?<![A-Z0-9])KIDNEY(?![A-Z0-9])",
    r"(?<![A-Z0-9])KNEE(?![A-Z0-9])",
    r"(?<![A-Z0-9])SHOULDER(?![A-Z0-9])",
    r"(?<![A-Z0-9])ANKLE(?![A-Z0-9])",
    r"(?<![A-Z0-9])WRIST(?![A-Z0-9])",
    r"(?<![A-Z0-9])EXTREMIT(?:Y|IES)(?![A-Z0-9])",
]


def _find_head_matches(text: str) -> List[str]:
    matches = []
    for kw in HEAD_KEYWORDS:
        if re.search(rf"(?<![A-Z0-9]){re.escape(kw)}", text):
            matches.append(kw)
    return matches


def _find_non_head_matches(text: str) -> List[str]:
    matches = []
    for pat in NON_HEAD_PATTERNS:
        m = re.search(pat, text)
        if m:
            matches.append(m.group(0))
    return matches


def detect_modality(dicom_tags: Dict[str, Any]) -> Tuple[str, str, float]:
    """Detect whether DICOM metadata represents a Head CT, Non-Head CT, or Ambiguous.

    Rules:
        - 'non_kepala': non-head keywords present AND NO head keywords present (blocked).
        - 'kepala': head keywords present AND NO non-head keywords present.
        - 'ambigu': empty metadata (common in anonymized RSNA), or both head and
          non-head keywords present (e.g. 'HEAD AND NECK'), or no matching keywords.
          Analysis is allowed to proceed with a neutral warning.

    Returns:
        (modality, reason, confidence)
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

    matched_head = _find_head_matches(combined_text)
    matched_non_head = _find_non_head_matches(combined_text)

    if matched_non_head and not matched_head:
        reason = f"Terdeteksi kata kunci non-kepala: {', '.join(matched_non_head)} pada metadata [{combined_text}]."
        return ("non_kepala", reason, 0.95)

    if matched_head and not matched_non_head:
        reason = f"Terdeteksi kata kunci CT Kepala: {', '.join(matched_head)} pada metadata [{combined_text}]."
        return ("kepala", reason, 0.95)

    if matched_head and matched_non_head:
        reason = f"Ambigu: Terdeteksi kata kunci kepala ({matched_head}) dan non-kepala ({matched_non_head})."
        return ("ambigu", reason, 0.5)

    return (
        "ambigu",
        f"Tidak ditemukan kata kunci spesifik kepala maupun non-kepala pada: '{combined_text}'.",
        0.2,
    )
