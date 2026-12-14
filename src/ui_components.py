"""UI Components & Plotly Charts for CRANIA-AI Clinical Viewer.
All styling lives in assets/theme.css; all text comes from src/i18n.py.
"""

import base64
from collections.abc import Iterable
from datetime import datetime, timezone
from functools import lru_cache
import html
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw
import plotly.graph_objects as go

from .i18n import APP_EXPANSION, APP_NAME, t
from .inference import DEFAULT_MIN_RUN


THEME_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "theme.css"
BRAND_LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "crania_logo.png"


@lru_cache(maxsize=8)
def _render_brand_logo_png_bytes(size: int = 96, with_backing: bool = True) -> bytes:
    """Render cropped CRANIA-AI emblem PNG bytes in memory with optional Cloud White disc."""
    if not BRAND_LOGO_PATH.exists():
        return b""
    with Image.open(BRAND_LOGO_PATH) as src_img:
        rgba = src_img.convert("RGBA")
        bbox = rgba.getbbox()
        cropped = rgba.crop(bbox) if bbox else rgba

        side = max(cropped.width, cropped.height)
        square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        square.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2))

        if with_backing:
            disc = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            draw = ImageDraw.Draw(disc)
            inset = max(1, int(round(side * 0.012)))
            draw.ellipse((inset, inset, side - inset, side - inset), fill=(245, 246, 250, 255))
            square = Image.alpha_composite(disc, square)

        resized = square.resize((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def build_brand_logo_image(size: int = 64, with_backing: bool = True) -> Optional[Image.Image]:
    """Return a PIL Image of the CRANIA-AI brand emblem (for st.set_page_config page_icon)."""
    raw = _render_brand_logo_png_bytes(size=size, with_backing=with_backing)
    if not raw:
        return None
    with Image.open(io.BytesIO(raw)) as img:
        return img.copy()


def get_brand_logo_b64(size: int = 96, with_backing: bool = True) -> str:
    """Return a cached PNG data URI for embedding the CRANIA-AI brand emblem in HTML."""
    raw = _render_brand_logo_png_bytes(size=size, with_backing=with_backing)
    if not raw:
        return ""
    return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"

# Display heuristic constant (documented in README & UI tooltip; not clinically validated)
CRITICAL_PEAK_SCORE: float = 0.70


LIGHT_THEME_OVERRIDE_CSS = """
:root {
    --bg-app: #F5F6FA;
    --bg-sidebar: #ECEFF5;
    --bg-panel: #FCFDFE;
    --bg-elevated: #E8EDF4;
    --bg-active-pill: #DDE5EF;
    --bg-viewport: #0B1014;
    --border-subtle: #D5DCE6;
    --border-strong: #B8C4D4;
    --border-active-pill: #64748B;
    --text-primary: #1E272E;
    --text-secondary: #334155;
    --text-muted: #475569;
    --accent-primary: #006B68;
    --accent-primary-hover: #005855;
    --accent-primary-dim: rgba(0, 107, 104, 0.11);
    --accent-primary-border: rgba(0, 107, 104, 0.36);
    --accent-struct: #0984E3;
    --accent-struct-dim: rgba(9, 132, 227, 0.10);
    --accent-struct-text: #0769B8;
    --accent-steel: #0769B8;
    --accent-steel-dim: rgba(7, 105, 184, 0.10);
    --status-normal: #15803D;
    --status-normal-bg: rgba(21, 128, 61, 0.10);
    --status-urgent: #9A3412;
    --status-urgent-bg: rgba(154, 52, 18, 0.10);
    --status-critical: #B91C1C;
    --status-critical-bg: rgba(185, 28, 28, 0.10);
    --focus-ring: 0 0 0 3px rgba(0, 107, 104, 0.28);
    --shadow-tech: 0 8px 24px rgba(30, 39, 46, 0.10);
}

button[data-testid="stBaseButton-primary"] {
    background-color: #006B68 !important;
    color: #F5F6FA !important;
    border-color: #006B68 !important;
}

button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
    background-color: #005855 !important;
    border-color: #005855 !important;
    box-shadow: 0 0 0 1px rgba(0, 107, 104, 0.25) !important;
}

button[data-testid="stBaseButton-segmented_control"],
div[data-testid="stButtonGroup"] button {
    background-color: #FCFDFE !important;
    color: #475569 !important;
    border-color: #CBD5E1 !important;
}

button[data-testid="stBaseButton-segmented_control"] p,
button[data-testid="stBaseButton-segmented_control"] span,
div[data-testid="stButtonGroup"] button p,
div[data-testid="stButtonGroup"] button span {
    color: #475569 !important;
}

button[data-testid="stBaseButton-segmented_control"]:hover:not(:disabled),
div[data-testid="stButtonGroup"] button:hover:not(:disabled) {
    background-color: #E8EDF4 !important;
    color: #1E272E !important;
    border-color: #94A3B8 !important;
}

button[data-testid="stBaseButton-segmented_controlActive"],
div[data-testid="stButtonGroup"] button[aria-pressed="true"],
div[data-testid="stButtonGroup"] button[aria-checked="true"],
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {
    background-color: #DDE5EF !important;
    color: #1E272E !important;
    border-color: #64748B !important;
    font-weight: 600 !important;
}

button[data-testid="stBaseButton-segmented_controlActive"] p,
button[data-testid="stBaseButton-segmented_controlActive"] span,
div[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
div[data-testid="stButtonGroup"] button[aria-pressed="true"] span,
div[data-testid="stButtonGroup"] button[aria-checked="true"] p,
div[data-testid="stButtonGroup"] button[aria-checked="true"] span,
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p,
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] span {
    color: #1E272E !important;
}

/* Light Mode Tabs (Deep Teal active underline and label) */
button[data-baseweb="tab"] p,
button[data-baseweb="tab"] span {
    color: #475569 !important;
}

button[data-baseweb="tab"]:hover p,
button[data-baseweb="tab"]:hover span {
    color: #1E272E !important;
}

button[data-baseweb="tab"][aria-selected="true"] p,
button[data-baseweb="tab"][aria-selected="true"] span {
    color: #006B68 !important;
    font-weight: 600 !important;
}

div[data-baseweb="tab-highlight"] {
    background-color: #006B68 !important;
}

div[data-baseweb="tab-border"] {
    background-color: #D5DCE6 !important;
}

/* Light Mode Alerts (Warning / Info / Error) with high-contrast readable text */
div[data-testid="stAlertContainer"] {
    background-color: #FFFBEB !important;
    border: 1px solid #D97706 !important;
    color: #78350F !important;
}

div[data-testid="stAlertContainer"] p,
div[data-testid="stAlertContainer"] span,
div[data-testid="stAlertContentWarning"] p,
div[data-testid="stAlertContentWarning"] span {
    color: #78350F !important;
}

div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
    background-color: #EFF6FF !important;
    border: 1px solid #0984E3 !important;
    color: #1E3A8A !important;
}

div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) p,
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) span {
    color: #1E3A8A !important;
}

div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
    background-color: #FEF2F2 !important;
    border: 1px solid #DC2626 !important;
    color: #991B1B !important;
}

div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) p,
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) span {
    color: #991B1B !important;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: var(--bg-app) !important;
    color: var(--text-primary) !important;
}

section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

.stApp p, .stApp label, .stApp span, .stApp small, .stCaption,
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"] {
    color: var(--text-primary);
}

[data-testid="stCaptionContainer"] p {
    color: var(--text-muted) !important;
}

.crania-hero-card {
    box-shadow: var(--shadow-tech);
}

button[data-testid="stBaseButton-secondary"],
div[data-testid="stPopover"] > div > button {
    background-color: var(--bg-panel) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-strong) !important;
}

button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
div[data-testid="stPopover"] > div > button:hover:not(:disabled) {
    background-color: var(--bg-elevated) !important;
    border-color: #64748B !important;
    color: var(--text-primary) !important;
}

.st-key-crania_filmstrip button[data-testid="stBaseButton-secondary"] {
    background-color: #F1F5F9 !important;
    border-color: #D5DCE6 !important;
    color: #1E272E !important;
}

.st-key-crania_filmstrip button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
    background-color: #DDE5EF !important;
    border-color: #94A3B8 !important;
}

div[data-testid="stPopoverBody"],
div[data-baseweb="popover"] > div {
    background-color: var(--bg-panel) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-strong) !important;
    box-shadow: var(--shadow-tech) !important;
}

div[data-testid="stDialog"] {
    background-color: rgba(30, 39, 46, 0.45) !important;
}

div[data-testid="stDialog"] > div {
    background-color: var(--bg-app) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-strong) !important;
    box-shadow: var(--shadow-tech) !important;
}

section[data-testid="stFileUploaderDropzone"] {
    background-color: var(--bg-elevated) !important;
    border: 1px dashed rgba(9, 132, 227, 0.55) !important;
    color: var(--text-primary) !important;
}

section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--accent-primary) !important;
    background-color: var(--bg-panel) !important;
}

section[data-testid="stFileUploaderDropzone"] small {
    color: var(--text-muted) !important;
}

/* Light Mode Tooltip Help Icon (?) & Uploaded File Chip (Streamlit 1.67) */
[data-testid="stTooltipIcon"],
[data-testid="stTooltipHoverTarget"],
[data-testid="stTooltipHoverTarget"] svg {
    color: #475569 !important;
    stroke: #475569 !important;
}

[data-testid="stFileUploaderFile"],
[data-testid="stFileChip"] {
    background-color: #FCFDFE !important;
    border: 1px solid #B8C4D4 !important;
    border-radius: 8px !important;
    padding: 6px 10px !important;
    color: #1E272E !important;
}

[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileData"],
[data-testid="stFileChipName"],
[data-testid="stFileChip"] span,
[data-testid="stFileChip"] div {
    color: #1E272E !important;
}

[data-testid="stFileUploaderFile"] small,
[data-testid="stFileChip"] small {
    color: #475569 !important;
}

[data-testid="stFileChip"] svg {
    color: #334155 !important;
    fill: currentColor !important;
}

[data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stFileChipDeleteBtn"],
[data-testid="stFileChipDeleteBtn"] button {
    background-color: transparent !important;
    color: #475569 !important;
    border: none !important;
}

[data-testid="stFileUploaderDeleteBtn"] button:hover,
[data-testid="stFileChipDeleteBtn"]:hover,
[data-testid="stFileChipDeleteBtn"] button:hover {
    color: #B91C1C !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-panel) !important;
    border-color: var(--border-subtle) !important;
}

div[data-baseweb="select"] > div {
    background-color: var(--bg-panel) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-strong) !important;
}
"""


def load_theme_css(theme_mode: str = "dark") -> str:
    """Load centralized CSS from assets/theme.css with optional light-mode overrides."""
    if THEME_CSS_PATH.exists():
        css_text = THEME_CSS_PATH.read_text(encoding="utf-8")
        if theme_mode == "light":
            css_text = f"{css_text}\n{LIGHT_THEME_OVERRIDE_CSS}"
        return f"<style>{css_text}</style>"
    return ""


def compute_urgency(
    results: Dict[str, Any],
    lang: str = "id",
) -> Tuple[str, str, str]:
    """Compute urgency level, badge label, and clinical reason for Head CT.

    Levels:
        - 'unassessable': slice count < MIN_RUN (neutral grey, never 'NORMAL')
        - 'normal': zero slices >= 'any' threshold
        - 'urgent': either (longest_run >= MIN_RUN and peak < CRITICAL_PEAK_SCORE)
                    or (>= 1 slice >= threshold but longest_run < MIN_RUN, labeled non-positive)
        - 'critical': longest_run >= MIN_RUN and peak >= CRITICAL_PEAK_SCORE
    """
    any_scores = results.get("any_scores", [])
    n_slices = len(any_scores)
    min_run = int(results.get("min_positive_slices", DEFAULT_MIN_RUN))

    if results.get("is_short_series", n_slices < min_run):
        return (
            "unassessable",
            t(lang, "urgency_unassessable"),
            t(lang, "short_series_notice", n=n_slices, min_run=min_run),
        )

    is_pos = bool(results.get("is_positive", False))
    longest_run = int(results.get("longest_run", 0))
    num_pos = int(results.get("num_positive_slices", 0))
    peak = max(any_scores) if any_scores else 0.0
    thresh = float(results.get("thresholds", {}).get("any", 0.02))

    if is_pos and peak >= CRITICAL_PEAK_SCORE:
        return (
            "critical",
            t(lang, "urgency_critical"),
            t(
                lang,
                "urgency_reason_head_crit",
                run=longest_run,
                min_run=min_run,
                peak=peak,
                crit=CRITICAL_PEAK_SCORE,
            ),
        )
    if is_pos:
        return (
            "urgent",
            t(lang, "urgency_urgent"),
            t(lang, "urgency_reason_head_urg", run=longest_run, min_run=min_run),
        )
    if num_pos > 0:
        return (
            "urgent",
            t(lang, "urgency_single_badge"),
            t(lang, "urgency_reason_head_single", pos=num_pos, run=longest_run, min_run=min_run),
        )
    return (
        "normal",
        t(lang, "urgency_normal"),
        t(lang, "urgency_reason_head_norm", thresh=thresh),
    )


def render_series_card(
    thumb_b64: str,
    n_slices: int,
    modality_tag: str,
    lang: str = "id",
    series_summaries: Optional[List[Dict[str, Any]]] = None,
    active_series_idx: int = 0,
) -> str:
    """Render anonymous series list card in the left panel (supports single or multi-series)."""
    if series_summaries and len(series_summaries) > 0:
        items_html = []
        for idx, s_info in enumerate(series_summaries):
            cls = "" if idx == active_series_idx else "inactive"
            label_str = html.escape(str(s_info.get("label", t(lang, "series_item_label", idx=idx + 1))))
            count_val = int(s_info.get("n_slices", 0))
            s_thumb = s_info.get("thumb_b64", thumb_b64)
            items_html.append(
                f'<div class="crania-series-item {cls}">'
                f'<img class="crania-series-thumb" src="{s_thumb}" alt="{label_str}" width="44" height="44" />'
                f'<div class="crania-series-meta">'
                f'<div class="crania-series-title">{label_str}</div>'
                f'<div class="crania-series-sub">CT · {count_val} slice</div>'
                f'</div>'
                f'</div>'
            )
        body_html = "".join(items_html)
    else:
        body_html = (
            f'<div class="crania-series-item">'
            f'<img class="crania-series-thumb" src="{thumb_b64}" alt="Series thumbnail" width="44" height="44" />'
            f'<div class="crania-series-meta">'
            f'<div class="crania-series-title">{t(lang, "series_anon_label")}</div>'
            f'<div class="crania-series-sub">CT · {n_slices} slice</div>'
            f'</div>'
            f'</div>'
        )

    return (
        f'<div class="crania-card">'
        f'<div class="crania-card-header">'
        f'<span>{t(lang, "series_list_title")}</span>'
        f'<span class="crania-card-meta">{html.escape(modality_tag)}</span>'
        f'</div>'
        f'{body_html}'
        f'</div>'
    )


def format_dicom_value(val: Any, unit: str = "", decimals: Optional[int] = None) -> str:
    """Format a scalar DICOM technical value cleanly without 'N/A mm' artifacts."""
    if val is None:
        return "N/A"
    s_val = str(val).strip()
    if not s_val or s_val.upper() in ("N/A", "NONE", "NAN"):
        return "N/A"
    try:
        num = float(s_val)
        if not np.isfinite(num):
            return "N/A"
        if decimals is not None:
            formatted = f"{num:.{decimals}f}"
        elif abs(num - round(num)) < 1e-6:
            formatted = f"{int(round(num))}"
        else:
            formatted = f"{num:.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        formatted = s_val
    return f"{formatted} {unit}".strip() if unit else formatted


def format_pixel_spacing(spacing_raw: Any) -> str:
    """Format DICOM PixelSpacing (including pydicom MultiValue) as '0.49 × 0.49 mm'."""
    if spacing_raw is None:
        return "N/A"
    if isinstance(spacing_raw, Iterable) and not isinstance(spacing_raw, (str, bytes)):
        items = list(spacing_raw)
    else:
        raw_str = str(spacing_raw).strip()
        if not raw_str or raw_str.upper() == "N/A":
            return "N/A"
        items = [part.strip() for part in raw_str.strip("[]()").split(",") if part.strip()]

    nums: List[float] = []
    for item in items[:2]:
        try:
            v = float(item)
            if np.isfinite(v) and v > 0:
                nums.append(v)
        except (TypeError, ValueError):
            continue

    if len(nums) >= 2:
        return f"{nums[0]:.2f} × {nums[1]:.2f} mm"
    if len(nums) == 1:
        return f"{nums[0]:.2f} mm"
    return "N/A"


def render_patient_info_card(metadata: Dict[str, Any], lang: str = "id") -> str:
    """Render anonymized DICOM technical info card. Never displays PatientName or PatientID."""
    modality = html.escape(str(metadata.get("Modality", "CT") or "CT"))
    thick = html.escape(format_dicom_value(metadata.get("SliceThickness", "N/A"), "mm"))
    kvp = html.escape(format_dicom_value(metadata.get("KVP", "N/A"), "kV"))
    ma = html.escape(format_dicom_value(metadata.get("XRayTubeCurrent", "N/A"), "mA"))
    spacing = html.escape(format_pixel_spacing(metadata.get("PixelSpacing", "N/A")))

    return (
        f'<div class="crania-card">'
        f'<div class="crania-card-header"><span>{t(lang, "patient_info_title")}</span></div>'
        f'<table class="crania-kv-table">'
        f'<tr><td class="crania-kv-label">{t(lang, "label_modality")}</td><td class="crania-kv-val">{modality}</td></tr>'
        f'<tr><td class="crania-kv-label">{t(lang, "label_thickness")}</td><td class="crania-kv-val">{thick}</td></tr>'
        f'<tr><td class="crania-kv-label">{t(lang, "label_kvp")}</td><td class="crania-kv-val">{kvp}</td></tr>'
        f'<tr><td class="crania-kv-label">{t(lang, "label_ma")}</td><td class="crania-kv-val">{ma}</td></tr>'
        f'<tr><td class="crania-kv-label">{t(lang, "label_spacing")}</td><td class="crania-kv-val">{spacing}</td></tr>'
        f'</table>'
        f'</div>'
    )


def render_aggregation_card(results: Dict[str, Any], lang: str = "id") -> str:
    """Render patient-level aggregation summary card for Head CT (including top-3 mean score)."""
    longest_run = int(results.get("longest_run", 0))
    min_run = int(results.get("min_positive_slices", DEFAULT_MIN_RUN))
    total_pos = int(results.get("num_positive_slices", 0))
    top3_mean = float(results.get("patient_score_top3mean", 0.0))
    best_slices = results.get("best_run_slices", [])
    if best_slices:
        range_str = f"#{best_slices[0] + 1} - #{best_slices[-1] + 1}"
    else:
        range_str = t(lang, "agg_no_run")

    run_color = "var(--status-critical)" if longest_run >= min_run else "var(--text-primary)"
    top3_fmt = f"{top3_mean:.4f}"

    return (
        f'<div class="crania-card">'
        f'<div class="crania-card-header"><span>{html.escape(t(lang, "agg_title"))}</span></div>'
        f'<table class="crania-kv-table">'
        f'<tr>'
        f'<td class="crania-kv-label">{html.escape(t(lang, "agg_longest_run"))}</td>'
        f'<td class="crania-kv-val" style="color:{run_color};font-weight:600;">{longest_run} (MIN_RUN ≥ {min_run})</td>'
        f'</tr>'
        f'<tr>'
        f'<td class="crania-kv-label">{html.escape(t(lang, "agg_run_range"))}</td>'
        f'<td class="crania-kv-val">{html.escape(range_str)}</td>'
        f'</tr>'
        f'<tr>'
        f'<td class="crania-kv-label">{html.escape(t(lang, "agg_total_pos"))}</td>'
        f'<td class="crania-kv-val">{total_pos} slice</td>'
        f'</tr>'
        f'<tr>'
        f'<td class="crania-kv-label">{html.escape(t(lang, "agg_top3_score"))}</td>'
        f'<td class="crania-kv-val" style="color:var(--text-primary);font-weight:600;">{top3_fmt}</td>'
        f'</tr>'
        f'</table>'
        f'<div style="font-size:0.72rem;color:var(--text-muted);margin-top:8px;line-height:1.4;">'
        f'{html.escape(t(lang, "agg_top3_caption"))}'
        f'</div>'
        f'</div>'
    )


def render_subtype_bars(
    slice_details: Dict[str, Any],
    config: Dict[str, Any],
    slice_idx: int,
    lang: str = "id",
) -> str:
    """Render 6 horizontal model score bars auto-sorted highest to lowest for CT Head."""
    labels = config["labels"]
    thresholds = config["thresholds"]
    subtypes = slice_details["subtypes"]

    ranked_items = sorted(
        [(lbl, float(subtypes.get(lbl, 0.0)), float(thresholds.get(lbl, 0.5))) for lbl in labels],
        key=lambda x: x[1],
        reverse=True,
    )

    rows = []
    for rank_i, (lbl, val, th) in enumerate(ranked_items, start=1):
        pct = min(max(val * 100.0, 0.0), 100.0)
        th_pct = min(max(th * 100.0, 0.0), 100.0)
        is_hit = val >= th
        bar_color = "var(--status-critical)" if is_hit else "var(--accent-steel)"
        score_color = "var(--status-critical)" if is_hit else "var(--text-primary)"
        text_color = "var(--text-primary)" if is_hit else "var(--text-secondary)"
        val_weight = "600" if is_hit else "500"
        display_lbl = "Any" if lbl == "any" else lbl.capitalize()

        rows.append(
            f'<div class="subtype-bar-row">'
            f'<div class="subtype-bar-label">'
            f'<span><span class="subtype-rank">{rank_i}.</span><span style="color:{text_color};font-weight:{val_weight};">{html.escape(display_lbl)}</span></span>'
            f'<span class="crania-mono-num" style="color:{score_color};font-weight:{val_weight};">{val:.4f} <span style="color:var(--text-muted);font-weight:400;">/ {th:.4f}</span></span>'
            f'</div>'
            f'<div class="subtype-bar-track">'
            f'<div class="subtype-bar-fill" style="width:{pct:.1f}%;background:{bar_color};"></div>'
            f'<div class="subtype-bar-thresh" style="left:{th_pct:.1f}%;" title="Threshold {th:.4f}"></div>'
            f'</div>'
            f'</div>'
        )

    joined_rows = "".join(rows)
    return (
        f'<div class="crania-card">'
        f'<div class="crania-card-header">'
        f'<span>{html.escape(t(lang, "subtypes_title", n=slice_idx + 1))}</span>'
        f'<span class="crania-card-meta">{html.escape(t(lang, "subtypes_sorted_note"))}</span>'
        f'</div>'
        f'{joined_rows}'
        f'</div>'
    )


def render_hero_decision_card(
    results: Dict[str, Any],
    subtype_stats: List[Dict[str, Any]],
    urgency_level: str,
    urgency_badge: str,
    urgency_reason: str,
    active_mode: str,
    lang: str = "id",
) -> str:
    """Render Neuro-Command Studio hero numeral decision card pinned at top of Inspector Dock."""
    n_tot = len(results["any_scores"])
    n_pos = int(results["num_positive_slices"])
    longest = int(results["longest_run"])
    min_run = int(results["min_positive_slices"])
    thr = float(results["thresholds"]["any"])
    peak_idx = int(results["sorted_indices"][0]) if results["sorted_indices"] else 0
    peak_score = float(results["any_scores"][peak_idx]) if results["any_scores"] else 0.0
    top3_mean = float(results["patient_score_top3mean"])

    passing = [s for s in subtype_stats if s["label"] != "any" and s["n_above_threshold"] > 0]
    passing.sort(key=lambda x: x["peak_score"], reverse=True)
    dom_str = (
        f'{passing[0]["label"].capitalize()} {passing[0]["peak_score"]:.4f}'
        if passing
        else t(lang, "kpi_no_dominant")
    )

    mode_lbl = ("Triase" if lang == "id" else "Triage") if active_mode == "triase" else ("Seimbang" if lang == "id" else "Balanced")
    thr_word = "ambang" if lang == "id" else "thr"

    metrics_html = ""
    if not results["is_short_series"]:
        metrics_html = f"""
        <div class="crania-hero-metrics">
            <div>
                <div class="crania-hm-label">{html.escape(t(lang, "hero_metric_run"))}</div>
                <div class="crania-hm-val">{longest} / {min_run}</div>
            </div>
            <div>
                <div class="crania-hm-label">{html.escape(t(lang, "hero_metric_pos"))}</div>
                <div class="crania-hm-val">{n_pos}/{n_tot}</div>
            </div>
            <div>
                <div class="crania-hm-label">{html.escape(t(lang, "hero_metric_top3"))}</div>
                <div class="crania-hm-val">{top3_mean:.4f}</div>
            </div>
        </div>
        """

    return f"""
    <div class="crania-hero-card {html.escape(urgency_level)}">
        <div class="crania-hero-top">
            <span class="crania-status-pill {html.escape(urgency_level)}">{html.escape(urgency_badge)}</span>
            <span class="crania-mode-tag">{html.escape(mode_lbl)} · {thr_word} {thr:.4f}</span>
        </div>
        <div class="crania-hero-numeral-row">
            <div class="crania-hero-numeral {html.escape(urgency_level)}">{peak_score:.4f}</div>
            <div class="crania-hero-peak-meta">
                <div>Slice #{peak_idx + 1}</div>
                <div style="color:var(--text-muted);font-size:0.72rem;">{html.escape(dom_str)}</div>
            </div>
        </div>
        <div class="crania-hero-label">{html.escape(t(lang, "hero_peak_label"))}</div>
        {metrics_html}
        <div class="crania-hero-reason">{html.escape(urgency_reason)}</div>
        <div class="crania-hero-note">{html.escape(t(lang, "urgency_heuristic_note"))}</div>
    </div>
    """


def create_slice_timeline_chart(
    slice_scores: List[float],
    threshold: float,
    current_slice_idx: int,
    lang: str = "id",
    best_run_slices: Optional[List[int]] = None,
    theme_mode: str = "dark",
) -> go.Figure:
    """Create interactive Plotly model score profile across slices (1-based X axis)."""
    is_light = theme_mode == "light"
    paper_bg = "#FCFDFE" if is_light else "#253039"
    plot_bg = "#F5F6FA" if is_light else "#1E272E"
    title_col = "#1E272E" if is_light else "#F5F6FA"
    axis_col = "#475569" if is_light else "#9AA8B5"
    grid_col = "#D5DCE6" if is_light else "rgba(245, 246, 250, 0.10)"
    line_col = "#0769B8" if is_light else "#60A5FA"
    active_fill = "#006B68" if is_light else "#2EB8B0"
    thresh_line_col = "#DC2626" if is_light else "#FF7A8F"
    thresh_text_col = "#B91C1C" if is_light else "#FF7A8F"
    run_text_col = "#991B1B" if is_light else "#FF9AA8"
    run_fill_col = "rgba(220, 38, 38, 0.12)" if is_light else "rgba(255, 122, 143, 0.16)"

    n_slices = len(slice_scores)
    x = list(range(1, n_slices + 1))

    fig = go.Figure()

    if best_run_slices:
        x0 = best_run_slices[0] + 0.6
        x1 = best_run_slices[-1] + 1.4
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=run_fill_col,
            line_width=0,
            annotation_text=t(lang, "chart_run_zone"),
            annotation_position="top right",
            annotation_font=dict(color=run_text_col, size=10),
        )

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color=thresh_line_col,
        annotation_text=t(lang, "chart_thresh", thresh=threshold),
        annotation_position="top left",
        annotation_font=dict(color=thresh_text_col, size=10),
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=slice_scores,
            customdata=slice_scores,
            mode="lines+markers",
            name="Model Score",
            line=dict(color=line_col, width=2),
            marker=dict(
                size=6,
                color=[thresh_line_col if val >= threshold else line_col for val in slice_scores],
            ),
            hovertemplate="Slice #%{x}<br>Skor model: %{customdata:.5f}<extra></extra>",
        )
    )

    if 0 <= current_slice_idx < n_slices:
        fig.add_trace(
            go.Scatter(
                x=[current_slice_idx + 1],
                y=[slice_scores[current_slice_idx]],
                customdata=[slice_scores[current_slice_idx]],
                mode="markers",
                name="Active",
                marker=dict(
                    size=12,
                    color=active_fill,
                    symbol="diamond",
                    line=dict(color=line_col, width=2),
                ),
                hovertemplate="Slice Aktif #%{x}<br>Skor model: %{customdata:.5f}<extra></extra>",
            )
        )

    yaxis_cfg: Dict[str, Any] = dict(
        title=dict(text=t(lang, "chart_yaxis"), font=dict(color=axis_col, size=11)),
        color=axis_col,
        gridcolor=grid_col,
        zerolinecolor=grid_col,
        range=[-0.03, max(1.02, max(slice_scores) * 1.08 if slice_scores else 1.02)],
    )

    fig.update_layout(
        font=dict(family="IBM Plex Sans, -apple-system, sans-serif"),
        title=dict(
            text=t(lang, "chart_title"),
            font=dict(color=title_col, size=13),
        ),
        paper_bgcolor=paper_bg,
        plot_bgcolor=plot_bg,
        margin=dict(l=48, r=18, t=38, b=36),
        height=210,
        xaxis=dict(
            title=dict(text=t(lang, "chart_xaxis"), font=dict(color=axis_col, size=11)),
            color=axis_col,
            gridcolor=grid_col,
            zerolinecolor=grid_col,
            dtick=max(1, n_slices // 15) if n_slices > 1 else 1,
        ),
        yaxis=yaxis_cfg,
        showlegend=False,
        clickmode="event+select",
    )
    return fig


def render_mode_comparison_card(
    triase_res: Dict[str, Any],
    seimbang_res: Dict[str, Any],
    active_mode: str,
    lang: str = "id",
) -> str:
    """Render side-by-side comparison of Triage vs Balanced thresholds for the active series."""
    rows_html = []
    mode_specs = [
        ("triase", "Triase" if lang == "id" else "Triage", triase_res),
        ("seimbang", "Seimbang" if lang == "id" else "Balanced", seimbang_res),
    ]
    for mode_key, mode_label, res in mode_specs:
        is_act = mode_key == active_mode
        thr = float(res["thresholds"]["any"])
        n_pos = int(res["num_positive_slices"])
        n_tot = len(res["any_scores"])
        longest = int(res["longest_run"])
        if res["is_short_series"]:
            v_txt = t(lang, "verdict_short")
            v_col = "var(--text-muted)"
        elif res["is_positive"]:
            v_txt = t(lang, "verdict_pos")
            v_col = "var(--status-critical)"
        else:
            v_txt = t(lang, "verdict_neg")
            v_col = "var(--status-normal)"

        act_badge = (
            f' <span style="font-size:0.68rem;padding:2px 6px;border-radius:4px;'
            f'background:var(--accent-primary-dim);color:var(--accent-primary);font-weight:500;">'
            f'{html.escape(t(lang, "mode_cmp_active"))}</span>'
            if is_act
            else ""
        )
        row_bg = "background:var(--accent-primary-dim);" if is_act else ""
        rows_html.append(
            f'<tr style="{row_bg}">'
            f'<td style="font-weight:500;">{html.escape(mode_label)}{act_badge}</td>'
            f'<td class="crania-mono-num" style="color:var(--text-muted);">{thr:.4f}</td>'
            f'<td class="crania-mono-num" style="text-align:center;">{n_pos}/{n_tot}</td>'
            f'<td class="crania-mono-num" style="text-align:center;">{longest}</td>'
            f'<td style="font-weight:600;color:{v_col};text-align:right;">{html.escape(v_txt)}</td>'
            f'</tr>'
        )

    return f"""
    <div class="crania-card">
        <div class="crania-card-header">
            <span>{html.escape(t(lang, "mode_cmp_title"))}</span>
        </div>
        <table class="crania-data-table">
            <thead>
                <tr>
                    <th style="text-align:left;">{html.escape(t(lang, "mode_cmp_mode"))}</th>
                    <th style="text-align:left;">{html.escape(t(lang, "mode_cmp_thresh"))}</th>
                    <th style="text-align:center;">{html.escape(t(lang, "mode_cmp_pos"))}</th>
                    <th style="text-align:center;">{html.escape(t(lang, "mode_cmp_run"))}</th>
                    <th style="text-align:right;">{html.escape(t(lang, "mode_cmp_verdict"))}</th>
                </tr>
            </thead>
            <tbody>
                {"".join(rows_html)}
            </tbody>
        </table>
    </div>
    """


def compute_series_subtype_stats(
    probs: np.ndarray,
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Compute series-level peak score and positive slice count for every model label."""
    labels = config["labels"]
    thresholds = config["thresholds"]
    n_slices = int(probs.shape[0])
    stats: List[Dict[str, Any]] = []
    for idx, label in enumerate(labels):
        col = probs[:, idx]
        thr = float(thresholds[label])
        peak = float(np.max(col)) if n_slices > 0 else 0.0
        peak_slice = int(np.argmax(col)) + 1 if n_slices > 0 else 0
        cnt = int(np.sum(col >= thr))
        stats.append({
            "label": label,
            "peak_score": peak,
            "peak_slice": peak_slice,
            "threshold": thr,
            "n_above_threshold": cnt,
            "n_slices": n_slices,
        })
    return stats


def render_series_subtype_summary(
    probs: np.ndarray,
    config: Dict[str, Any],
    lang: str = "id",
) -> str:
    """Render compact series-level summary auto-sorted by peak score descending."""
    stats = sorted(
        compute_series_subtype_stats(probs, config),
        key=lambda x: x["peak_score"],
        reverse=True,
    )
    rows_html = []
    for item in stats:
        is_hit = item["n_above_threshold"] > 0
        val_col = "var(--status-critical)" if is_hit else "var(--text-secondary)"
        display_lbl = "Any" if item["label"] == "any" else item["label"].capitalize()
        rows_html.append(
            f'<tr>'
            f'<td style="font-weight:500;">{html.escape(display_lbl)}</td>'
            f'<td class="crania-mono-num" style="color:{val_col};text-align:right;">'
            f'{item["peak_score"]:.4f} <span style="color:var(--text-muted);font-size:0.72rem;">(#{item["peak_slice"]})</span></td>'
            f'<td class="crania-mono-num" style="text-align:right;">'
            f'{item["n_above_threshold"]}/{item["n_slices"]}</td>'
            f'</tr>'
        )

    return f"""
    <div class="crania-card">
        <div class="crania-card-header">
            <span>{html.escape(t(lang, "series_subtypes_title"))}</span>
        </div>
        <table class="crania-data-table">
            <thead>
                <tr>
                    <th style="text-align:left;">{html.escape(t(lang, "series_subtypes_col_name"))}</th>
                    <th style="text-align:right;">{html.escape(t(lang, "series_subtypes_col_peak"))}</th>
                    <th style="text-align:right;">{html.escape(t(lang, "series_subtypes_col_cnt"))}</th>
                </tr>
            </thead>
            <tbody>
                {"".join(rows_html)}
            </tbody>
        </table>
    </div>
    """


def build_anonymous_json_report(
    results: Dict[str, Any],
    triase_res: Dict[str, Any],
    seimbang_res: Dict[str, Any],
    subtype_stats: List[Dict[str, Any]],
    active_mode: str,
    urgency_badge: str,
    urgency_reason: str,
    elapsed_sec: float,
    metadata: Dict[str, Any],
    lang: str = "id",
) -> bytes:
    """Build an anonymized JSON summary report purely in memory (zero PHI)."""
    safe_meta = {
        "Modality": str(metadata.get("Modality", "CT")),
        "SliceThickness": str(metadata.get("SliceThickness", "N/A")),
        "KVP": str(metadata.get("KVP", "N/A")),
        "XRayTubeCurrent": str(metadata.get("XRayTubeCurrent", "N/A")),
        "PixelSpacing": str(metadata.get("PixelSpacing", "N/A")),
    }
    n_slices_tot = len(results["any_scores"])
    peak_any = float(max(results["any_scores"])) if results["any_scores"] else 0.0
    payload = {
        "application": APP_NAME,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disclaimer": t(lang, "disclaimer"),
        "active_mode": active_mode,
        "min_run": int(results["min_positive_slices"]),
        "n_slices": n_slices_tot,
        "cpu_elapsed_sec": round(float(elapsed_sec), 3),
        "urgency_heuristic": {
            "badge": urgency_badge,
            "reason": urgency_reason,
            "note": t(lang, "urgency_heuristic_note"),
        },
        "active_series_summary": {
            "is_short_series": bool(results["is_short_series"]),
            "is_positive_patient": results["is_positive"],
            "longest_run": int(results["longest_run"]),
            "num_positive_slices": int(results["num_positive_slices"]),
            "peak_any_score": round(peak_any, 5),
            "patient_score_top3mean": round(float(results["patient_score_top3mean"]), 5),
            "any_threshold": round(float(results["thresholds"]["any"]), 5),
        },
        "mode_comparison": {
            "triase": {
                "threshold": round(float(triase_res["thresholds"]["any"]), 5),
                "num_positive_slices": int(triase_res["num_positive_slices"]),
                "longest_run": int(triase_res["longest_run"]),
                "is_positive_patient": triase_res["is_positive"],
            },
            "seimbang": {
                "threshold": round(float(seimbang_res["thresholds"]["any"]), 5),
                "num_positive_slices": int(seimbang_res["num_positive_slices"]),
                "longest_run": int(seimbang_res["longest_run"]),
                "is_positive_patient": seimbang_res["is_positive"],
            },
        },
        "series_subtype_summary": subtype_stats,
        "top_5_slices": [
            {
                "slice_number_1based": int(idx) + 1,
                "any_score": round(float(results["any_scores"][idx]), 5),
            }
            for idx in results["top_slices"][:5]
        ],
        "technical_metadata_anonymized": safe_meta,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def build_anonymous_html_report(
    results: Dict[str, Any],
    triase_res: Dict[str, Any],
    seimbang_res: Dict[str, Any],
    subtype_stats: List[Dict[str, Any]],
    top_slice_cards: List[Dict[str, Any]],
    active_mode: str,
    urgency_badge: str,
    urgency_reason: str,
    elapsed_sec: float,
    metadata: Dict[str, Any],
    lang: str = "id",
) -> bytes:
    """Build a self-contained printable HTML report purely in memory (zero PHI)."""
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    subtype_rows = "".join(
        f"<tr><td>{html.escape(s['label'].upper())}</td>"
        f"<td>{s['peak_score']:.4f} (Slice #{s['peak_slice']})</td>"
        f"<td>{s['threshold']:.4f}</td>"
        f"<td>{s['n_above_threshold']} / {s['n_slices']}</td></tr>"
        for s in subtype_stats
    )
    top_cards_html = "".join(
        f'<div class="thumb">'
        f'<div class="thumb-h"><span>Slice #{c["slice_num"]}</span>'
        f'<span style="color:{"#B91C1C" if c["is_pos"] else "#0769B8"};font-weight:600;">{c["score"]:.4f}</span></div>'
        f'<img src="{c["img_b64"]}" alt="Slice {c["slice_num"]}" width="140" height="110" />'
        f'</div>'
        for c in top_slice_cards
    )
    n_slices_tot = len(results["any_scores"])
    peak_any = float(max(results["any_scores"])) if results["any_scores"] else 0.0
    mode_disp = "Triase (Sensitivitas Tinggi)" if active_mode == "triase" else "Seimbang (Youden J Index)"
    report_logo_b64 = get_brand_logo_b64(size=96, with_backing=True)
    report_logo_html = (
        f'<img class="report-logo" src="{report_logo_b64}" alt="" width="40" height="40" />'
        if report_logo_b64
        else ""
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="{html.escape(lang)}">
<head>
<meta charset="utf-8" />
<title>{APP_NAME}: Anonymous Head CT Triage Report</title>
<style>
body {{ font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1E272E; margin: 28px; background: #FCFDFE; }}
.report-head {{ display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }}
.report-logo {{ width: 40px; height: 40px; display: block; border-radius: 50%; flex-shrink: 0; }}
h1 {{ margin: 0; font-size: 1.35rem; font-weight: 600; color: #006B68; }}
.sub {{ color: #475569; font-size: 0.85rem; margin-top: 2px; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }}
.card {{ border: 1px solid #D5DCE6; border-radius: 10px; padding: 12px 16px; background: #F5F6FA; }}
.card h2 {{ margin: 0 0 8px 0; font-size: 0.86rem; font-weight: 600; color: #1E272E; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; font-variant-numeric: tabular-nums; }}
th, td {{ border-bottom: 1px solid #D5DCE6; padding: 6px 8px; text-align: left; }}
th {{ color: #475569; font-size: 0.76rem; font-weight: 500; }}
.thumbs {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-top: 8px; }}
.thumb {{ border: 1px solid #D5DCE6; border-radius: 8px; padding: 8px; background: #FCFDFE; }}
.thumb-h {{ display: flex; justify-content: space-between; font-size: 0.75rem; margin-bottom: 4px; font-variant-numeric: tabular-nums; }}
.thumb img {{ width: 100%; height: 110px; object-fit: contain; background: #0B1014; border-radius: 4px; display: block; }}
.disclaimer {{ margin-top: 16px; padding: 12px 16px; border: 1px solid #D5DCE6; background: #F5F6FA; color: #334155; border-radius: 8px; font-size: 0.8rem; }}
@media print {{ body {{ margin: 12px; }} }}
</style>
</head>
<body>
<div class="report-head">
  {report_logo_html}
  <div>
    <h1>{APP_NAME}: Ringkasan Analisis CT Kepala (Anonim)</h1>
    <div class="sub">{APP_EXPANSION} · {ts_utc} · CPU {elapsed_sec:.2f}s · {n_slices_tot} slice</div>
  </div>
</div>

<div class="grid">
  <div class="card">
    <h2>Status &amp; Ringkasan Seri</h2>
    <div><strong>Badge Urgensi (Heuristik):</strong> {html.escape(urgency_badge)}</div>
    <div style="font-size:0.84rem;color:#334155;margin:4px 0 8px 0;">{html.escape(urgency_reason)}</div>
    <div><strong>Mode Aktif:</strong> {html.escape(mode_disp)} (Ambang: {float(results['thresholds']['any']):.4f})</div>
    <div><strong>MIN_RUN:</strong> {int(results['min_positive_slices'])} · <strong>Deret Maks:</strong> {int(results['longest_run'])} slice · <strong>Slice ≥ Ambang:</strong> {int(results['num_positive_slices'])}/{n_slices_tot}</div>
    <div><strong>Skor Top-3 Mean (any):</strong> {float(results['patient_score_top3mean']):.4f} · <strong>Puncak:</strong> {peak_any:.4f}</div>
  </div>
  <div class="card">
    <h2>Metadata Teknis (Anonim)</h2>
    <div><strong>Modalitas:</strong> {html.escape(str(metadata.get('Modality', 'CT')))}</div>
    <div><strong>Ketebalan Slice:</strong> {html.escape(format_dicom_value(metadata.get('SliceThickness', 'N/A'), 'mm'))}</div>
    <div><strong>kVp / mA:</strong> {html.escape(format_dicom_value(metadata.get('KVP', 'N/A'), 'kV'))} / {html.escape(format_dicom_value(metadata.get('XRayTubeCurrent', 'N/A'), 'mA'))}</div>
    <div><strong>Pixel Spacing:</strong> {html.escape(format_pixel_spacing(metadata.get('PixelSpacing', 'N/A')))}</div>
  </div>
</div>

<div class="grid">
  <div class="card">
    <h2>Perbandingan Mode: Triase vs Seimbang</h2>
    <table>
      <thead><tr><th>Mode</th><th>Ambang</th><th>Slice ≥ Amb.</th><th>Deret</th><th>Status</th></tr></thead>
      <tbody>
        <tr><td>Triase</td><td>{float(triase_res['thresholds']['any']):.4f}</td><td>{int(triase_res['num_positive_slices'])}/{len(triase_res['any_scores'])}</td><td>{int(triase_res['longest_run'])}</td><td>{'POSITIF' if triase_res['is_positive'] else ('TIDAK DINILAI' if triase_res['is_short_series'] else 'NEGATIF')}</td></tr>
        <tr><td>Seimbang</td><td>{float(seimbang_res['thresholds']['any']):.4f}</td><td>{int(seimbang_res['num_positive_slices'])}/{len(seimbang_res['any_scores'])}</td><td>{int(seimbang_res['longest_run'])}</td><td>{'POSITIF' if seimbang_res['is_positive'] else ('TIDAK DINILAI' if seimbang_res['is_short_series'] else 'NEGATIF')}</td></tr>
      </tbody>
    </table>
  </div>
  <div class="card">
    <h2>Ringkasan Subtipe Tingkat Seri</h2>
    <table>
      <thead><tr><th>Subtipe</th><th>Skor Maks</th><th>Ambang</th><th>Slice ≥ Amb.</th></tr></thead>
      <tbody>{subtype_rows}</tbody>
    </table>
  </div>
</div>

<div class="card">
  <h2>5 Slice Skor Tertinggi</h2>
  <div class="thumbs">{top_cards_html}</div>
</div>

<div class="disclaimer"><strong>Catatan:</strong> {html.escape(t(lang, "disclaimer"))}</div>
</body>
</html>"""
    return html_doc.encode("utf-8")
