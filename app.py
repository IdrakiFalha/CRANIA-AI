"""CRANIA-AI: Cranial Radiological Analysis for Neuro-hemorrhage Identification using AI.
PACS Theater + Neuro-Command Studio Head CT ICH triage and Grad-CAM console.
"""

from collections.abc import Iterable
import base64
import hashlib
import importlib
import io
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.config_loader import load_head_config
import src.dicom_viewer as _dicom_viewer_mod
import src.gradcam as _gradcam_mod
import src.i18n as _i18n_mod

if not hasattr(_dicom_viewer_mod, "CINE_FPS_OPTIONS"):
    _dicom_viewer_mod = importlib.reload(_dicom_viewer_mod)
if not hasattr(_gradcam_mod, "compute_cranial_mask"):
    _gradcam_mod = importlib.reload(_gradcam_mod)
if "gradcam_target_any" not in _i18n_mod.TRANSLATIONS.get("id", {}):
    _i18n_mod = importlib.reload(_i18n_mod)

from src.dicom_viewer import render_client_dicom_viewer

from src.gradcam import (
    GradCAM,
    compute_cranial_mask,
    render_slice_overlay_layer,
    select_head_gradcam_class,
)
from src.i18n import APP_EXPANSION, APP_NAME, t
from src.inference import DEFAULT_MIN_RUN, aggregate_head_results, analyze_head_series
from src.model_loader import load_head_model
from src.preprocess import apply_window, unpack_and_group_series
import src.ui_components as _ui_components

if not hasattr(_ui_components, "build_brand_logo_image"):
    _ui_components = importlib.reload(_ui_components)

from src.ui_components import (
    build_anonymous_html_report,
    build_anonymous_json_report,
    build_brand_logo_image,
    compute_series_subtype_stats,
    compute_urgency,
    create_slice_timeline_chart,
    format_dicom_value,
    get_brand_logo_b64,
    load_theme_css,
    render_aggregation_card,
    render_hero_decision_card,
    render_mode_comparison_card,
    render_patient_info_card,
    render_series_card,
    render_series_subtype_summary,
    render_subtype_bars,
)

st.set_page_config(
    page_title="CRANIA-AI - Triase Pendarahan CT Kepala",
    page_icon=build_brand_logo_image(size=64, with_backing=True) or ":material/radiology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "dark"

theme_mode = st.session_state.theme_mode
st.markdown(load_theme_css(theme_mode=theme_mode), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model CT Kepala...")
def get_cached_head_model(mode: str):
    return load_head_model(mode=mode)


@st.dialog("Profil & mode", width="large", icon=":material/show_chart:")
def show_profile_mode_dialog(
    score_timeline: List[float],
    slice_thresh: float,
    curr_slice_idx: int,
    best_run_slices: List[int],
    is_short_series: bool,
    triase_res: Dict[str, Any],
    seimbang_res: Dict[str, Any],
    probs: np.ndarray,
    config: Dict[str, Any],
    subtype_series_stats: List[Dict[str, Any]],
    active_mode: str,
    theme_mode: str,
    lang: str,
    series_identity: str,
    n_slices: int,
) -> None:
    timeline_fig = create_slice_timeline_chart(
        score_timeline,
        slice_thresh,
        curr_slice_idx,
        lang=lang,
        best_run_slices=best_run_slices if not is_short_series else None,
        theme_mode=theme_mode,
    )
    timeline_fig.update_layout(height=188, margin=dict(l=36, r=14, t=30, b=34))
    chart_event = st.plotly_chart(
        timeline_fig,
        width="stretch",
        on_select="rerun",
        selection_mode="points",
        key=f"dlg_timeline_plotly_{series_identity}",
    )
    if chart_event and isinstance(chart_event, dict):
        pts = chart_event.get("selection", {}).get("points", [])
        if pts:
            clicked_x = int(pts[0].get("x", curr_slice_idx + 1)) - 1
            if 0 <= clicked_x < n_slices and clicked_x != curr_slice_idx:
                st.session_state.selected_slice_idx = clicked_x
                st.session_state.py_sync_seq += 1
                st.rerun()

    dlg_cmp, dlg_sub = st.columns([1.15, 1.0], gap="medium")
    with dlg_cmp:
        st.html(
            render_mode_comparison_card(
                triase_res,
                seimbang_res,
                active_mode=active_mode,
                lang=lang,
            )
        )
    with dlg_sub:
        st.html(render_series_subtype_summary(probs, config, lang=lang))

    passing_subtypes = [
        s for s in subtype_series_stats if s["label"] != "any" and s["n_above_threshold"] > 0
    ]
    if passing_subtypes:
        passing_subtypes.sort(key=lambda x: x["peak_score"], reverse=True)
        st.caption(t(lang, "jump_subtype_hint"))
        jump_items = passing_subtypes[:4]
        jump_cols = st.columns(len(jump_items))
        for j_col, sub_item in zip(jump_cols, jump_items):
            with j_col:
                lbl_disp = sub_item["label"].capitalize()
                pk_slice = int(sub_item["peak_slice"])
                if st.button(
                    f"{lbl_disp} (#{pk_slice})",
                    icon=":material/center_focus_strong:",
                    width="stretch",
                    key=f"dlg_jump_sub_{series_identity}_{sub_item['label']}",
                ):
                    st.session_state.selected_slice_idx = pk_slice - 1
                    st.session_state.py_sync_seq += 1
                    st.session_state.pending_gradcam_target = lbl_disp
                    st.rerun()


def img_to_b64(img_array: np.ndarray, fmt: str = "PNG") -> str:
    """Convert uint8 (H,W,3) numpy array to base64 data URI in memory."""
    pil_img = Image.fromarray(img_array.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    b64str = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64str}"


def build_raw_display_image(slice_item: Dict[str, Any], target_size: int = 224) -> np.ndarray:
    """Build raw RGB [0, 1] preview/display image without invoking any model."""
    if slice_item["is_dicom"]:
        brain = apply_window(slice_item["hu"], 40.0, 80.0)
        if brain.shape[0] != target_size or brain.shape[1] != target_size:
            brain = cv2.resize(brain, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        return np.stack([np.clip(brain, 0.0, 1.0)] * 3, axis=-1)
    img = Image.open(io.BytesIO(slice_item["raw_bytes"])).convert("RGB")
    if img.size != (target_size, target_size):
        img = img.resize((target_size, target_size), Image.Resampling.LANCZOS)
    return np.clip(np.array(img, dtype=np.float32) / 255.0, 0.0, 1.0)


if "selected_slice_idx" not in st.session_state:
    st.session_state.selected_slice_idx = 0
if "py_sync_seq" not in st.session_state:
    st.session_state.py_sync_seq = 0
if "last_client_nonce" not in st.session_state:
    st.session_state.last_client_nonce = None
if "head_mode" not in st.session_state:
    st.session_state.head_mode = "triase"
if "min_pos_slices" not in st.session_state:
    st.session_state.min_pos_slices = DEFAULT_MIN_RUN
if "lang" not in st.session_state:
    st.session_state.lang = "id"
if "active_series_idx" not in st.session_state:
    st.session_state.active_series_idx = 0
if "last_upload_sig" not in st.session_state:
    st.session_state.last_upload_sig = ""
if "last_series_identity" not in st.session_state:
    st.session_state.last_series_identity = ""
if "active_analysis_cache" not in st.session_state:
    st.session_state.active_analysis_cache = {}
if "pending_gradcam_target" not in st.session_state:
    st.session_state.pending_gradcam_target = None

lang = st.session_state.lang

_topbar_logo_b64 = get_brand_logo_b64(size=96, with_backing=True)
_empty_logo_b64 = get_brand_logo_b64(size=160, with_backing=True)

BRAND_LOGO_HTML = (
    '<span class="crania-brand-mark">'
    f'<img src="{_topbar_logo_b64}" alt="" width="34" height="34" '
    'class="crania-brand-logo-img" decoding="async" />'
    "</span>"
    if _topbar_logo_b64
    else ""
)

EMPTY_LOGO_HTML = (
    '<div class="crania-empty-icon">'
    f'<img src="{_empty_logo_b64}" alt="Logo {APP_NAME}" width="72" height="72" '
    'class="crania-empty-logo-img" fetchpriority="high" decoding="async" />'
    "</div>"
    if _empty_logo_b64
    else ""
)

# Keyed container enables sticky slim header pinned during scroll
with st.container(key="crania_topbar"):
    tb_brand, tb_export, tb_theme, tb_cfg = st.columns(
        [2.85, 1.0, 1.75, 1.15],
        vertical_alignment="center",
    )

    with tb_brand:
        brand_slot = st.empty()
        brand_slot.markdown(
            f"""
            <div class="crania-brand" title="{APP_EXPANSION}">
                {BRAND_LOGO_HTML}
                <span class="crania-wordmark">{APP_NAME}</span>
                <span class="crania-brand-sub">{t(lang, 'app_subtitle')}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tb_export:
        header_export_slot = st.empty()

    with tb_theme:
        dark_lbl = f":material/dark_mode: {t(lang, 'theme_dark')}"
        light_lbl = f":material/light_mode: {t(lang, 'theme_light')}"
        chosen_theme = st.segmented_control(
            t(lang, "theme_label"),
            options=[dark_lbl, light_lbl],
            default=dark_lbl if theme_mode == "dark" else light_lbl,
            label_visibility="collapsed",
            key="theme_toggle_ctrl",
        )
        if chosen_theme:
            new_theme = "dark" if chosen_theme == dark_lbl else "light"
            if new_theme != st.session_state.theme_mode:
                st.session_state.theme_mode = new_theme
                st.rerun()

    with tb_cfg:
        with st.popover(t(lang, "settings_btn"), icon=":material/tune:", width="stretch"):
            mode_opts = [t(lang, "threshold_triase"), t(lang, "threshold_seimbang")]
            mode_radio = st.radio(
                t(lang, "threshold_mode_label"),
                mode_opts,
                index=0 if st.session_state.head_mode == "triase" else 1,
                key="settings_head_mode_radio",
            )
            st.session_state.head_mode = "triase" if mode_radio == mode_opts[0] else "seimbang"

            st.session_state.min_pos_slices = st.slider(
                t(lang, "min_run_label"),
                min_value=1,
                max_value=5,
                value=st.session_state.min_pos_slices,
                help=t(lang, "min_run_help"),
                key="settings_min_run_slider",
            )
            if st.session_state.min_pos_slices != DEFAULT_MIN_RUN:
                st.warning(t(lang, "min_run_nondefault_note", val=st.session_state.min_pos_slices))

            chosen_lang = st.segmented_control(
                t(lang, "lang_label"),
                options=["ID", "EN"],
                default="ID" if lang == "id" else "EN",
                key="lang_toggle_ctrl",
            )
            if chosen_lang:
                new_lang = chosen_lang.lower()
                if new_lang != st.session_state.lang:
                    st.session_state.lang = new_lang
                    st.rerun()

            with st.expander(t(lang, "shortcuts_title"), icon=":material/keyboard:"):
                for shortcut_key, desc in t(lang, "shortcuts_list"):
                    st.markdown(f"- `{shortcut_key}`: {desc}")

with st.sidebar:
    st.markdown(
        f'<div class="crania-sidebar-head">{t(lang, "panel_left_title")}</div>'
        f'<div class="crania-sidebar-sub">{t(lang, "sidebar_desc")}</div>',
        unsafe_allow_html=True,
    )
    uploaded_files = st.file_uploader(
        t(lang, "upload_label"),
        type=["dcm", "dicom", "zip", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        help=t(lang, "upload_help"),
        key="main_file_uploader",
    )

series_groups: List[Dict[str, Any]] = []
warnings: List[str] = []
upload_sig = ""

if uploaded_files:
    file_items = []
    hasher = hashlib.sha256()
    for uf in uploaded_files:
        raw_b = uf.getvalue()
        file_items.append((uf.name, raw_b))
        hasher.update(uf.name.encode("utf-8", errors="ignore"))
        hasher.update(len(raw_b).to_bytes(8, "little"))
        hasher.update(raw_b[:256])
    upload_sig = hasher.hexdigest()[:16]
    series_groups, warnings = unpack_and_group_series(file_items)

for w in warnings:
    st.warning(w)

# 70/30 reading stage and clinical inspector dock
col_stage, col_dock = st.columns([2.35, 1.0], gap="medium")

if not series_groups:
    st.session_state.active_analysis_cache = {}
    with col_stage:
        st.markdown(
            f"""
            <div class="crania-viewport-box">
                {EMPTY_LOGO_HTML}
                <div class="crania-empty-title">{t(lang, 'viewport_empty_title')}</div>
                <div class="crania-empty-desc">{t(lang, 'viewport_empty_desc')}</div>
                <div class="crania-empty-steps">
                    <div class="crania-empty-step">
                        <div class="crania-empty-step-num">01</div>
                        <div class="crania-empty-step-title">{t(lang, 'empty_step1_title')}</div>
                        <div class="crania-empty-step-desc">{t(lang, 'empty_step1_desc')}</div>
                    </div>
                    <div class="crania-empty-step">
                        <div class="crania-empty-step-num">02</div>
                        <div class="crania-empty-step-title">{t(lang, 'empty_step2_title')}</div>
                        <div class="crania-empty-step-desc">{t(lang, 'empty_step2_desc')}</div>
                    </div>
                    <div class="crania-empty-step">
                        <div class="crania-empty-step-num">03</div>
                        <div class="crania-empty-step-title">{t(lang, 'empty_step3_title')}</div>
                        <div class="crania-empty-step-desc">{t(lang, 'empty_step3_desc')}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_dock:
        st.markdown(
            f'<div class="crania-card"><div class="crania-card-header"><span>{t(lang, "urgency_title")}</span></div>'
            f'<div style="color:var(--text-muted);font-size:0.8rem;line-height:1.48;">{t(lang, "empty_state_right")}</div></div>'
            f'<div class="crania-card"><div class="crania-card-header"><span>{t(lang, "empty_specs_title")}</span></div>'
            f'<table class="crania-kv-table">'
            f'<tr><td class="crania-kv-label">{t(lang, "empty_spec_privacy_k")}</td><td class="crania-kv-val">{t(lang, "empty_spec_privacy_v")}</td></tr>'
            f'<tr><td class="crania-kv-label">{t(lang, "empty_spec_subtypes_k")}</td><td class="crania-kv-val">{t(lang, "empty_spec_subtypes_v")}</td></tr>'
            f'<tr><td class="crania-kv-label">{t(lang, "empty_spec_modes_k")}</td><td class="crania-kv-val">{t(lang, "empty_spec_modes_v")}</td></tr>'
            f'<tr><td class="crania-kv-label">{t(lang, "empty_spec_export_k")}</td><td class="crania-kv-val">{t(lang, "empty_spec_export_v")}</td></tr>'
            f'</table></div>',
            unsafe_allow_html=True,
        )
    st.markdown(f'<div class="crania-footer">{t(lang, "disclaimer")}</div>', unsafe_allow_html=True)
    st.stop()

# Reset to largest series (index 0) on a new upload
if upload_sig != st.session_state.last_upload_sig:
    st.session_state.last_upload_sig = upload_sig
    st.session_state.active_series_idx = 0
    st.session_state.selected_slice_idx = 0
    st.session_state.py_sync_seq += 1
    st.session_state.last_client_nonce = None
    st.session_state.active_analysis_cache = {}

if st.session_state.active_series_idx >= len(series_groups):
    st.session_state.active_series_idx = 0

# Build anonymous series summaries & selector in sidebar for multi-series ZIPs
series_summaries = []
for idx, grp in enumerate(series_groups):
    preview_arr = build_raw_display_image(grp["slices"][0], target_size=64)
    series_summaries.append({
        "label": t(lang, "series_item_label", idx=idx + 1),
        "n_slices": grp["n_slices"],
        "thumb_b64": img_to_b64((preview_arr * 255).astype(np.uint8), fmt="JPEG"),
    })

if len(series_groups) > 1:
    with st.sidebar:
        series_options = [f"{s['label']} · {s['n_slices']} slice" for s in series_summaries]
        chosen_series_str = st.selectbox(
            t(lang, "series_selector_label"),
            options=series_options,
            index=st.session_state.active_series_idx,
            key=f"series_selector_{upload_sig}",
        )
        chosen_idx = series_options.index(chosen_series_str)
        if chosen_idx != st.session_state.active_series_idx:
            st.session_state.active_series_idx = chosen_idx
            st.session_state.selected_slice_idx = 0
            st.session_state.py_sync_seq += 1
            st.session_state.last_client_nonce = None
            st.session_state.active_analysis_cache = {}
            st.rerun()

active_grp = series_groups[st.session_state.active_series_idx]
slices_data = active_grp["slices"]
active_series_label = (
    series_summaries[st.session_state.active_series_idx]["label"]
    if len(series_groups) > 1
    else t(lang, "series_anon_label")
)

# Clean state reset whenever active series identity changes
series_identity = f"{upload_sig}::{active_grp['series_uid']}::{st.session_state.active_series_idx}"
if series_identity != st.session_state.last_series_identity:
    st.session_state.last_series_identity = series_identity
    st.session_state.selected_slice_idx = 0
    st.session_state.py_sync_seq += 1
    st.session_state.last_client_nonce = None
    st.session_state.active_analysis_cache = {}

if st.session_state.selected_slice_idx >= len(slices_data):
    st.session_state.selected_slice_idx = 0
curr_slice_idx = st.session_state.selected_slice_idx

sample_meta = slices_data[0]["metadata"]
kvp_disp = format_dicom_value(sample_meta.get("KVP", "N/A"), "kV")
ma_disp = format_dicom_value(sample_meta.get("XRayTubeCurrent", "N/A"), "mA")
thick_disp = format_dicom_value(sample_meta.get("SliceThickness", "N/A"), "mm")
spacing_raw = sample_meta.get("PixelSpacing", ["0.48", "0.48"])
if isinstance(spacing_raw, Iterable) and not isinstance(spacing_raw, (str, bytes)):
    spacing_items = list(spacing_raw)
    spacing_val = spacing_items[0] if spacing_items else "0.48"
else:
    spacing_val = spacing_raw
try:
    fov_val = f"{float(spacing_val) * 512:.1f}"
except Exception:
    fov_val = "250.0"

# Single-series cache avoids holding stale multi-series tensors in memory
analysis_cache_key = f"{series_identity}::mode_{st.session_state.head_mode}"
if analysis_cache_key not in st.session_state.active_analysis_cache:
    analysis_out = analyze_head_series(
        slices_data=slices_data,
        mode=st.session_state.head_mode,
        min_positive_slices=st.session_state.min_pos_slices,
        model_loader_fn=get_cached_head_model,
    )
    st.session_state.active_analysis_cache = {analysis_cache_key: analysis_out}
else:
    analysis_out = st.session_state.active_analysis_cache[analysis_cache_key]
    if not analysis_out["blocked"]:
        analysis_out["results"] = aggregate_head_results(
            analysis_out["probs"],
            analysis_out["config"],
            min_positive_slices=st.session_state.min_pos_slices,
        )

auto_modality = analysis_out["auto_modality"]
router_reason = analysis_out["router_reason"]
modality_tag = "CT · KEPALA (ICH)" if not analysis_out["blocked"] else "NON-KEPALA"

# Blocked non-head series renders raw CT only without invoking model inference
if analysis_out["blocked"]:
    raw_display_images = [build_raw_display_image(s, target_size=224) for s in slices_data]
    with st.sidebar:
        first_thumb_b64 = img_to_b64((raw_display_images[0] * 255).astype(np.uint8), fmt="JPEG")
        st.html(
            render_series_card(
                first_thumb_b64,
                len(slices_data),
                modality_tag,
                lang=lang,
                series_summaries=series_summaries,
                active_series_idx=st.session_state.active_series_idx,
            )
        )
        st.html(render_patient_info_card(sample_meta, lang=lang))

    with col_stage:
        st.error(t(lang, "router_blocked"))
        st.caption(router_reason)

        raw_client_slices = [
            {"baseUri": img_to_b64((img * 255).astype(np.uint8), fmt="JPEG"), "score": 0.0}
            for img in raw_display_images
        ]
        client_idx, client_nonce = render_client_dicom_viewer(
            slices_data=raw_client_slices,
            overlays_dict={},
            current_idx=curr_slice_idx,
            peak_idx=0,
            threshold=1.0,
            sync_seq=st.session_state.py_sync_seq,
            view_mode="orig",
            mode_display_label="Raw",
            layout_mode="1x1",
            is_grayscale=True,
            matrix_size=224,
            lang=lang,
            series_label=active_series_label,
            modality_tag=modality_tag,
            window_label="Raw (W:80 L:40)",
            fov=f"{fov_val} mm",
            kvp=kvp_disp,
            ma=ma_disp,
            thickness=thick_disp,
            raw_only=True,
            theme_mode=theme_mode,
            key=f"cine_viewer_raw_{series_identity}",
        )
        if client_nonce is not None and client_nonce != st.session_state.last_client_nonce:
            st.session_state.last_client_nonce = client_nonce
            if 0 <= client_idx < len(slices_data) and client_idx != curr_slice_idx:
                st.session_state.selected_slice_idx = client_idx
                st.rerun()

        st.info(t(lang, "raw_viewer_notice"))

    with col_dock:
        st.markdown(
            f'<div class="crania-card"><div class="crania-card-header"><span>{t(lang, "urgency_title")}</span></div>'
            f'<div style="color:var(--text-muted);font-size:0.8rem;line-height:1.45;">{t(lang, "blocked_state_right")}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(f'<div class="crania-footer">{t(lang, "disclaimer")}</div>', unsafe_allow_html=True)
    st.stop()

model = analysis_out["model"]
config = analysis_out["config"]
tensors_list = analysis_out["tensors_list"]
display_images = analysis_out["display_images"]
probs = analysis_out["probs"]
results = analysis_out["results"]
has_non_dicom = analysis_out["has_non_dicom"]
elapsed_sec = analysis_out["elapsed_sec"]

score_timeline = results["any_scores"]
slice_thresh = float(results["thresholds"]["any"])
best_run_slices = results.get("best_run_slices", [])

urgency_level, urgency_badge, urgency_reason = compute_urgency(results, lang=lang)
subtype_series_stats = compute_series_subtype_stats(probs, config)

mode_short = (
    ("Triase" if lang == "id" else "Triage")
    if st.session_state.head_mode == "triase"
    else ("Seimbang" if lang == "id" else "Balanced")
)

brand_slot.markdown(
    f"""
    <div class="crania-brand" title="{APP_EXPANSION}">
        {BRAND_LOGO_HTML}
        <span class="crania-wordmark">{APP_NAME}</span>
        <span class="crania-study-chip">{len(slices_data)} slice · {mode_short} · {elapsed_sec:.2f}s CPU</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    first_thumb_b64 = img_to_b64((display_images[0] * 255).astype(np.uint8), fmt="JPEG")
    series_summaries[st.session_state.active_series_idx]["thumb_b64"] = first_thumb_b64
    st.html(
        render_series_card(
            first_thumb_b64,
            len(slices_data),
            modality_tag,
            lang=lang,
            series_summaries=series_summaries,
            active_series_idx=st.session_state.active_series_idx,
        )
    )
    st.html(render_patient_info_card(sample_meta, lang=lang))

    if auto_modality == "ambigu":
        st.warning(t(lang, "router_unverified", reason=router_reason))
    if has_non_dicom:
        st.warning(t(lang, "non_dicom_warning"))

gradcam_engine = GradCAM(model)

with col_stage:
    tb1, tb2, tb3 = st.columns([2.40, 2.15, 1.15], gap="small", vertical_alignment="center")
    with tb1:
        view_options = [
            t(lang, "toolbar_view_gradcam"),
            t(lang, "toolbar_view_target"),
            t(lang, "toolbar_view_orig"),
            t(lang, "toolbar_view_heatmap"),
        ]
        view_opt = st.segmented_control(
            "Mode Overlay",
            options=view_options,
            default=view_options[1],
            label_visibility="collapsed",
            key="toolbar_view_seg",
        ) or view_options[1]

    with tb2:
        win_options = [
            t(lang, "toolbar_format_composite"),
            t(lang, "toolbar_format_grayscale"),
            t(lang, "toolbar_win_subdural"),
            t(lang, "toolbar_win_bone"),
        ]
        win_choice = st.segmented_control(
            "Preset Window CT",
            options=win_options,
            default=win_options[0],
            label_visibility="collapsed",
            key="toolbar_fmt_seg",
        ) or win_options[0]

    with tb3:
        any_target_lbl = t(lang, "gradcam_target_any")
        auto_target_lbl = t(lang, "gradcam_target_auto")
        subtype_labels = [lbl.capitalize() for lbl in config["labels"] if lbl != "any"]
        target_options = [any_target_lbl, auto_target_lbl] + subtype_labels
        if st.session_state.pending_gradcam_target in target_options:
            st.session_state["toolbar_gradcam_target_sel"] = st.session_state.pending_gradcam_target
            st.session_state.pending_gradcam_target = None
        layout_options = [t(lang, "toolbar_layout_1x1"), t(lang, "toolbar_layout_1x2")]
        with st.popover(t(lang, "overlay_opts_btn"), icon=":material/layers:", width="stretch"):
            layout_choice = st.segmented_control(
                t(lang, "layout_label"),
                options=layout_options,
                default=layout_options[0],
                key="toolbar_layout_seg",
            ) or layout_options[0]
            chosen_gradcam_target = st.selectbox(
                t(lang, "gradcam_target_label"),
                options=target_options,
                index=0,
                key="toolbar_gradcam_target_sel",
            )
            heatmap_alpha = st.slider(
                t(lang, "gradcam_opacity_label"),
                min_value=0.15,
                max_value=0.90,
                value=0.55,
                step=0.05,
                key="toolbar_gradcam_alpha_slider",
            )

    if win_choice == t(lang, "toolbar_format_grayscale"):
        win_ch = 0
        is_grayscale = True
        window_label = "Brain (W:80 L:40)"
    elif win_choice == t(lang, "toolbar_win_subdural"):
        win_ch = 1
        is_grayscale = True
        window_label = "Subdural (W:200 L:80)"
    elif win_choice == t(lang, "toolbar_win_bone"):
        win_ch = 2
        is_grayscale = True
        window_label = "Bone (W:2800 L:600)"
    else:
        win_ch = -1
        is_grayscale = False
        window_label = "3-Win"

    layout_mode = "1x2" if layout_choice == t(lang, "toolbar_layout_1x2") else "1x1"
    matrix_size = int(config.get("img_size", 224))

    if view_opt == t(lang, "toolbar_view_gradcam"):
        view_mode_code = "gradcam"
    elif view_opt == t(lang, "toolbar_view_target"):
        view_mode_code = "target"
    elif view_opt == t(lang, "toolbar_view_orig"):
        view_mode_code = "orig"
    else:
        view_mode_code = "heatmap"

    client_slices = []
    for s_idx, d_img in enumerate(display_images):
        b_img = np.stack([d_img[..., win_ch]] * 3, axis=-1) if win_ch >= 0 else d_img
        b_u8 = (b_img * 255).astype(np.uint8)
        client_slices.append({
            "baseUri": img_to_b64(b_u8, fmt="JPEG"),
            "score": float(score_timeline[s_idx]),
        })

    # Send ONLY the layer needed by the selected mode; strictly gate slices < slice_thresh
    client_overlays: Dict[int, str] = {}
    need_overlays = (view_mode_code != "orig") or (layout_mode == "1x2")
    effective_layer_mode = "target" if (view_mode_code == "orig" and layout_mode == "1x2") else view_mode_code
    if chosen_gradcam_target == auto_target_lbl:
        manual_target_cls = None
    elif chosen_gradcam_target == any_target_lbl:
        manual_target_cls = config["labels"].index("any")
    else:
        manual_target_cls = config["labels"].index(chosen_gradcam_target.lower())

    if need_overlays:
        heatmaps_cache: Dict[Tuple[str, int, int], np.ndarray] = analysis_out.setdefault(
            "heatmaps_cache", {}
        )
        cranial_masks_cache: Dict[int, Any] = analysis_out.setdefault("cranial_masks_cache", {})
        flip_h_cfg = bool(config.get("flip_horizontal", False))
        top_pos_indices = [
            idx for idx in results["sorted_indices"] if score_timeline[idx] >= slice_thresh
        ][:30]
        if score_timeline[curr_slice_idx] >= slice_thresh and curr_slice_idx not in top_pos_indices:
            top_pos_indices.append(curr_slice_idx)

        for p_idx in top_pos_indices:
            if manual_target_cls is not None:
                cls_idx = manual_target_cls
            else:
                cls_idx, _ = select_head_gradcam_class(probs[p_idx], config)
            hm_key = ("bn2_v1", p_idx, cls_idx)
            if hm_key not in heatmaps_cache:
                p_tensor = torch.from_numpy(tensors_list[p_idx]).unsqueeze(0)
                heatmaps_cache[hm_key] = gradcam_engine.generate(p_tensor, class_idx=cls_idx)
            p_heat = heatmaps_cache[hm_key]
            if p_idx not in cranial_masks_cache:
                hu_arr = slices_data[p_idx].get("hu") if slices_data[p_idx].get("is_dicom") else None
                cranial_masks_cache[p_idx] = compute_cranial_mask(
                    display_images[p_idx],
                    hu=hu_arr,
                    flip_h=flip_h_cfg,
                )
            p_cranial_mask = cranial_masks_cache[p_idx]
            p_base = (
                np.stack([display_images[p_idx][..., win_ch]] * 3, axis=-1)
                if win_ch >= 0
                else display_images[p_idx].copy()
            )
            layer_rgb = render_slice_overlay_layer(
                p_base,
                p_heat,
                mode=effective_layer_mode,
                alpha=heatmap_alpha,
                cranial_mask=p_cranial_mask,
            )
            client_overlays[p_idx] = img_to_b64(layer_rgb, fmt="JPEG")

    highest_slice_idx = int(results["sorted_indices"][0])
    client_idx, client_nonce = render_client_dicom_viewer(
        slices_data=client_slices,
        overlays_dict=client_overlays,
        current_idx=curr_slice_idx,
        peak_idx=highest_slice_idx,
        threshold=slice_thresh,
        sync_seq=st.session_state.py_sync_seq,
        view_mode=view_mode_code,
        mode_display_label=view_opt,
        layout_mode=layout_mode,
        is_grayscale=is_grayscale,
        matrix_size=matrix_size,
        lang=lang,
        loading_overlay_text=t(lang, "overlay_loading_note"),
        overlay_disclaimer_text=t(lang, "viewport_caption"),
        series_label=active_series_label,
        modality_tag=modality_tag,
        window_label=window_label,
        fov=f"{fov_val} mm",
        kvp=kvp_disp,
        ma=ma_disp,
        thickness=thick_disp,
        theme_mode=theme_mode,
        key=f"cine_viewer_{series_identity}",
    )

    if client_nonce is not None and client_nonce != st.session_state.last_client_nonce:
        st.session_state.last_client_nonce = client_nonce
        if 0 <= client_idx < len(slices_data) and client_idx != curr_slice_idx:
            st.session_state.selected_slice_idx = client_idx
            st.rerun()

    # Precompute top-5 cards and render unified Horizontal Filmstrip directly under viewport
    showcase_indices = results["top_slices"][:5]
    top_slice_report_cards: List[Dict[str, Any]] = []
    for s_idx in showcase_indices:
        s_score = float(score_timeline[s_idx])
        is_pos = s_score >= slice_thresh
        thumb_b64 = img_to_b64((display_images[s_idx] * 255).astype(np.uint8), fmt="JPEG")
        top_slice_report_cards.append({
            "slice_idx": int(s_idx),
            "slice_num": int(s_idx) + 1,
            "score": s_score,
            "is_pos": is_pos,
            "thumb_b64": thumb_b64,
            "img_b64": client_overlays.get(s_idx, thumb_b64) if is_pos else thumb_b64,
        })

    if top_slice_report_cards:
        with st.container(key="crania_filmstrip"):
            st.markdown(
                f'<div class="crania-filmstrip-title">{t(lang, "top_slices_title")}</div>',
                unsafe_allow_html=True,
            )
            top_cols = st.columns(len(top_slice_report_cards), gap="small")
            for col_obj, card in zip(top_cols, top_slice_report_cards):
                with col_obj:
                    s_idx = card["slice_idx"]
                    s_score = card["score"]
                    is_pos = card["is_pos"]
                    is_active = s_idx == curr_slice_idx
                    active_cls = "active" if is_active else ""
                    s_col = "var(--status-critical)" if is_pos else "var(--text-primary)"

                    st.html(
                        f'<div class="crania-thumb-card {active_cls}">'
                        f'<div class="crania-thumb-head">'
                        f'<span style="color:var(--text-muted);">#{s_idx + 1}</span>'
                        f'<span style="color:{s_col};font-weight:600;">{s_score:.4f}</span>'
                        f'</div>'
                        f'<img src="{card["thumb_b64"]}" alt="Top slice {s_idx + 1}" width="140" height="84" style="width:100%;height:84px;object-fit:contain;background:#0B1014;border-radius:4px;display:block;" />'
                        f'</div>'
                    )
                    if st.button(
                        t(lang, "select_slice_btn", n=s_idx + 1),
                        key=f"btn_top_slice_{series_identity}_{s_idx}",
                        width="stretch",
                    ):
                        if st.session_state.selected_slice_idx != s_idx:
                            st.session_state.selected_slice_idx = s_idx
                            st.session_state.py_sync_seq += 1
                            st.rerun()

if st.session_state.head_mode == "triase":
    triase_res = results
    seimbang_res = aggregate_head_results(
        probs,
        load_head_config("seimbang"),
        min_positive_slices=st.session_state.min_pos_slices,
    )
else:
    seimbang_res = results
    triase_res = aggregate_head_results(
        probs,
        load_head_config("triase"),
        min_positive_slices=st.session_state.min_pos_slices,
    )

html_report_bytes = build_anonymous_html_report(
    results=results,
    triase_res=triase_res,
    seimbang_res=seimbang_res,
    subtype_stats=subtype_series_stats,
    top_slice_cards=top_slice_report_cards,
    active_mode=st.session_state.head_mode,
    urgency_badge=urgency_badge,
    urgency_reason=urgency_reason,
    elapsed_sec=elapsed_sec,
    metadata=sample_meta,
    lang=lang,
)
json_report_bytes = build_anonymous_json_report(
    results=results,
    triase_res=triase_res,
    seimbang_res=seimbang_res,
    subtype_stats=subtype_series_stats,
    active_mode=st.session_state.head_mode,
    urgency_badge=urgency_badge,
    urgency_reason=urgency_reason,
    elapsed_sec=elapsed_sec,
    metadata=sample_meta,
    lang=lang,
)

with header_export_slot.popover(t(lang, "export_btn_header"), icon=":material/download:", width="stretch"):
    st.caption(t(lang, "export_hint"))
    st.download_button(
        t(lang, "export_html_btn"),
        data=html_report_bytes,
        file_name=f"crania_ai_report_{st.session_state.head_mode}.html",
        mime="text/html",
        icon=":material/description:",
        width="stretch",
        key=f"hdr_dl_html_{series_identity}",
    )
    st.download_button(
        t(lang, "export_json_btn"),
        data=json_report_bytes,
        file_name=f"crania_ai_summary_{st.session_state.head_mode}.json",
        mime="application/json",
        icon=":material/data_object:",
        width="stretch",
        key=f"hdr_dl_json_{series_identity}",
    )

with col_dock:
    st.html(
        render_hero_decision_card(
            results=results,
            subtype_stats=subtype_series_stats,
            urgency_level=urgency_level,
            urgency_badge=urgency_badge,
            urgency_reason=urgency_reason,
            active_mode=st.session_state.head_mode,
            lang=lang,
        )
    )

    qa_peak, qa_next = st.columns(2, gap="small")
    with qa_peak:
        if st.button(
            t(lang, "quick_jump_peak"),
            icon=":material/my_location:",
            width="stretch",
            key=f"qa_peak_{series_identity}",
        ):
            if st.session_state.selected_slice_idx != highest_slice_idx:
                st.session_state.selected_slice_idx = highest_slice_idx
                st.session_state.py_sync_seq += 1
                st.rerun()
    with qa_next:
        pos_indices = results.get("positive_slice_indices", [])
        if st.button(
            t(lang, "quick_jump_next_pos"),
            icon=":material/skip_next:",
            width="stretch",
            disabled=len(pos_indices) == 0,
            key=f"qa_next_pos_{series_identity}",
        ):
            next_candidates = [i for i in pos_indices if i > curr_slice_idx]
            target_pos_idx = next_candidates[0] if next_candidates else pos_indices[0]
            if st.session_state.selected_slice_idx != target_pos_idx:
                st.session_state.selected_slice_idx = target_pos_idx
                st.session_state.py_sync_seq += 1
                st.rerun()

    qa_prof, qa_rules = st.columns([1.18, 0.92], gap="small")
    with qa_prof:
        if st.button(
            t(lang, "dock_tab_profile"),
            icon=":material/show_chart:",
            width="stretch",
            key=f"btn_open_prof_dlg_{series_identity}",
        ):
            show_profile_mode_dialog(
                score_timeline=score_timeline,
                slice_thresh=slice_thresh,
                curr_slice_idx=curr_slice_idx,
                best_run_slices=best_run_slices,
                is_short_series=results["is_short_series"],
                triase_res=triase_res,
                seimbang_res=seimbang_res,
                probs=probs,
                config=config,
                subtype_series_stats=subtype_series_stats,
                active_mode=st.session_state.head_mode,
                theme_mode=theme_mode,
                lang=lang,
                series_identity=series_identity,
                n_slices=len(slices_data),
            )
    with qa_rules:
        with st.popover(t(lang, "urgency_info_btn"), icon=":material/info:", width="stretch"):
            st.markdown(t(lang, "urgency_tooltip_body"))

    if st.session_state.min_pos_slices != DEFAULT_MIN_RUN:
        st.caption(f":material/warning: {t(lang, 'min_run_nondefault_note', val=st.session_state.min_pos_slices)}")

    dock_sub, dock_exp = st.tabs([
        f":material/bar_chart: {t(lang, 'dock_tab_subtypes')}",
        f":material/download: {t(lang, 'dock_tab_export')}",
    ])

    with dock_sub:
        curr_details = results["slice_details"][curr_slice_idx]
        st.html(render_subtype_bars(curr_details, config, curr_slice_idx, lang=lang))

        if not results["is_short_series"]:
            st.html(render_aggregation_card(results, lang=lang))

    with dock_exp:
        st.caption(t(lang, "export_hint"))
        st.download_button(
            t(lang, "export_html_btn"),
            data=html_report_bytes,
            file_name=f"crania_ai_report_{st.session_state.head_mode}.html",
            mime="text/html",
            icon=":material/description:",
            width="stretch",
            key=f"dock_dl_html_{series_identity}",
        )
        st.download_button(
            t(lang, "export_json_btn"),
            data=json_report_bytes,
            file_name=f"crania_ai_summary_{st.session_state.head_mode}.json",
            mime="application/json",
            icon=":material/data_object:",
            width="stretch",
            key=f"dock_dl_json_{series_identity}",
        )

st.markdown(f'<div class="crania-footer">{t(lang, "disclaimer")}</div>', unsafe_allow_html=True)
