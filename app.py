"""CRANIA-AI: Cranial Radiological Analysis for Neuro-hemorrhage Identification using AI.
Head CT Intracranial Hemorrhage (ICH) triage and Grad-CAM spatial localization console.
"""

import base64
import hashlib
import io
from typing import Any, Dict, List

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.dicom_viewer import render_client_dicom_viewer
from src.gradcam import GradCAM, render_slice_overlay_layer, select_head_gradcam_class
from src.i18n import APP_EXPANSION, APP_NAME, t
from src.inference import DEFAULT_MIN_RUN, aggregate_head_results, analyze_head_series
from src.model_loader import load_head_model
from src.preprocess import apply_window, unpack_and_group_series
from src.ui_components import (
    compute_urgency,
    create_slice_timeline_chart,
    load_theme_css,
    render_aggregation_card,
    render_patient_info_card,
    render_series_card,
    render_subtype_bars,
    render_urgency_card,
)

# ---------------------------------------------------------
# Page Configuration & Centralized Theme
# ---------------------------------------------------------
st.set_page_config(
    page_title="CRANIA-AI - Triase Pendarahan CT Kepala",
    page_icon=":material/radiology:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(load_theme_css(), unsafe_allow_html=True)


# ---------------------------------------------------------
# Model Caching via st.cache_resource (CPU only)
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model CT Kepala...")
def get_cached_head_model(mode: str):
    return load_head_model(mode=mode)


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


# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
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
if "left_panel_open" not in st.session_state:
    st.session_state.left_panel_open = True
if "active_series_idx" not in st.session_state:
    st.session_state.active_series_idx = 0
if "last_upload_sig" not in st.session_state:
    st.session_state.last_upload_sig = ""
if "last_series_identity" not in st.session_state:
    st.session_state.last_series_identity = ""
if "active_analysis_cache" not in st.session_state:
    st.session_state.active_analysis_cache = {}

lang = st.session_state.lang

# ---------------------------------------------------------
# Top Bar: Brand | Expansion | Language | Help | Settings
# ---------------------------------------------------------
tb_brand, tb_spacer, tb_lang, tb_help, tb_cfg = st.columns(
    [2.8, 1.8, 0.9, 0.9, 1.0],
    vertical_alignment="center",
)

with tb_brand:
    st.markdown(
        f"""
        <div class="crania-brand" title="{APP_EXPANSION}">
            <span class="crania-brand-dot"></span>
            <span>{APP_NAME}</span>
            <span style="font-weight:400;font-size:0.82rem;color:#8a99a4;">— {t(lang, 'app_subtitle')}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tb_spacer:
    st.markdown(
        f'<div style="font-size:0.74rem;color:#8a99a4;text-align:right;">{APP_EXPANSION}</div>',
        unsafe_allow_html=True,
    )

with tb_lang:
    chosen_lang = st.segmented_control(
        t(lang, "lang_label"),
        options=["ID", "EN"],
        default="ID" if lang == "id" else "EN",
        label_visibility="collapsed",
        key="lang_toggle_ctrl",
    )
    if chosen_lang:
        new_lang = chosen_lang.lower()
        if new_lang != st.session_state.lang:
            st.session_state.lang = new_lang
            st.rerun()

with tb_help:
    with st.popover(t(lang, "help_btn"), icon=":material/keyboard:", width="stretch"):
        st.markdown(f"**{t(lang, 'shortcuts_title')}**")
        for shortcut_key, desc in t(lang, "shortcuts_list"):
            st.markdown(f"- `{shortcut_key}` — {desc}")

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

# ---------------------------------------------------------
# 3-Zone Main Workspace
# ---------------------------------------------------------
if st.session_state.left_panel_open:
    col_left, col_center, col_right = st.columns([1.05, 2.55, 1.15])
else:
    col_left = None
    col_center, col_right = st.columns([3.4, 1.2])

if col_left is not None:
    with col_left:
        lh_title, lh_btn = st.columns([3, 1], vertical_alignment="center")
        with lh_title:
            st.markdown(
                f'<div style="font-size:0.78rem;font-weight:600;color:#8a99a4;text-transform:uppercase;letter-spacing:0.05em;">{t(lang, "panel_left_title")}</div>',
                unsafe_allow_html=True,
            )
        with lh_btn:
            if st.button("", icon=":material/left_panel_close:", help=t(lang, "collapse_left"), key="btn_collapse_left"):
                st.session_state.left_panel_open = False
                st.rerun()

        uploaded_files = st.file_uploader(
            t(lang, "upload_label"),
            type=["dcm", "dicom", "zip", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            help=t(lang, "upload_help"),
            key="main_file_uploader",
        )
else:
    uploaded_files = st.session_state.get("main_file_uploader")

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

# Empty State (Before Upload)
if not series_groups:
    st.session_state.active_analysis_cache = {}
    with col_center:
        if not st.session_state.left_panel_open:
            if st.button(t(lang, "expand_left"), icon=":material/left_panel_open:", key="btn_expand_left_empty"):
                st.session_state.left_panel_open = True
                st.rerun()
        st.markdown(
            f"""
            <div class="crania-viewport-box" style="flex-direction:column;gap:8px;padding:32px;">
                <div style="font-size:1.1rem;font-weight:600;color:#d7e0e5;">{t(lang, 'viewport_empty_title')}</div>
                <div style="font-size:0.86rem;color:#8a99a4;max-width:440px;text-align:center;line-height:1.5;">
                    {t(lang, 'viewport_empty_desc')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        st.markdown(
            f'<div class="crania-card"><div class="crania-card-header"><span>{t(lang, "urgency_title")}</span></div>'
            f'<div style="color:#8a99a4;font-size:0.8rem;">—</div></div>',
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

# Build anonymous series summaries & selector for multi-series ZIPs
series_summaries = []
for idx, grp in enumerate(series_groups):
    preview_arr = build_raw_display_image(grp["slices"][0], target_size=64)
    series_summaries.append({
        "label": t(lang, "series_item_label", idx=idx + 1),
        "n_slices": grp["n_slices"],
        "thumb_b64": img_to_b64((preview_arr * 255).astype(np.uint8), fmt="JPEG"),
    })

if col_left is not None and len(series_groups) > 1:
    with col_left:
        series_options = [
            f"{s['label']} · {s['n_slices']} slice" for s in series_summaries
        ]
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
kvp_val = sample_meta.get("KVP", "N/A")
ma_val = sample_meta.get("XRayTubeCurrent", "N/A")
spacing_raw = sample_meta.get("PixelSpacing", ["0.48", "0.48"])
spacing_val = spacing_raw[0] if isinstance(spacing_raw, (list, tuple)) and spacing_raw else spacing_raw
try:
    fov_val = f"{float(spacing_val) * 512:.1f}"
except Exception:
    fov_val = "250.0"

# ---------------------------------------------------------
# Run Router & Head Series Analysis (Single-Series Cache)
# ---------------------------------------------------------
analysis_cache_key = f"{series_identity}::mode_{st.session_state.head_mode}"
if analysis_cache_key not in st.session_state.active_analysis_cache:
    analysis_out = analyze_head_series(
        slices_data=slices_data,
        mode=st.session_state.head_mode,
        min_positive_slices=st.session_state.min_pos_slices,
        model_loader_fn=get_cached_head_model,
    )
    # Store ONLY the currently active series so switching series always triggers a fresh clean analysis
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

# ---------------------------------------------------------
# Case 1: Blocked Non-Head CT -> Show Banner & Raw Viewer Only
# ---------------------------------------------------------
if analysis_out["blocked"]:
    raw_display_images = [build_raw_display_image(s, target_size=224) for s in slices_data]
    if col_left is not None:
        with col_left:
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

    with col_center:
        if not st.session_state.left_panel_open:
            if st.button(t(lang, "expand_left"), icon=":material/left_panel_open:", key="btn_expand_left_blocked"):
                st.session_state.left_panel_open = True
                st.rerun()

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
            kvp=f"{kvp_val} kV",
            ma=f"{ma_val} mA",
            thickness=f"{sample_meta.get('SliceThickness', 'N/A')} mm",
            raw_only=True,
            key=f"cine_viewer_raw_{series_identity}",
        )
        if client_nonce is not None and client_nonce != st.session_state.last_client_nonce:
            st.session_state.last_client_nonce = client_nonce
            if 0 <= client_idx < len(slices_data) and client_idx != curr_slice_idx:
                st.session_state.selected_slice_idx = client_idx
                st.rerun()

        st.info(t(lang, "raw_viewer_notice"))

    with col_right:
        st.markdown(
            f'<div class="crania-card"><div class="crania-card-header"><span>{t(lang, "urgency_title")}</span></div>'
            f'<div style="color:#8a99a4;font-size:0.82rem;">—</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(f'<div class="crania-footer">{t(lang, "disclaimer")}</div>', unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------
# Case 2: Head CT or Ambiguous Metadata -> Display Analysis
# ---------------------------------------------------------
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

# Left Panel: Series List, Patient Info, Router & Non-DICOM Warnings
if col_left is not None:
    with col_left:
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

# ---------------------------------------------------------
# Center Zone: Toolbar + Viewport + Cine Controls
# ---------------------------------------------------------
with col_center:
    if not st.session_state.left_panel_open:
        if st.button(t(lang, "expand_left"), icon=":material/left_panel_open:", key="btn_expand_left"):
            st.session_state.left_panel_open = True
            st.rerun()

    tb1, tb2, tb3 = st.columns([2.2, 1.5, 0.9], vertical_alignment="center")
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
        fmt_options = [t(lang, "toolbar_format_composite"), t(lang, "toolbar_format_grayscale")]
        color_choice = st.segmented_control(
            "Format Citra",
            options=fmt_options,
            default=fmt_options[0],
            label_visibility="collapsed",
            key="toolbar_fmt_seg",
        ) or fmt_options[0]

    with tb3:
        layout_options = [t(lang, "toolbar_layout_1x1"), t(lang, "toolbar_layout_1x2")]
        layout_choice = st.segmented_control(
            "Layout",
            options=layout_options,
            default=layout_options[0],
            label_visibility="collapsed",
            key="toolbar_layout_seg",
        ) or layout_options[0]

    is_grayscale = color_choice == t(lang, "toolbar_format_grayscale")
    layout_mode = "1x2" if layout_choice == t(lang, "toolbar_layout_1x2") else "1x1"
    window_label = "W:80 L:40" if is_grayscale else "3-Win"
    matrix_size = int(config.get("img_size", 224))

    if view_opt == t(lang, "toolbar_view_gradcam"):
        view_mode_code = "gradcam"
    elif view_opt == t(lang, "toolbar_view_target"):
        view_mode_code = "target"
    elif view_opt == t(lang, "toolbar_view_orig"):
        view_mode_code = "orig"
    else:
        view_mode_code = "heatmap"

    # CPU analysis timing & processed slice count
    st.caption(f"⏱️ {t(lang, 'analysis_stats', sec=elapsed_sec, n=len(slices_data))}")

    client_slices = []
    for s_idx, d_img in enumerate(display_images):
        b_img = np.stack([d_img[..., 0]] * 3, axis=-1) if is_grayscale else d_img
        b_u8 = (b_img * 255).astype(np.uint8)
        client_slices.append({
            "baseUri": img_to_b64(b_u8, fmt="JPEG"),
            "score": float(score_timeline[s_idx]),
        })

    # Send ONLY the layer needed by the selected mode; strictly gate slices < slice_thresh
    client_overlays: Dict[int, str] = {}
    need_overlays = (view_mode_code != "orig") or (layout_mode == "1x2")
    effective_layer_mode = "target" if (view_mode_code == "orig" and layout_mode == "1x2") else view_mode_code

    if need_overlays:
        top_pos_indices = [
            idx for idx in results["sorted_indices"] if score_timeline[idx] >= slice_thresh
        ][:30]
        if score_timeline[curr_slice_idx] >= slice_thresh and curr_slice_idx not in top_pos_indices:
            top_pos_indices.append(curr_slice_idx)

        for p_idx in top_pos_indices:
            cls_idx, _ = select_head_gradcam_class(probs[p_idx], config)
            p_tensor = torch.from_numpy(tensors_list[p_idx]).unsqueeze(0)
            p_heat = gradcam_engine.generate(p_tensor, class_idx=cls_idx)
            p_base = (
                np.stack([display_images[p_idx][..., 0]] * 3, axis=-1)
                if is_grayscale
                else display_images[p_idx].copy()
            )
            layer_rgb = render_slice_overlay_layer(p_base, p_heat, mode=effective_layer_mode)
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
        series_label=active_series_label,
        modality_tag=modality_tag,
        window_label=window_label,
        fov=f"{fov_val} mm",
        kvp=f"{kvp_val} kV",
        ma=f"{ma_val} mA",
        thickness=f"{sample_meta.get('SliceThickness', 'N/A')} mm",
        key=f"cine_viewer_{series_identity}",
    )

    if client_nonce is not None and client_nonce != st.session_state.last_client_nonce:
        st.session_state.last_client_nonce = client_nonce
        if 0 <= client_idx < len(slices_data) and client_idx != curr_slice_idx:
            st.session_state.selected_slice_idx = client_idx
            st.rerun()

    # Mandatory non-segmentation caption always present below viewport
    st.markdown(f'<div class="crania-model-caption">{t(lang, "viewport_caption")}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# Right Panel: Urgency Badge, Aggregation (if >= MIN_RUN), Subtype Bars, Top-3 Slices
# ---------------------------------------------------------
with col_right:
    st.html(render_urgency_card(urgency_level, urgency_badge, urgency_reason, lang=lang))

    if st.session_state.min_pos_slices != DEFAULT_MIN_RUN:
        st.caption(f"⚠️ {t(lang, 'min_run_nondefault_note', val=st.session_state.min_pos_slices)}")

    # Do NOT render patient-level aggregation card when series is shorter than MIN_RUN
    if not results["is_short_series"]:
        st.html(render_aggregation_card(results, lang=lang))

    curr_details = results["slice_details"][curr_slice_idx]
    st.html(render_subtype_bars(curr_details, config, curr_slice_idx, lang=lang))

    # Unified single-container card for Top-3 Slices (no split HTML tags)
    with st.container(border=True):
        st.markdown(
            f'<div class="crania-card-header" style="margin-bottom:6px;"><span>{t(lang, "top_slices_title")}</span></div>',
            unsafe_allow_html=True,
        )
        showcase_indices = (
            results["top_slices"][:3]
            if len(results["top_slices"]) >= 3
            else list(range(len(slices_data)))
        )
        for s_idx in showcase_indices:
            s_score = float(score_timeline[s_idx])
            is_pos = s_score >= slice_thresh
            is_active = s_idx == curr_slice_idx
            thumb_b64 = img_to_b64((display_images[s_idx] * 255).astype(np.uint8), fmt="JPEG")
            active_cls = "active" if is_active else ""
            s_col = "#ef4444" if is_pos else "#2dd4bf"

            st.html(
                f'<div class="crania-thumb-card {active_cls}">'
                f'<div class="crania-thumb-head">'
                f'<span style="color:#8a99a4;">Slice #{s_idx + 1}</span>'
                f'<span style="color:{s_col};font-weight:600;">{s_score:.4f}</span>'
                f'</div>'
                f'<img src="{thumb_b64}" alt="Top slice {s_idx + 1}" style="width:100%;max-height:80px;object-fit:contain;background:#000;border-radius:3px;display:block;" />'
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

# ---------------------------------------------------------
# Bottom: Interactive Model Score Timeline + Persistent Disclaimer
# ---------------------------------------------------------
timeline_fig = create_slice_timeline_chart(
    score_timeline,
    slice_thresh,
    curr_slice_idx,
    lang=lang,
    best_run_slices=best_run_slices if not results["is_short_series"] else None,
)

chart_event = st.plotly_chart(
    timeline_fig,
    width="stretch",
    on_select="rerun",
    selection_mode="points",
    key=f"timeline_plotly_chart_{series_identity}",
)

if chart_event and isinstance(chart_event, dict):
    pts = chart_event.get("selection", {}).get("points", [])
    if pts:
        clicked_x = int(pts[0].get("x", curr_slice_idx + 1)) - 1
        if 0 <= clicked_x < len(slices_data) and clicked_x != curr_slice_idx:
            st.session_state.selected_slice_idx = clicked_x
            st.session_state.py_sync_seq += 1
            st.rerun()

st.markdown(f'<div class="crania-footer">{t(lang, "disclaimer")}</div>', unsafe_allow_html=True)
