"""SCOPE-AI: Clinical Trauma CT Triage & Spatial Localization Dashboard.
Supports CT Kepala (RSNA ICH Multi-label) and CT Abdomen (RATIC Trauma Extravasation).
"""

import base64
import io
import re
import zipfile
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.dicom_viewer import render_client_dicom_viewer
from src.gradcam import GradCAM, draw_surgical_target, overlay_gradcam
from src.i18n import t
from src.inference import (
    aggregate_abdomen_results,
    aggregate_head_results,
    run_batch_inference,
)
from src.model_loader import load_abdomen_model, load_head_model
from src.preprocess import (
    dicom_to_hu,
    extract_dicom_metadata,
    get_slice_sort_key,
    preprocess_hu_volume_slice,
    preprocess_standard_image,
    read_dicom_bytes,
)
from src.router import detect_modality
from src.ui_components import (
    compute_urgency,
    create_slice_timeline_chart,
    load_theme_css,
    render_aggregation_card,
    render_patient_info_card,
    render_series_card,
    render_subtype_bars,
    render_urgency_card,
    render_viewport_html,
)

# ---------------------------------------------------------
# Page Configuration & Centralized Theme
# ---------------------------------------------------------
st.set_page_config(
    page_title="SCOPE-AI // Trauma CT Triage",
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


@st.cache_resource(show_spinner="Memuat model CT Abdomen...")
def get_cached_abdomen_model():
    return load_abdomen_model()


def img_to_b64(img_array: np.ndarray, fmt: str = "PNG") -> str:
    """Convert uint8 (H,W,3) numpy array to base64 data URI in memory."""
    pil_img = Image.fromarray(img_array.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    b64str = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64str}"


# ---------------------------------------------------------
# Helper: Process Uploaded Files in Memory (Zero Disk Write)
# ---------------------------------------------------------
def process_uploaded_files(uploaded_files) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Unpack raw uploaded files or ZIP archives entirely in memory."""
    slices_data: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for file in uploaded_files:
        name = file.name.lower()
        file_bytes = file.read()

        if name.endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(file_bytes)) as z:
                    file_list = [
                        fn for fn in z.namelist()
                        if not fn.startswith("__MACOSX") and not fn.endswith("/")
                    ]
                    for idx, filename in enumerate(file_list):
                        inner_bytes = z.read(filename)
                        fn_lower = filename.lower()
                        digits = re.findall(r"\d+", filename)
                        seq_sort = float(digits[-1]) if digits else float(idx)

                        if fn_lower.endswith((".png", ".jpg", ".jpeg")):
                            slices_data.append({
                                "is_dicom": False,
                                "raw_bytes": inner_bytes,
                                "metadata": {
                                    "Modality": "Preprocessed PNG",
                                    "SeriesDescription": "RSNA ICH 3-Window",
                                    "ProtocolName": "TRAUMA PROTOCOL",
                                },
                                "sort_key": seq_sort,
                                "filename": filename,
                            })
                        else:
                            try:
                                dcm = read_dicom_bytes(inner_bytes)
                                meta = extract_dicom_metadata(dcm)
                                sort_key = get_slice_sort_key(dcm)
                                hu = dicom_to_hu(dcm)
                                slices_data.append({
                                    "is_dicom": True,
                                    "hu": hu,
                                    "metadata": meta,
                                    "sort_key": sort_key,
                                    "filename": filename,
                                })
                            except Exception:
                                try:
                                    Image.open(io.BytesIO(inner_bytes))
                                    slices_data.append({
                                        "is_dicom": False,
                                        "raw_bytes": inner_bytes,
                                        "metadata": {"Modality": "Preprocessed Image"},
                                        "sort_key": seq_sort,
                                        "filename": filename,
                                    })
                                except Exception:
                                    pass
            except Exception as e:
                warnings.append(f"Gagal mengekstrak berkas ZIP {file.name}: {e}")

        elif name.endswith((".png", ".jpg", ".jpeg")):
            digits = re.findall(r"\d+", file.name)
            seq_sort = float(digits[-1]) if digits else float(len(slices_data))
            slices_data.append({
                "is_dicom": False,
                "raw_bytes": file_bytes,
                "metadata": {
                    "Modality": "Preprocessed PNG",
                    "SeriesDescription": "RSNA ICH 3-Window",
                    "ProtocolName": "TRAUMA PROTOCOL",
                },
                "sort_key": seq_sort,
                "filename": file.name,
            })
        else:
            try:
                dcm = read_dicom_bytes(file_bytes)
                meta = extract_dicom_metadata(dcm)
                sort_key = get_slice_sort_key(dcm)
                hu = dicom_to_hu(dcm)
                slices_data.append({
                    "is_dicom": True,
                    "hu": hu,
                    "metadata": meta,
                    "sort_key": sort_key,
                    "filename": file.name,
                })
            except Exception:
                try:
                    Image.open(io.BytesIO(file_bytes))
                    slices_data.append({
                        "is_dicom": False,
                        "raw_bytes": file_bytes,
                        "metadata": {"Modality": "Preprocessed Image"},
                        "sort_key": float(len(slices_data)),
                        "filename": file.name,
                    })
                except Exception:
                    warnings.append(f"Berkas {file.name} bukan format DICOM atau citra yang valid.")

    slices_data.sort(key=lambda s: s["sort_key"])
    return slices_data, warnings


# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
if "active_category" not in st.session_state:
    st.session_state.active_category = "kepala"
if "selected_slice_idx" not in st.session_state:
    st.session_state.selected_slice_idx = 0
if "head_mode" not in st.session_state:
    st.session_state.head_mode = "triase"
if "min_pos_slices" not in st.session_state:
    st.session_state.min_pos_slices = 2
if "lang" not in st.session_state:
    st.session_state.lang = "id"
if "left_panel_open" not in st.session_state:
    st.session_state.left_panel_open = True


def on_modality_radio_change():
    sel = st.session_state.get("modality_radio_key", "CT Kepala (ICH)")
    new_mod = "kepala" if "Kepala" in sel or "Head" in sel else "abdomen"
    if st.session_state.get("active_category") != new_mod:
        st.session_state.active_category = new_mod
        st.session_state.selected_slice_idx = 0


if "modality_radio_key" in st.session_state:
    sel_val = st.session_state["modality_radio_key"]
    st.session_state.active_category = "kepala" if ("Kepala" in sel_val or "Head" in sel_val) else "abdomen"

lang = st.session_state.lang
active_cat = st.session_state.active_category

# ---------------------------------------------------------
# Top Bar: Brand | Modality Tabs | Language | Help | Settings
# ---------------------------------------------------------
tb_brand, tb_mod, tb_lang, tb_help, tb_cfg = st.columns([1.4, 3.2, 0.9, 0.9, 1.0], vertical_alignment="center")

with tb_brand:
    st.markdown(
        f"""
        <div class="scope-brand">
            <span class="scope-brand-dot"></span>
            <span>SCOPE-AI</span>
            <span style="font-weight:400;font-size:0.78rem;color:#8a99a4;">{t(lang, 'app_subtitle')}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tb_mod:
    mod_options = [t(lang, "tab_head"), t(lang, "tab_abdomen")]
    mod_idx = 0 if active_cat == "kepala" else 1
    c_rad, c_chip = st.columns([2.3, 1.3], vertical_alignment="center")
    with c_rad:
        st.radio(
            "Modalitas",
            mod_options,
            horizontal=True,
            index=mod_idx,
            key="modality_radio_key",
            on_change=on_modality_radio_change,
            label_visibility="collapsed",
        )
    with c_chip:
        if active_cat == "abdomen":
            st.markdown(f'<span class="scope-pilot-chip">{t(lang, "pilot_chip")}</span>', unsafe_allow_html=True)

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
        if active_cat == "kepala":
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
        else:
            st.caption(t(lang, "abdomen_settings_note"))

# ---------------------------------------------------------
# 3-Zone Main Workspace
# ---------------------------------------------------------
if st.session_state.left_panel_open:
    col_left, col_center, col_right = st.columns([1.05, 2.55, 1.15])
else:
    col_left = None
    col_center, col_right = st.columns([3.4, 1.2])

# Left Panel: Upload, Series List, Patient Info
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
    # Keep uploader accessible in session_state even when collapsed; offer expand button
    uploaded_files = st.session_state.get("main_file_uploader")

slices_data: List[Dict[str, Any]] = []
warnings: List[str] = []
if uploaded_files:
    slices_data, warnings = process_uploaded_files(uploaded_files)

for w in warnings:
    st.warning(w)

# Empty State (Before Upload)
if not slices_data:
    with col_center:
        if not st.session_state.left_panel_open:
            if st.button(t(lang, "expand_left"), icon=":material/left_panel_open:", key="btn_expand_left_empty"):
                st.session_state.left_panel_open = True
                st.rerun()
        st.markdown(
            f"""
            <div class="scope-viewport-box" style="flex-direction:column;gap:8px;padding:32px;">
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
            f'<div class="scope-card"><div class="scope-card-header"><span>{t(lang, "urgency_title")}</span></div>'
            f'<div style="color:#8a99a4;font-size:0.8rem;">—</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown(f'<div class="scope-footer">{t(lang, "disclaimer")}</div>', unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------
# Active Scan Processing, Router & Model Inference
# ---------------------------------------------------------
sample_meta = slices_data[0]["metadata"]
auto_modality, router_reason, _ = detect_modality(sample_meta)

if active_cat == "kepala":
    model, config = get_cached_head_model(mode=st.session_state.head_mode)
else:
    model, config = get_cached_abdomen_model()

tensors_list: List[np.ndarray] = []
display_images: List[np.ndarray] = []
has_non_dicom = False

for s in slices_data:
    if s["is_dicom"]:
        t_chw, disp_rgb = preprocess_hu_volume_slice(s["hu"], config)
    else:
        t_chw, disp_rgb, _ = preprocess_standard_image(s["raw_bytes"], config)
        has_non_dicom = True
    tensors_list.append(t_chw)
    display_images.append(disp_rgb)

probs = run_batch_inference(model, tensors_list, batch_size=16)

if active_cat == "kepala":
    results = aggregate_head_results(probs, config, min_positive_slices=st.session_state.min_pos_slices)
    score_timeline = results["any_scores"]
    threshold_val = float(results["thresholds"]["any"])
    score_prefix = "p(any)"
    best_run_slices = results.get("best_run_slices", [])
else:
    results = aggregate_abdomen_results(probs, config)
    score_timeline = results["slice_scores"]
    threshold_val = float(results["threshold_patient"])
    score_prefix = "p(ext)"
    best_run_slices = None

if st.session_state.selected_slice_idx >= len(slices_data):
    st.session_state.selected_slice_idx = 0
curr_slice_idx = st.session_state.selected_slice_idx

urgency_level, urgency_badge, urgency_reason = compute_urgency(results, active_cat, lang=lang)
modality_tag = "CT · KEPALA (ICH)" if active_cat == "kepala" else "CT · ABDOMEN (RATIC)"

# Left Panel: Series, Patient Info, Router Banner
if col_left is not None:
    with col_left:
        first_thumb_b64 = img_to_b64((display_images[0] * 255).astype(np.uint8), fmt="JPEG")
        st.markdown(render_series_card(first_thumb_b64, len(slices_data), modality_tag, lang=lang), unsafe_allow_html=True)
        st.markdown(render_patient_info_card(sample_meta, lang=lang), unsafe_allow_html=True)

        if auto_modality != "ambigu" and auto_modality != active_cat:
            st.info(t(lang, "router_suggest", mod=auto_modality.upper(), reason=router_reason))
        if has_non_dicom:
            st.info(t(lang, "non_dicom_info"))

# Compute Grad-CAM for active slice
target_cls_idx = 0
target_label_name = "any"
if active_cat == "kepala":
    sub_scores = {
        name: float(probs[curr_slice_idx][idx])
        for idx, name in enumerate(config["labels"])
        if name != "any"
    }
    highest_sub_name, highest_sub_score = max(sub_scores.items(), key=lambda x: x[1])
    if highest_sub_score >= config["thresholds"][highest_sub_name]:
        target_label_name = highest_sub_name
        target_cls_idx = config["labels"].index(highest_sub_name)
    else:
        target_label_name = "any"
        target_cls_idx = config["labels"].index("any")

gradcam_engine = GradCAM(model)
active_tensor = torch.from_numpy(tensors_list[curr_slice_idx]).unsqueeze(0)
heatmap = gradcam_engine.generate(active_tensor, class_idx=target_cls_idx)

# ---------------------------------------------------------
# Center Zone: Toolbar + Viewport + Cine Controls
# ---------------------------------------------------------
with col_center:
    if not st.session_state.left_panel_open:
        if st.button(t(lang, "expand_left"), icon=":material/left_panel_open:", key="btn_expand_left"):
            st.session_state.left_panel_open = True
            st.rerun()

    # Toolbar (Segmented Controls, no fake buttons)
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
            default=view_options[1],  # Default: Target (Grad-CAM + Target)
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

    raw_slice_img = display_images[curr_slice_idx]
    if is_grayscale:
        base_display_img = np.stack([raw_slice_img[..., 0]] * 3, axis=-1)
        window_label = "W:80 L:40"
    else:
        base_display_img = raw_slice_img.copy()
        window_label = "3-Win"

    current_score = float(score_timeline[curr_slice_idx])
    slice_thresh = float(results["thresholds"]["any"]) if active_cat == "kepala" else float(results["threshold_slice"])
    is_slice_above_threshold = current_score >= slice_thresh
    slice_urgency = "critical" if (is_slice_above_threshold and current_score >= 0.7) else ("urgent" if is_slice_above_threshold else "normal")

    orig_uint8 = (base_display_img * 255).astype(np.uint8)
    overlay_rgb = overlay_gradcam(base_display_img, heatmap, alpha=0.55)
    annotated_output, _ = draw_surgical_target(overlay_rgb, heatmap, min_activation=0.25)

    is_gated = False
    if view_opt == t(lang, "toolbar_view_gradcam"):
        if is_slice_above_threshold:
            primary_img = overlay_rgb
        else:
            primary_img = orig_uint8
            is_gated = True
    elif view_opt == t(lang, "toolbar_view_target"):
        if is_slice_above_threshold:
            primary_img = annotated_output
        else:
            primary_img = orig_uint8
            is_gated = True
    elif view_opt == t(lang, "toolbar_view_orig"):
        primary_img = orig_uint8
    else:
        hm_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        primary_img = cv2.cvtColor(hm_colored, cv2.COLOR_BGR2RGB)

    secondary_img = None
    if layout_mode == "1x2":
        primary_b64 = img_to_b64(orig_uint8)
        secondary_img = annotated_output if is_slice_above_threshold else orig_uint8
        secondary_b64 = img_to_b64(secondary_img)
    else:
        primary_b64 = img_to_b64(primary_img)
        secondary_b64 = None

    kvp_val = sample_meta.get("KVP", "N/A")
    ma_val = sample_meta.get("XRayTubeCurrent", "N/A")
    spacing_raw = sample_meta.get("PixelSpacing", ["0.48", "0.48"])
    spacing_val = spacing_raw[0] if isinstance(spacing_raw, (list, tuple)) and spacing_raw else spacing_raw
    try:
        fov_val = f"{float(spacing_val) * 512:.1f}"
    except Exception:
        fov_val = "250.0"

    matrix_size = int(config.get("img_size", 224))

    # Prepare preloaded slice payloads for client-side cine viewer
    # Base slices array with compressed JPEG/PNG data URIs
    max_preload_slices = 80
    stride = 1
    if len(slices_data) > max_preload_slices:
        stride = int(np.ceil(len(slices_data) / max_preload_slices))
        st.info(t(lang, "payload_notice", n=len(slices_data), res=matrix_size))

    client_slices = []
    for s_idx, d_img in enumerate(display_images):
        if is_grayscale:
            b_img = np.stack([d_img[..., 0]] * 3, axis=-1)
        else:
            b_img = d_img
        b_u8 = (b_img * 255).astype(np.uint8)
        client_slices.append({
            "baseUri": img_to_b64(b_u8, fmt="JPEG"),
            "score": float(score_timeline[s_idx]),
        })

    # Cache overlays for gated slices (top-K slices above threshold + current slice)
    client_overlays = {}
    top_pos_indices = [idx for idx in results["sorted_indices"] if score_timeline[idx] >= slice_thresh][:30]
    if curr_slice_idx not in top_pos_indices and is_slice_above_threshold:
        top_pos_indices.append(curr_slice_idx)

    for p_idx in top_pos_indices:
        p_tensor = torch.from_numpy(tensors_list[p_idx]).unsqueeze(0)
        p_heat = gradcam_engine.generate(p_tensor, class_idx=target_cls_idx)
        p_base = np.stack([display_images[p_idx][..., 0]] * 3, axis=-1) if is_grayscale else display_images[p_idx].copy()
        p_overlay = overlay_gradcam(p_base, p_heat, alpha=0.55)
        p_annotated, _ = draw_surgical_target(p_overlay, p_heat, min_activation=0.25)
        client_overlays[p_idx] = img_to_b64(p_annotated, fmt="JPEG")

    # Mount Phase 2 Client-side Cine Viewer Component
    highest_slice_idx = int(results["sorted_indices"][0])
    selected_from_client = render_client_dicom_viewer(
        slices_data=client_slices,
        overlays_dict=client_overlays,
        current_idx=curr_slice_idx,
        peak_idx=highest_slice_idx,
        threshold=slice_thresh,
        view_mode="target" if view_opt == t(lang, "toolbar_view_target") else ("gradcam" if view_opt == t(lang, "toolbar_view_gradcam") else ("orig" if view_opt == t(lang, "toolbar_view_orig") else "heatmap")),
        layout_mode=layout_mode,
        series_label=t(lang, "series_anon_label"),
        modality_tag=modality_tag,
        window_label=window_label,
        fov=f"{fov_val} mm",
        kvp=f"{kvp_val} kV",
        ma=f"{ma_val} mA",
        thickness=f"{sample_meta.get('SliceThickness', '3.0')} mm",
        key=f"cine_viewer_{active_cat}_{len(slices_data)}",
    )

    if selected_from_client != curr_slice_idx and selected_from_client < len(slices_data):
        st.session_state.selected_slice_idx = selected_from_client
        st.rerun()

    # Mandatory caption below image
    st.markdown(f'<div class="scope-model-caption">{t(lang, "viewport_caption")}</div>', unsafe_allow_html=True)
    if is_gated:
        st.caption(t(lang, "gating_note", score=current_score, thresh=slice_thresh))

# ---------------------------------------------------------
# Right Panel: Urgency Badge, Aggregation, Top-3 Slices, Subtype Bars
# ---------------------------------------------------------
with col_right:
    st.html(render_urgency_card(urgency_level, urgency_badge, urgency_reason, lang=lang))
    st.html(render_aggregation_card(results, active_cat, lang=lang))

    if active_cat == "kepala":
        curr_details = results["slice_details"][curr_slice_idx]
        st.html(render_subtype_bars(curr_details, config, curr_slice_idx, lang=lang))

    st.html(f'<div class="scope-card"><div class="scope-card-header"><span>{t(lang, "top_slices_title")}</span></div>')
    showcase_indices = results["top_slices"][:3] if len(results["top_slices"]) >= 3 else list(range(len(slices_data)))
    for s_idx in showcase_indices:
        s_score = float(score_timeline[s_idx])
        is_pos = s_score >= slice_thresh
        is_active = s_idx == curr_slice_idx
        thumb_b64 = img_to_b64((display_images[s_idx] * 255).astype(np.uint8), fmt="JPEG")
        active_cls = "active" if is_active else ""
        s_col = "#ef4444" if is_pos else "#2dd4bf"

        st.markdown(
            f'<div class="scope-thumb-card {active_cls}">'
            f'<div class="scope-thumb-head">'
            f'<span style="color:#8a99a4;">Slice #{s_idx + 1}</span>'
            f'<span style="color:{s_col};font-weight:600;">{s_score:.4f}</span>'
            f'</div>'
            f'<img src="{thumb_b64}" alt="Top slice {s_idx + 1}" style="width:100%;max-height:80px;object-fit:contain;background:#000;border-radius:3px;display:block;" />'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button(t(lang, "select_slice_btn", n=s_idx + 1), key=f"btn_top_slice_{s_idx}", width="stretch"):
            st.session_state.selected_slice_idx = s_idx
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Bottom: Interactive Probability Timeline + Persistent Disclaimer
# ---------------------------------------------------------
timeline_fig = create_slice_timeline_chart(
    score_timeline,
    slice_thresh if active_cat == "kepala" else float(results["threshold_patient"]),
    curr_slice_idx,
    modality=active_cat,
    lang=lang,
    best_run_slices=best_run_slices,
)

chart_event = st.plotly_chart(
    timeline_fig,
    width="stretch",
    on_select="rerun",
    selection_mode="points",
    key="timeline_plotly_chart",
)

if chart_event and isinstance(chart_event, dict):
    pts = chart_event.get("selection", {}).get("points", [])
    if pts:
        clicked_x = int(pts[0].get("x", curr_slice_idx + 1)) - 1
        if 0 <= clicked_x < len(slices_data) and clicked_x != curr_slice_idx:
            st.session_state.selected_slice_idx = clicked_x
            st.rerun()

st.markdown(f'<div class="scope-footer">{t(lang, "disclaimer")}</div>', unsafe_allow_html=True)
