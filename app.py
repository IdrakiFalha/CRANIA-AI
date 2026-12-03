"""CRANIA-AI: Cranial Radiological Analysis for Neuro-hemorrhage Identification using AI.
Supports Intracranial Hemorrhage (ICH) triage and Grad-CAM spatial localization on Head CT.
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
from src.i18n import APP_EXPANSION, APP_NAME, t
from src.inference import aggregate_head_results, run_batch_inference
from src.model_loader import load_head_model
from src.preprocess import (
    apply_window,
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
    """Build raw RGB [0, 1] visualization image without invoking any model or config."""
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

lang = st.session_state.lang

# ---------------------------------------------------------
# Top Bar: Brand | Language | Help | Settings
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

# ---------------------------------------------------------
# Active Scan Routing (Head-Only Guard)
# ---------------------------------------------------------
sample_meta = slices_data[0]["metadata"]
auto_modality, router_reason, _ = detect_modality(sample_meta)
modality_tag = "CT · KEPALA (ICH)" if auto_modality != "non_kepala" else "NON-KEPALA"

if st.session_state.selected_slice_idx >= len(slices_data):
    st.session_state.selected_slice_idx = 0
curr_slice_idx = st.session_state.selected_slice_idx

kvp_val = sample_meta.get("KVP", "N/A")
ma_val = sample_meta.get("XRayTubeCurrent", "N/A")
spacing_raw = sample_meta.get("PixelSpacing", ["0.48", "0.48"])
spacing_val = spacing_raw[0] if isinstance(spacing_raw, (list, tuple)) and spacing_raw else spacing_raw
try:
    fov_val = f"{float(spacing_val) * 512:.1f}"
except Exception:
    fov_val = "250.0"

# Case 1: Clearly Non-Head CT -> DO NOT run model, show raw viewer only
if auto_modality == "non_kepala":
    raw_display_images = [build_raw_display_image(s, target_size=224) for s in slices_data]
    if col_left is not None:
        with col_left:
            first_thumb_b64 = img_to_b64((raw_display_images[0] * 255).astype(np.uint8), fmt="JPEG")
            st.markdown(render_series_card(first_thumb_b64, len(slices_data), modality_tag, lang=lang), unsafe_allow_html=True)
            st.markdown(render_patient_info_card(sample_meta, lang=lang), unsafe_allow_html=True)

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
        selected_raw = render_client_dicom_viewer(
            slices_data=raw_client_slices,
            overlays_dict={},
            current_idx=curr_slice_idx,
            peak_idx=0,
            threshold=1.0,
            view_mode="orig",
            layout_mode="1x1",
            series_label=t(lang, "series_anon_label"),
            modality_tag=modality_tag,
            window_label="Raw (W:80 L:40)",
            fov=f"{fov_val} mm",
            kvp=f"{kvp_val} kV",
            ma=f"{ma_val} mA",
            thickness=f"{sample_meta.get('SliceThickness', 'N/A')} mm",
            raw_only=True,
            key=f"cine_viewer_raw_{len(slices_data)}",
        )
        if selected_raw != curr_slice_idx and 0 <= selected_raw < len(slices_data):
            st.session_state.selected_slice_idx = selected_raw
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
# Case 2: Head CT or Ambiguous/Empty Metadata -> Run Head Model Inference
# ---------------------------------------------------------
model, config = get_cached_head_model(mode=st.session_state.head_mode)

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
results = aggregate_head_results(probs, config, min_positive_slices=st.session_state.min_pos_slices)
score_timeline = results["any_scores"]
threshold_val = float(results["thresholds"]["any"])
best_run_slices = results.get("best_run_slices", [])

urgency_level, urgency_badge, urgency_reason = compute_urgency(results, lang=lang)

# Left Panel: Series, Patient Info, Router Banner
if col_left is not None:
    with col_left:
        first_thumb_b64 = img_to_b64((display_images[0] * 255).astype(np.uint8), fmt="JPEG")
        st.markdown(render_series_card(first_thumb_b64, len(slices_data), modality_tag, lang=lang), unsafe_allow_html=True)
        st.markdown(render_patient_info_card(sample_meta, lang=lang), unsafe_allow_html=True)

        if auto_modality == "ambigu":
            st.warning(t(lang, "router_unverified", reason=router_reason))
        if has_non_dicom:
            st.info(t(lang, "non_dicom_info"))

# Compute Grad-CAM for active slice
target_cls_idx = config["labels"].index("any")
sub_scores = {
    name: float(probs[curr_slice_idx][idx])
    for idx, name in enumerate(config["labels"])
    if name != "any"
}
highest_sub_name, highest_sub_score = max(sub_scores.items(), key=lambda x: x[1])
if highest_sub_score >= config["thresholds"][highest_sub_name]:
    target_cls_idx = config["labels"].index(highest_sub_name)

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

    current_score = float(score_timeline[curr_slice_idx])
    slice_thresh = float(results["thresholds"]["any"])
    is_slice_above_threshold = current_score >= slice_thresh
    is_gated = (not is_slice_above_threshold) and (view_opt in (t(lang, "toolbar_view_gradcam"), t(lang, "toolbar_view_target")))

    matrix_size = int(config.get("img_size", 224))
    if len(slices_data) > 80:
        st.info(t(lang, "payload_notice", n=len(slices_data), res=matrix_size))

    client_slices = []
    for s_idx, d_img in enumerate(display_images):
        b_img = np.stack([d_img[..., 0]] * 3, axis=-1) if is_grayscale else d_img
        b_u8 = (b_img * 255).astype(np.uint8)
        client_slices.append({
            "baseUri": img_to_b64(b_u8, fmt="JPEG"),
            "score": float(score_timeline[s_idx]),
        })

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
        thickness=f"{sample_meta.get('SliceThickness', 'N/A')} mm",
        key=f"cine_viewer_kepala_{len(slices_data)}",
    )

    if selected_from_client != curr_slice_idx and selected_from_client < len(slices_data):
        st.session_state.selected_slice_idx = selected_from_client
        st.rerun()

    st.markdown(f'<div class="crania-model-caption">{t(lang, "viewport_caption")}</div>', unsafe_allow_html=True)
    if is_gated:
        st.caption(t(lang, "gating_note", score=current_score, thresh=slice_thresh))

# ---------------------------------------------------------
# Right Panel: Urgency Badge, Aggregation, Subtype Bars, Top-3 Slices
# ---------------------------------------------------------
with col_right:
    st.html(render_urgency_card(urgency_level, urgency_badge, urgency_reason, lang=lang))
    st.html(render_aggregation_card(results, lang=lang))

    curr_details = results["slice_details"][curr_slice_idx]
    st.html(render_subtype_bars(curr_details, config, curr_slice_idx, lang=lang))

    st.html(f'<div class="crania-card" style="margin-bottom:6px;"><div class="crania-card-header" style="margin-bottom:0;"><span>{t(lang, "top_slices_title")}</span></div></div>')
    showcase_indices = results["top_slices"][:3] if len(results["top_slices"]) >= 3 else list(range(len(slices_data)))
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
        if st.button(t(lang, "select_slice_btn", n=s_idx + 1), key=f"btn_top_slice_{s_idx}", width="stretch"):
            st.session_state.selected_slice_idx = s_idx
            st.rerun()

# ---------------------------------------------------------
# Bottom: Interactive Probability Timeline + Persistent Disclaimer
# ---------------------------------------------------------
timeline_fig = create_slice_timeline_chart(
    score_timeline,
    slice_thresh,
    curr_slice_idx,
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

st.markdown(f'<div class="crania-footer">{t(lang, "disclaimer")}</div>', unsafe_allow_html=True)
