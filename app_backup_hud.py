"""SCOPE-AI: Surgical Trauma HUD Decision Support Console.
Faithfully recreates the medical surgical workstation UI from the reference photo.
Supports CT Kepala (RSNA ICH Multi-label) and CT Abdomen (RATIC Trauma Extravasation).
"""

import base64
import io
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pydicom
import streamlit as st
import torch
from PIL import Image

from src.config_loader import load_abdomen_config, load_head_config
from src.gradcam import GradCAM, draw_surgical_target, overlay_gradcam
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
    CUSTOM_CSS,
    create_slice_timeline_chart,
    render_aggregation_card,
    render_patient_data_card,
    render_top_console_header,
)

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="SCOPE-AI // Medical Surgical Console",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------
# Model Caching via st.cache_resource
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model CT Kepala...")
def get_cached_head_model(mode: str):
    return load_head_model(mode=mode)


@st.cache_resource(show_spinner="Memuat model CT Abdomen...")
def get_cached_abdomen_model():
    return load_abdomen_model()


def img_to_b64(img_array: np.ndarray) -> str:
    """Convert uint8 (H,W,3) numpy array to base64 PNG data URI for inline HTML embedding."""
    pil_img = Image.fromarray(img_array.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    b64str = __import__("base64").b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{b64str}"


# ---------------------------------------------------------
# Helper: Process Uploaded Files in Memory
# ---------------------------------------------------------
def process_uploaded_files(uploaded_files) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Unpack raw uploaded files or ZIP archives entirely in memory.
    Supports both DICOM (.dcm) medical series and preprocessed PNG/JPG image archives.
    """
    import re
    slices_data = []
    warnings = []

    for file in uploaded_files:
        name = file.name.lower()
        file_bytes = file.read()

        if name.endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(file_bytes)) as z:
                    file_list = [fn for fn in z.namelist() if not fn.startswith("__MACOSX") and not fn.endswith("/")]
                    for idx, filename in enumerate(file_list):
                        inner_bytes = z.read(filename)
                        fn_lower = filename.lower()

                        # Extract numbers for natural slice order (e.g. slice_01, ID_0002081b6)
                        digits = re.findall(r"\d+", filename)
                        seq_sort = float(digits[-1]) if digits else float(idx)

                        if fn_lower.endswith((".png", ".jpg", ".jpeg")):
                            slices_data.append({
                                "is_dicom": False,
                                "raw_bytes": inner_bytes,
                                "metadata": {
                                    "Modality": "Preprocessed PNG",
                                    "SeriesDescription": "RSNA ICH 3-Window (Brain/Subdural/Bone)",
                                    "ProtocolName": "TRAUMA PROTOCOL",
                                },
                                "sort_key": seq_sort,
                                "filename": filename,
                            })
                        else:
                            # Try DICOM first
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
                                # Try standard image
                                try:
                                    Image.open(io.BytesIO(inner_bytes))
                                    slices_data.append({
                                        "is_dicom": False,
                                        "raw_bytes": inner_bytes,
                                        "metadata": {
                                            "Modality": "Preprocessed Image",
                                            "SeriesDescription": "3-Window Composite",
                                        },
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
# Session State for Modality & Active Slice
# ---------------------------------------------------------
if "active_category" not in st.session_state:
    st.session_state.active_category = "kepala"
if "selected_slice_idx" not in st.session_state:
    st.session_state.selected_slice_idx = 0
if "head_mode" not in st.session_state:
    st.session_state.head_mode = "triase"
if "min_pos_slices" not in st.session_state:
    st.session_state.min_pos_slices = 2

# ---------------------------------------------------------
# Dynamic Modality Synchronization Callback
# ---------------------------------------------------------
def on_modality_radio_change():
    sel = st.session_state.get("modality_radio_key", "")
    new_mod = "kepala" if "Kepala" in sel else "abdomen"
    if st.session_state.get("active_category") != new_mod:
        st.session_state.active_category = new_mod
        st.session_state.selected_slice_idx = 0

# If radio state is already known, ensure active_category is immediately synchronized
if "modality_radio_key" in st.session_state:
    st.session_state.active_category = "kepala" if "Kepala" in st.session_state["modality_radio_key"] else "abdomen"

# Top Header Bar (Dynamically changes title based on modality)
st.markdown(render_top_console_header(st.session_state.active_category), unsafe_allow_html=True)

# Pills Switcher in Center
col_pill_left, col_pill_center, col_pill_right = st.columns([1, 2, 1])
with col_pill_center:
    st.radio(
        "Modalitas:",
        ["CT Kepala (ICH)", "CT Abdomen (RATIC)"],
        horizontal=True,
        index=0 if st.session_state.active_category == "kepala" else 1,
        key="modality_radio_key",
        on_change=on_modality_radio_change,
        label_visibility="collapsed",
    )

active_cat = st.session_state.active_category

# ---------------------------------------------------------
# Sidebar: Advanced Parameters (Optional Collapsible)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ PARAMETER KLINIS")
    if active_cat == "kepala":
        mode_radio = st.radio(
            "Mode Ambang Deteksi:",
            ["Triase (Sensitivitas Tinggi)", "Seimbang (Youden J Index)"],
            index=0 if st.session_state.head_mode == "triase" else 1,
        )
        st.session_state.head_mode = "triase" if "Triase" in mode_radio else "seimbang"

        st.session_state.min_pos_slices = st.slider(
            "Min. Slice Positif (Agregasi Pasien):",
            min_value=1,
            max_value=5,
            value=st.session_state.min_pos_slices,
            help="Pasien dinyatakan positif jika minimal N slice terdeteksi perdarahan ('any' >= ambang). Aturan ini belum divalidasi klinis.",
        )
    else:
        st.caption("CT Abdomen: Threshold slice & pasien dibaca langsung dari konfigurasi model.")

# ---------------------------------------------------------
# Main Console Workspace: 3 Columns Layout (Matching Photo)
# Left: Uploaded Image + Patient Data
# Center: Output Image Viewport (HUD grid, Grad-CAM, target)
# Right: 3 Stacked Slices
# ---------------------------------------------------------
col_left, col_center, col_right = st.columns([1.15, 2.35, 1.1])

# File Uploader in Left Column
with col_left:
    st.markdown('<div class="hud-box"><div class="hud-box-title">Uploaded Image</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Unggah File DICOM / ZIP / Citra:",
        type=["dcm", "dicom", "zip", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    st.markdown('</div>', unsafe_allow_html=True)

# Process Uploaded Files
slices_data = []
warnings = []
if uploaded_files:
    slices_data, warnings = process_uploaded_files(uploaded_files)

for w in warnings:
    st.warning(w)

if not slices_data:
    with col_center:
        st.markdown(
            """
            <div class="hud-viewport-container">
                <div style="color: #0077ff; font-size: 2.2rem; margin-bottom: 12px;">⚡</div>
                <div style="font-size: 1.1rem; font-weight: 600; color: #f1f5f9; margin-bottom: 8px;">
                    OUTPUT IMAGE VIEWPORT
                </div>
                <div style="color: #64748b; font-size: 0.85rem; max-width: 440px; line-height: 1.6;">
                    Silakan unggah berkas DICOM CT scan (atau ZIP series satu pasien) pada panel sebelah kiri untuk memulai lokalisasi perdarahan secara instan.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        for idx in range(3):
            st.markdown(
                f"""
                <div class="hud-slice-card" style="height: 135px; display: flex; align-items: center; justify-content: center; color: #1e3a5f; font-size: 0.8rem; font-family: 'JetBrains Mono';">
                    [ SLICE PREVIEW #{idx + 1} ]
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="hud-footer">
            ⚡ <strong>SCOPE-AI (Trauma Surgical Decision Support Console)</strong><br>
            Alat penelitian/edukasi, bukan untuk diagnosis klinis. Keputusan intervensi bedah sepenuhnya berada pada dokter spesialis penanggung jawab pasien.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

if not slices_data:
    st.stop()

# ---------------------------------------------------------
# Active Scan Processing & Model Inference
# ---------------------------------------------------------
sample_meta = slices_data[0]["metadata"]
auto_modality, router_reason, conf = detect_modality(sample_meta)

# Automatic router suggestion if ambiguous
if auto_modality != "ambigu" and auto_modality != active_cat:
    # Router strongly suggests opposite modality
    st.info(f"💡 Router mendeteksi metadata: **CT {auto_modality.upper()}** ({router_reason}). Anda dapat beralih pada tombol di atas.")

# Load Model
if active_cat == "kepala":
    model, config = get_cached_head_model(mode=st.session_state.head_mode)
else:
    model, config = get_cached_abdomen_model()

# Preprocess all slices in memory
tensors_list = []
display_images = []
has_non_dicom = False

for s in slices_data:
    if s["is_dicom"]:
        t_chw, disp_rgb = preprocess_hu_volume_slice(s["hu"], config)
    else:
        t_chw, disp_rgb, _ = preprocess_standard_image(s["raw_bytes"], config)
        has_non_dicom = True
    tensors_list.append(t_chw)
    display_images.append(disp_rgb)

if has_non_dicom:
    st.info("ℹ️ Citra pra-pemrosesan (3-channel windowed) dimuat langsung sesuai representasi data training.")

# Run Inference
probs = run_batch_inference(model, tensors_list, batch_size=16)

# Aggregate Results
if active_cat == "kepala":
    results = aggregate_head_results(probs, config, min_positive_slices=st.session_state.min_pos_slices)
    score_timeline = results["any_scores"]
    threshold_val = float(results["thresholds"]["any"])
else:
    results = aggregate_abdomen_results(probs, config)
    score_timeline = results["slice_scores"]
    threshold_val = float(results["threshold_patient"])

# Ensure selected slice index is within valid bounds
if st.session_state.selected_slice_idx >= len(slices_data):
    st.session_state.selected_slice_idx = 0

curr_slice_idx = st.session_state.selected_slice_idx

# ---------------------------------------------------------
# Populate Left Column (Patient Data)
# ---------------------------------------------------------
with col_left:
    status_display = results["status_text"]
    st.markdown(
        render_patient_data_card(sample_meta, status_display, results["is_positive"]),
        unsafe_allow_html=True,
    )

    # Patient Aggregation Summary for Multi-slice / ZIP files
    if len(slices_data) > 1:
        st.markdown(
            render_aggregation_card(results, active_cat),
            unsafe_allow_html=True,
        )
        highest_slice_idx = results["sorted_indices"][0]
        highest_score = score_timeline[highest_slice_idx]
        if st.button(
            f"🎯 Lompat ke Slice Tertinggi (#{highest_slice_idx + 1} • {highest_score:.4f})",
            key="btn_jump_highest",
            use_container_width=True,
            help="Navigasi langsung ke irisan CT dengan probabilitas kelainan paling tinggi.",
        ):
            st.session_state.selected_slice_idx = highest_slice_idx
            st.rerun()

    with st.expander("⚙️ Parameter / Ambang Model"):
        if active_cat == "kepala":
            st.caption(f"Mode: **{config.get('mode_name', 'Triase')}**")
            st.caption(f"Ambang Any: **{results['thresholds']['any']:.4f}**")
            st.caption(f"Min. Slice Positif (MIN_RUN): **{st.session_state.min_pos_slices}**")
        else:
            st.caption(f"Ambang Pasien: **{results['threshold_patient']:.4f}**")
            st.caption(f"Ambang Slice: **{results['threshold_slice']:.6f}**")

# ---------------------------------------------------------
# Compute Grad-CAM & Surgical Target for Active Slice
# ---------------------------------------------------------
target_cls_idx = 0
target_label_name = "any"
if active_cat == "kepala":
    # Smart localization: check specific subtypes for focal precision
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
# Populate Center Column (Main Medical Viewport)
# ---------------------------------------------------------
with col_center:
    # Viewport Top Bar with Color Mode and Overlay Mode
    c_ctrl, c_title, c_color, c_mode = st.columns([0.8, 1.1, 1.3, 1.4])
    with c_ctrl:
        st.markdown(
            """
            <div class="hud-viewport-controls">
                <span class="hud-ctrl-btn">⛶</span>
                <span class="hud-ctrl-btn">+</span>
                <span class="hud-ctrl-btn">-</span>
                <span class="hud-ctrl-btn">📷</span>
                <span class="hud-ctrl-btn">⬇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_title:
        st.markdown('<div class="hud-viewport-title" style="text-align: center;">Output Image</div>', unsafe_allow_html=True)
    with c_color:
        color_choice = st.selectbox(
            "Format Citra:",
            ["Komposit 3-Window (RSNA)", "Grayscale (Brain Window)"],
            label_visibility="collapsed",
        )
    with c_mode:
        view_opt = st.selectbox(
            "Tampilan:",
            ["Overlay Grad-CAM + Target", "Citra Asli", "Heatmap Saja"],
            label_visibility="collapsed",
        )

    current_score = score_timeline[curr_slice_idx]
    is_slice_above_threshold = current_score >= threshold_val

    # Select base display image (3-channel composite vs Grayscale Brain Window)
    raw_slice_img = display_images[curr_slice_idx]
    if "Grayscale" in color_choice:
        base_display_img = np.stack([raw_slice_img[..., 0]] * 3, axis=-1)
    else:
        base_display_img = raw_slice_img.copy()

    # Blend heatmap on the chosen base image
    overlay_rgb = overlay_gradcam(base_display_img, heatmap, alpha=0.45)
    annotated_output, target_coord = draw_surgical_target(overlay_rgb, heatmap, min_activation=0.25)

    # Prepare Display Image (with gating for negative slices)
    is_gated = False
    if view_opt == "Overlay Grad-CAM + Target":
        if is_slice_above_threshold:
            final_view_img = annotated_output
        else:
            # Below threshold: display original windowed CT without noisy heatmap
            final_view_img = (base_display_img * 255).astype(np.uint8)
            is_gated = True
    elif view_opt == "Citra Asli":
        final_view_img = (base_display_img * 255).astype(np.uint8)
    else:
        hm_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        final_view_img = cv2.cvtColor(hm_colored, cv2.COLOR_BGR2RGB)

    # In-viewport overlay stats
    kvp_val = sample_meta.get("KVP", "N/A")
    ma_val = sample_meta.get("XRayTubeCurrent", "N/A")
    spacing_raw = sample_meta.get("PixelSpacing", ["0.48", "0.48"])
    spacing_val = spacing_raw[0] if isinstance(spacing_raw, (list, tuple)) else spacing_raw
    try:
        fov_val = f"{float(spacing_val) * 512:.2f}"
    except Exception:
        fov_val = "250.00"

    score_color = "#ef4444" if current_score >= threshold_val else "#00e5ff"
    gating_note = ""
    if is_gated:
        gating_note = (
            f'<div style="text-align:center;color:#64748b;font-size:0.74rem;margin-top:6px;">'
            f'ℹ️ Probabilitas slice ({current_score:.4f}) di bawah ambang ({threshold_val:.4f}). '
            f'Grad-CAM tidak ditampilkan pada slice normal.</div>'
        )
    elif is_slice_above_threshold and view_opt == "Overlay Grad-CAM + Target":
        gating_note = (
            f'<div style="text-align:center;color:#ef4444;font-size:0.74rem;margin-top:6px;font-weight:600;">'
            f'🚨 Lesi terdeteksi ({current_score:.4f} ≥ {threshold_val:.4f}) · Target [{target_label_name.upper()}]</div>'
        )

    # Encode image to base64 PNG and embed inside HUD viewport HTML
    img_b64 = img_to_b64(final_view_img)

    st.markdown(
        f"""
        <div class="hud-viewport-container" style="padding:10px; position:relative; min-height:460px; display:block;">
            <img src="{img_b64}"
                 style="width:100%; height:auto; border-radius:4px; display:block; object-fit:contain; max-height:460px;" />
            <div class="hud-telemetry-box">
                FOV : <span class="hud-telemetry-val">{fov_val} mm</span><br>
                HELIX<br>
                <span class="hud-telemetry-val">{kvp_val} kV</span><br>
                <span class="hud-telemetry-val">{ma_val} mA</span><br>
                Til t: 0.00
            </div>
            <div class="hud-vital-box">
                <span style="font-size:0.7rem;color:#64748b;">SCORE</span><br>
                <span style="font-size:1.15rem;font-weight:700;color:{score_color};">{current_score:.4f}</span><br>
                <span style="font-size:0.68rem;color:#00e5ff;">▲ 77 bps</span>
            </div>
        </div>
        {gating_note}
        """,
        unsafe_allow_html=True,
    )

    # Slice Navigation Slider (Handled safely for 1 slice vs multi-slice)
    if len(slices_data) > 1:
        slider_idx = st.slider(
            "Navigasi Slice Z-Axis:",
            min_value=0,
            max_value=len(slices_data) - 1,
            value=curr_slice_idx,
            key="slice_nav_slider",
        )
        if slider_idx != st.session_state.selected_slice_idx:
            st.session_state.selected_slice_idx = slider_idx
            st.rerun()
    else:
        st.markdown(
            '<div style="text-align: center; color: #64748b; font-size: 0.8rem; margin-top: 6px;">Menampilkan Slice Tunggal (Slice #1 / 1)</div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------
# Populate Right Column (3 Stacked Slice Thumbnails)
# ---------------------------------------------------------
with col_right:
    # Pick 3 slices to showcase (e.g. top suspicious slices or adjacent)
    top_slices = results["top_slices"]
    if len(top_slices) >= 3:
        showcase_indices = top_slices[:3]
    else:
        showcase_indices = list(range(min(3, len(slices_data))))

    for rank, s_idx in enumerate(showcase_indices, 1):
        s_score = score_timeline[s_idx]
        is_pos = s_score >= threshold_val
        is_active = s_idx == curr_slice_idx

        thumb_rgb = (display_images[s_idx] * 255).astype(np.uint8)
        thumb_b64 = img_to_b64(thumb_rgb)
        active_cls = "active" if is_active else ""
        score_color = "#ef4444" if is_pos else "#00e5ff"

        st.markdown(
            f"""
            <div class="hud-slice-card {active_cls}">
                <div style="display:flex;justify-content:space-between;font-size:0.75rem;font-family:'JetBrains Mono';margin-bottom:4px;padding:0 4px;">
                    <span style="color:#94a3b8;">Slice #{s_idx + 1}</span>
                    <span style="color:{score_color};font-weight:600;">{s_score:.4f}</span>
                </div>
                <img src="{thumb_b64}" style="width:100%;border-radius:3px;display:block;" />
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(f"🔍 Pilih Slice #{s_idx + 1}", key=f"btn_slice_{s_idx}", use_container_width=True):
            st.session_state.selected_slice_idx = s_idx
            st.rerun()

# ---------------------------------------------------------
# Bottom Section: Timeline & Subtype Breakdown
# ---------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)

col_b1, col_b2 = st.columns([1.5, 1])
with col_b1:
    timeline_fig = create_slice_timeline_chart(
        score_timeline,
        threshold_val,
        curr_slice_idx,
        modality=active_cat,
    )
    st.plotly_chart(timeline_fig, use_container_width=True)

with col_b2:
    if active_cat == "kepala":
        st.markdown(
            """
            <div class="hud-box">
                <div class="hud-box-title">Subtipe Perdarahan (Slice Terpilih)</div>
            """,
            unsafe_allow_html=True,
        )
        curr_details = results["slice_details"][curr_slice_idx]
        sub_cols = st.columns(3)
        for idx, label in enumerate(config["labels"]):
            sub_score = curr_details["subtypes"][label]
            sub_th = float(config["thresholds"][label])
            sub_is_pos = sub_score >= sub_th and curr_details["is_positive"]
            with sub_cols[idx % 3]:
                st.metric(
                    label=label.upper(),
                    value=f"{sub_score:.4f}",
                    delta=f"{sub_score - sub_th:+.3f}" if sub_is_pos else None,
                    delta_color="inverse",
                )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            f"""
            <div class="hud-box">
                <div class="hud-box-title">Pemberitahuan Model Pilot</div>
                <div style="font-size: 0.82rem; color: #fde68a; line-height: 1.6;">
                    Model pilot RATIC v2b untuk deteksi ekstravasasi trauma tumpul abdomen. Kinerja terbatas, hanya untuk demonstrasi penelitian. Bukan alat diagnosis.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Persistent Clinical Disclaimer Footer
st.markdown(
    """
    <div class="hud-footer">
        ⚡ <strong>SCOPE-AI (Trauma Surgical Decision Support Console)</strong><br>
        Alat penelitian/edukasi, bukan untuk diagnosis klinis. Keputusan intervensi bedah sepenuhnya berada pada dokter spesialis penanggung jawab pasien.
    </div>
    """,
    unsafe_allow_html=True,
)
