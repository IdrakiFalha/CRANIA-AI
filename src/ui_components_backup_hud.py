"""UI Components and Surgical Trauma HUD Styling for SCOPE-AI.
Faithfully recreates the medical surgical triage console aesthetic from the reference photo.
"""

from typing import Any, Dict, List, Optional
import plotly.graph_objects as go
import numpy as np


CUSTOM_CSS = """
<style>
/* Global Dark Theme Surgical HUD */
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

code, .hud-mono {
    font-family: 'JetBrains Mono', monospace;
}

/* Base background */
.stApp {
    background-color: #050b14;
    color: #e2e8f0;
}

/* Prevent Streamlit top header from covering HUD top navigation */
header[data-testid="stHeader"] {
    background: transparent !important;
    background-color: transparent !important;
    height: 2.0rem !important;
    z-index: 5 !important;
}

/* Generous top padding so the top nav is never covered by the black header */
.block-container {
    padding-top: 4.2rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.8rem !important;
    padding-right: 1.8rem !important;
    max-width: 98% !important;
}

/* Top Navigation Bar (First row of tabs) */
.hud-top-nav {
    display: flex;
    gap: 8px;
    align-items: center;
    background: #09121f;
    border: 1px solid #132742;
    border-radius: 8px 8px 0 0;
    padding: 6px 12px;
    font-size: 0.78rem;
    letter-spacing: 0.5px;
    margin-bottom: 0px;
}

.hud-nav-tab {
    padding: 5px 14px;
    border-radius: 4px;
    color: #64748b;
    font-weight: 500;
    cursor: default;
    transition: all 0.2s;
}

.hud-nav-tab.active {
    background: #0077ff;
    color: #ffffff;
    font-weight: 600;
    box-shadow: 0 0 10px rgba(0, 119, 255, 0.4);
}

.hud-nav-tab.inactive:hover {
    color: #94a3b8;
}

/* Sub-header row: File Edit Images Help | Title | Memory */
.hud-menu-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #0b1728;
    border-left: 1px solid #132742;
    border-right: 1px solid #132742;
    border-bottom: 1px solid #132742;
    padding: 8px 16px;
    font-size: 0.82rem;
    color: #64748b;
}

.hud-menu-items span {
    margin-right: 16px;
    cursor: default;
}

.hud-menu-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #f1f5f9;
    letter-spacing: 0.8px;
}

.hud-memory {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #94a3b8;
}

/* Sub-pills Switcher Container */
.hud-pills-bar {
    display: flex;
    justify-content: center;
    gap: 0px;
    margin: 14px 0 18px 0;
}

.hud-pill {
    padding: 6px 20px;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid #1e3a5f;
    background: #0b1728;
    color: #64748b;
}

.hud-pill.active {
    background: #0077ff;
    color: #ffffff;
    border-color: #0077ff;
    box-shadow: 0 0 12px rgba(0, 119, 255, 0.5);
}

/* Medical Console Cards (Left & Right) */
.hud-box {
    background: #081220;
    border: 1px solid #132742;
    border-radius: 8px;
    padding: 14px;
    margin-bottom: 14px;
    box-shadow: inset 0 0 15px rgba(0, 0, 0, 0.4);
}

.hud-box-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #94a3b8;
    margin-bottom: 10px;
    letter-spacing: 0.5px;
}

/* Uploaded Image Thumbnail Container (Left panel top) */
.hud-uploaded-box {
    background: #050c17;
    border: 1px dashed #1e3a5f;
    border-radius: 6px;
    height: 140px;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    overflow: hidden;
}

.hud-upload-icon {
    position: absolute;
    top: 8px;
    left: 8px;
    color: #64748b;
    font-size: 1rem;
    background: rgba(11, 23, 40, 0.8);
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid #1e3a5f;
}

/* Patient Data Table */
.hud-patient-table {
    width: 100%;
    font-size: 0.82rem;
    line-height: 1.8;
}

.hud-patient-table td {
    padding: 2px 0;
}

.hud-patient-label {
    color: #64748b;
    width: 40%;
}

.hud-patient-sep {
    color: #64748b;
    width: 5%;
}

.hud-patient-val {
    color: #e2e8f0;
    font-weight: 500;
    font-family: 'JetBrains Mono', monospace;
}

/* Main Medical Center Viewport (Grid Viewport) */
.hud-viewport-container {
    background: #040912;
    background-image: 
        linear-gradient(rgba(0, 119, 255, 0.07) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0, 119, 255, 0.07) 1px, transparent 1px);
    background-size: 26px 26px;
    border: 1px solid #132742;
    border-radius: 8px;
    position: relative;
    padding: 10px;
    text-align: center;
    min-height: 460px;
    display: block;
    box-shadow: inset 0 0 35px rgba(0, 0, 0, 0.8);
    overflow: hidden;
}

.hud-viewport-header {
    width: 100%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}

.hud-viewport-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: #94a3b8;
}

/* Viewport HUD Tool Overlay (Left corner controls) */
.hud-viewport-controls {
    display: flex;
    gap: 4px;
}

.hud-ctrl-btn {
    background: rgba(11, 23, 40, 0.8);
    border: 1px solid #1e3a5f;
    color: #94a3b8;
    padding: 2px 7px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
}

/* In-viewport Bottom-Left HUD Box */
.hud-telemetry-box {
    position: absolute;
    bottom: 20px;
    left: 20px;
    background: rgba(6, 15, 27, 0.85);
    border: 1px solid #1e3a5f;
    border-radius: 4px;
    padding: 8px 12px;
    text-align: left;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    line-height: 1.4;
    color: #94a3b8;
    backdrop-filter: blur(4px);
    z-index: 10;
}

.hud-telemetry-val {
    color: #f1f5f9;
}

/* In-viewport Bottom-Right ECG / Vital Sparkline */
.hud-vital-box {
    position: absolute;
    bottom: 20px;
    right: 20px;
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #00e5ff;
    z-index: 10;
}

/* Right Column Stacked Thumbnails */
.hud-slice-card {
    background: #040912;
    border: 1px solid #132742;
    border-radius: 6px;
    margin-bottom: 12px;
    padding: 6px;
    text-align: center;
    transition: all 0.2s;
    overflow: hidden;
}

.hud-slice-card:hover {
    border-color: #0077ff;
    box-shadow: 0 0 10px rgba(0, 119, 255, 0.3);
}

.hud-slice-card.active {
    border: 2px solid #00e5ff;
    box-shadow: 0 0 14px rgba(0, 229, 255, 0.4);
}

/* Action button (Blue Primary) */
.hud-blue-btn {
    background: #0077ff !important;
    color: white !important;
    border: none !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 8px 0 !important;
    width: 100% !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
    box-shadow: 0 0 12px rgba(0, 119, 255, 0.35) !important;
}

/* Disclaimer Footer */
.hud-footer {
    text-align: center;
    color: #475569;
    font-size: 0.78rem;
    padding: 24px 0 10px 0;
    border-top: 1px solid #132742;
    margin-top: 24px;
}
</style>
"""


def render_top_console_header(active_category: str = "kepala") -> str:
    """Render top console header dynamically matching the user's requirements."""
    is_kepala = active_category == "kepala"
    title_text = "Intracranial Hemorrhage Detection" if is_kepala else "Abdomen Trauma & Active Extravasation"
    return f"""
    <div class="hud-top-nav">
        <div class="hud-nav-tab {'active' if is_kepala else 'inactive'}">Intracranial Hemorrhage Detection</div>
        <div class="hud-nav-tab {'active' if not is_kepala else 'inactive'}">Abdomen Trauma & Active Extravasation</div>
    </div>
    <div class="hud-menu-bar">
        <div class="hud-menu-items">
            <span>File</span>
            <span>Edit</span>
            <span>Images</span>
            <span>Help</span>
        </div>
        <div class="hud-menu-title">
            {title_text}
        </div>
        <div class="hud-memory">Memory: <span style="color: #00e5ff;">ACTIVE</span></div>
    </div>
    """


def render_aggregation_card(results: Dict[str, Any], modality: str) -> str:
    """Render multi-slice patient-level aggregation card for .ZIP / multi-slice files."""
    is_pos = results.get("is_positive", False)
    status_color = "#ef4444" if is_pos else "#10b981"
    badge_bg = "rgba(239, 68, 68, 0.2)" if is_pos else "rgba(16, 185, 129, 0.2)"
    badge_border = "#ef4444" if is_pos else "#10b981"

    if modality == "kepala":
        longest_run = results.get("longest_run", 0)
        min_run = results.get("min_positive_slices", 2)
        total_pos = results.get("num_positive_slices", 0)
        best_slices = results.get("best_run_slices", [])
        if best_slices:
            slice_range_text = f"Slice #{best_slices[0] + 1} s/d #{best_slices[-1] + 1}"
        else:
            slice_range_text = "Tidak ada deret"

        content_html = f"""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="color: #94a3b8; font-size: 0.8rem;">Status Agregasi:</span>
            <span style="background: {badge_bg}; border: 1px solid {badge_border}; color: {status_color}; font-weight: 700; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem;">
                {'🚨 POSITIF ICH' if is_pos else '🛡️ NEGATIF'}
            </span>
        </div>
        <table class="hud-patient-table">
            <tr>
                <td class="hud-patient-label">Deret Berurutan</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val" style="color: {'#ef4444' if longest_run >= min_run else '#f1f5f9'};">
                    <b>{longest_run} slice</b> (MIN_RUN: ≥ {min_run})
                </td>
            </tr>
            <tr>
                <td class="hud-patient-label">Rentang Deret</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val">{slice_range_text}</td>
            </tr>
            <tr>
                <td class="hud-patient-label">Total Slice Positif</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val">{total_pos} slice</td>
            </tr>
        </table>
        """
    else:
        top3_mean = results.get("patient_score", 0.0)
        th_patient = results.get("threshold_patient", 0.0)
        top3_list = results.get("top3_slices", [])
        top3_str = ", ".join([f"#{idx + 1} ({score:.4f})" for idx, score in top3_list]) if top3_list else "-"

        content_html = f"""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="color: #94a3b8; font-size: 0.8rem;">Status Agregasi:</span>
            <span style="background: {badge_bg}; border: 1px solid {badge_border}; color: {status_color}; font-weight: 700; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem;">
                {'🚨 EKSTRAVASASI' if is_pos else '🛡️ NEGATIF'}
            </span>
        </div>
        <table class="hud-patient-table">
            <tr>
                <td class="hud-patient-label">Top-3 Mean Skor</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val" style="color: {'#ef4444' if top3_mean >= th_patient else '#f1f5f9'};">
                    <b>{top3_mean:.4f}</b> (Ambang: {th_patient:.4f})
                </td>
            </tr>
            <tr>
                <td class="hud-patient-label">3 Slice Teratas</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val" style="font-size: 0.72rem;">{top3_str}</td>
            </tr>
        </table>
        """

    return f"""
    <div class="hud-box" style="border: 1px solid #1e3a5f; margin-top: 10px;">
        <div class="hud-box-title" style="color: #38bdf8; display: flex; justify-content: space-between; margin-bottom: 6px;">
            <span>📊 RINGKASAN TINGKAT PASIEN</span>
            <span style="font-size: 0.7rem; color: #64748b;">SERIES MULTI-SLICE</span>
        </div>
        {content_html}
    </div>
    """


def render_patient_data_card(metadata: Dict[str, Any], status_text: str, is_positive: bool) -> str:
    """Render Patient Data card with medical styling."""
    thick = metadata.get("SliceThickness", "N/A")
    kvp = metadata.get("KVP", "N/A")
    ma = metadata.get("XRayTubeCurrent", "N/A")
    spacing = metadata.get("PixelSpacing", ["N/A"])[0]

    status_color = "#ef4444" if is_positive else "#10b981"

    return f"""
    <div class="hud-box">
        <div class="hud-box-title">Patient Data</div>
        <table class="hud-patient-table">
            <tr>
                <td class="hud-patient-label">Name</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val">Anonymized Patient</td>
            </tr>
            <tr>
                <td class="hud-patient-label">Modality</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val">{metadata.get('Modality', 'CT')}</td>
            </tr>
            <tr>
                <td class="hud-patient-label">Diagnosis</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val" style="color: {status_color}; font-weight: 700;">{status_text}</td>
            </tr>
            <tr>
                <td class="hud-patient-label">Slice Thick</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val">{thick} mm</td>
            </tr>
            <tr>
                <td class="hud-patient-label">Tube (kVp)</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val">{kvp} kV</td>
            </tr>
            <tr>
                <td class="hud-patient-label">Current (mA)</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val">{ma} mA</td>
            </tr>
            <tr>
                <td class="hud-patient-label">Pixel Spacing</td>
                <td class="hud-patient-sep">:</td>
                <td class="hud-patient-val">{spacing} mm</td>
            </tr>
        </table>
    </div>
    """


def create_slice_timeline_chart(
    slice_scores: List[float],
    threshold: float,
    current_slice_idx: int,
    modality: str = "kepala",
) -> go.Figure:
    """Create interactive slice-by-slice probability profile chart."""
    x = list(range(len(slice_scores)))
    y = slice_scores

    fig = go.Figure()

    # Threshold horizontal line
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#ef4444" if modality == "kepala" else "#f59e0b",
        annotation_text=f"Ambang ({threshold:.4f})",
        annotation_position="top left",
        annotation_font=dict(color="#f87171", size=10),
    )

    # Line series
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            name="Probabilitas",
            line=dict(color="#0077ff", width=2),
            marker=dict(
                size=5,
                color=["#ef4444" if val >= threshold else "#0284c7" for val in y],
            ),
            hovertemplate="Slice #%{x}<br>Skor: %{y:.4f}<extra></extra>",
        )
    )

    # Highlight currently selected slice
    if 0 <= current_slice_idx < len(slice_scores):
        fig.add_trace(
            go.Scatter(
                x=[current_slice_idx],
                y=[slice_scores[current_slice_idx]],
                mode="markers",
                name="Slice Terpilih",
                marker=dict(
                    size=12,
                    color="#00e5ff",
                    symbol="diamond",
                    line=dict(color="#ffffff", width=2),
                ),
                hovertemplate="Slice Aktif: #%{x}<br>Skor: %{y:.4f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text="Profil Probabilitas per Slice Z-Axis",
            font=dict(color="#94a3b8", size=13),
        ),
        paper_bgcolor="rgba(8, 18, 32, 0.7)",
        plot_bgcolor="rgba(4, 9, 18, 0.9)",
        margin=dict(l=40, r=20, t=35, b=35),
        height=180,
        xaxis=dict(
            title=dict(text="Nomor Slice (Z-Axis)", font=dict(color="#64748b", size=10)),
            color="#64748b",
            gridcolor="#132742",
            zerolinecolor="#132742",
        ),
        yaxis=dict(
            title=dict(text="Probabilitas", font=dict(color="#64748b", size=10)),
            color="#64748b",
            gridcolor="#132742",
            zerolinecolor="#132742",
            range=[-0.02, max(1.0, max(slice_scores) * 1.1 if slice_scores else 1.0)],
        ),
        showlegend=False,
    )
    return fig
