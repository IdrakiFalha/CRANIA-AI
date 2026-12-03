"""UI Components & Plotly Charts for SCOPE-AI Clinical Viewer.
All styling lives in assets/theme.css; all text comes from src/i18n.py.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import plotly.graph_objects as go

from .i18n import t


THEME_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "theme.css"


def load_theme_css() -> str:
    """Load centralized CSS from assets/theme.css."""
    if THEME_CSS_PATH.exists():
        css_text = THEME_CSS_PATH.read_text(encoding="utf-8")
        return f"<style>{css_text}</style>"
    return ""


def compute_urgency(
    results: Dict[str, Any],
    active_cat: str,
    lang: str = "id",
) -> Tuple[str, str, str]:
    """Compute urgency level ('normal', 'urgent', 'critical'), badge label, and clinical reason."""
    if active_cat == "kepala":
        is_pos = bool(results.get("is_positive", False))
        longest_run = int(results.get("longest_run", 0))
        min_run = int(results.get("min_positive_slices", 2))
        num_pos = int(results.get("num_positive_slices", 0))
        any_scores = results.get("any_scores", [0.0])
        peak = max(any_scores) if any_scores else 0.0
        thresh = float(results.get("thresholds", {}).get("any", 0.02))

        if is_pos and peak >= 0.70:
            return (
                "critical",
                t(lang, "urgency_critical"),
                t(lang, "urgency_reason_head_crit", run=longest_run, min_run=min_run, peak=peak),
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
                t(lang, "urgency_urgent"),
                t(lang, "urgency_reason_head_single", pos=num_pos, run=longest_run, min_run=min_run),
            )
        return (
            "normal",
            t(lang, "urgency_normal"),
            t(lang, "urgency_reason_head_norm", thresh=thresh),
        )
    else:
        is_pos = bool(results.get("is_positive", False))
        top3 = float(results.get("patient_score", 0.0))
        thresh = float(results.get("threshold_patient", 0.028))

        if is_pos and top3 >= thresh * 3.0:
            return (
                "critical",
                t(lang, "urgency_critical"),
                t(lang, "urgency_reason_abd_crit", top3=top3, thresh=thresh),
            )
        if is_pos:
            return (
                "urgent",
                t(lang, "urgency_urgent"),
                t(lang, "urgency_reason_abd_urg", top3=top3, thresh=thresh),
            )
        return (
            "normal",
            t(lang, "urgency_normal"),
            t(lang, "urgency_reason_abd_norm", top3=top3, thresh=thresh),
        )


def render_series_card(thumb_b64: str, n_slices: int, modality_tag: str, lang: str = "id") -> str:
    """Render anonymous series list card in the left panel."""
    return f"""
    <div class="scope-card">
        <div class="scope-card-header">
            <span>{t(lang, 'series_list_title')}</span>
            <span>{modality_tag}</span>
        </div>
        <div class="scope-series-item">
            <img class="scope-series-thumb" src="{thumb_b64}" alt="Series thumbnail" />
            <div class="scope-series-meta">
                <div class="scope-series-title">{t(lang, 'series_anon_label')}</div>
                <div class="scope-series-sub">CT · {n_slices} slice</div>
            </div>
        </div>
    </div>
    """


def render_patient_info_card(metadata: Dict[str, Any], lang: str = "id") -> str:
    """Render anonymized DICOM technical info card. Never displays PatientName or PatientID."""
    thick = metadata.get("SliceThickness", "N/A")
    kvp = metadata.get("KVP", "N/A")
    ma = metadata.get("XRayTubeCurrent", "N/A")
    spacing_raw = metadata.get("PixelSpacing", ["N/A"])
    spacing = spacing_raw[0] if isinstance(spacing_raw, (list, tuple)) and spacing_raw else spacing_raw

    return f"""
    <div class="scope-card">
        <div class="scope-card-header"><span>{t(lang, 'patient_info_title')}</span></div>
        <table class="scope-kv-table">
            <tr><td class="scope-kv-label">{t(lang, 'label_modality')}</td><td class="scope-kv-val">{metadata.get('Modality', 'CT')}</td></tr>
            <tr><td class="scope-kv-label">{t(lang, 'label_thickness')}</td><td class="scope-kv-val">{thick} mm</td></tr>
            <tr><td class="scope-kv-label">{t(lang, 'label_kvp')}</td><td class="scope-kv-val">{kvp} kV</td></tr>
            <tr><td class="scope-kv-label">{t(lang, 'label_ma')}</td><td class="scope-kv-val">{ma} mA</td></tr>
            <tr><td class="scope-kv-label">{t(lang, 'label_spacing')}</td><td class="scope-kv-val">{spacing} mm</td></tr>
        </table>
    </div>
    """


def render_urgency_card(level: str, badge_label: str, reason: str, lang: str = "id") -> str:
    """Render Urgency Badge (Normal / Urgent / Critical) with clinical reason."""
    icon_char = "✓" if level == "normal" else ("▲" if level == "urgent" else "!")
    return f"""
    <div class="scope-card">
        <div class="scope-card-header"><span>{t(lang, 'urgency_title')}</span></div>
        <div class="urgency-badge {level}">
            <span>[{icon_char}]</span>
            <span>{badge_label}</span>
        </div>
        <div class="urgency-reason">{reason}</div>
    </div>
    """


def render_aggregation_card(results: Dict[str, Any], modality: str, lang: str = "id") -> str:
    """Render patient-level aggregation summary card."""
    if modality == "kepala":
        longest_run = results.get("longest_run", 0)
        min_run = results.get("min_positive_slices", 2)
        total_pos = results.get("num_positive_slices", 0)
        best_slices = results.get("best_run_slices", [])
        if best_slices:
            range_str = f"#{best_slices[0] + 1} – #{best_slices[-1] + 1}"
        else:
            range_str = t(lang, "agg_no_run")

        run_color = "#ef4444" if longest_run >= min_run else "#d7e0e5"
        rows_html = f"""
            <tr>
                <td class="scope-kv-label">{t(lang, 'agg_longest_run')}</td>
                <td class="scope-kv-val" style="color:{run_color};font-weight:700;">{longest_run} (MIN_RUN ≥ {min_run})</td>
            </tr>
            <tr>
                <td class="scope-kv-label">{t(lang, 'agg_run_range')}</td>
                <td class="scope-kv-val">{range_str}</td>
            </tr>
            <tr>
                <td class="scope-kv-label">{t(lang, 'agg_total_pos')}</td>
                <td class="scope-kv-val">{total_pos} slice</td>
            </tr>
        """
    else:
        top3_mean = results.get("patient_score", 0.0)
        th_patient = results.get("threshold_patient", 0.0)
        top3_list = results.get("top3_slices", [])
        top3_str = ", ".join([f"#{idx + 1} ({s:.4f})" for idx, s in top3_list]) if top3_list else "-"
        val_color = "#ef4444" if top3_mean >= th_patient else "#d7e0e5"
        rows_html = f"""
            <tr>
                <td class="scope-kv-label">{t(lang, 'agg_top3_mean')}</td>
                <td class="scope-kv-val" style="color:{val_color};font-weight:700;">{top3_mean:.4f} (≥ {th_patient:.4f})</td>
            </tr>
            <tr>
                <td class="scope-kv-label">{t(lang, 'agg_top3_list')}</td>
                <td class="scope-kv-val" style="font-size:0.70rem;">{top3_str}</td>
            </tr>
        """

    return f"""
    <div class="scope-card">
        <div class="scope-card-header"><span>{t(lang, 'agg_title')}</span></div>
        <table class="scope-kv-table">{rows_html}</table>
    </div>
    """


def render_subtype_bars(
    slice_details: Dict[str, Any],
    config: Dict[str, Any],
    slice_idx: int,
    lang: str = "id",
) -> str:
    """Render 6 horizontal probability bars with threshold markers for CT Head."""
    labels = config["labels"]
    thresholds = config["thresholds"]
    subtypes = slice_details["subtypes"]

    rows = []
    for lbl in labels:
        val = float(subtypes.get(lbl, 0.0))
        th = float(thresholds.get(lbl, 0.5))
        pct = min(max(val * 100.0, 0.0), 100.0)
        th_pct = min(max(th * 100.0, 0.0), 100.0)
        is_hit = val >= th
        bar_color = "#ef4444" if is_hit else "#2dd4bf"
        text_color = "#d7e0e5" if is_hit else "#8a99a4"
        val_weight = "700" if is_hit else "400"

        rows.append(
            f'<div class="subtype-bar-row">'
            f'<div class="subtype-bar-label">'
            f'<span style="color:{text_color};font-weight:{val_weight};">{lbl.upper()}</span>'
            f'<span style="font-family:var(--font-mono);color:{bar_color};font-weight:{val_weight};">{val:.4f} <span style="color:#64748b;">/ {th:.3f}</span></span>'
            f'</div>'
            f'<div class="subtype-bar-track">'
            f'<div class="subtype-bar-fill" style="width:{pct:.1f}%;background:{bar_color};"></div>'
            f'<div class="subtype-bar-thresh" style="left:{th_pct:.1f}%;" title="Threshold {th:.4f}"></div>'
            f'</div>'
            f'</div>'
        )

    joined_rows = "".join(rows)
    return (
        f'<div class="scope-card">'
        f'<div class="scope-card-header"><span>{t(lang, "subtypes_title", n=slice_idx + 1)}</span></div>'
        f'{joined_rows}'
        f'</div>'
    )


def render_viewport_html(
    primary_b64: str,
    secondary_b64: Optional[str],
    layout_mode: str,
    series_label: str,
    modality_tag: str,
    slice_idx: int,
    total_slices: int,
    fov_val: str,
    kvp_val: Any,
    ma_val: Any,
    window_label: str,
    matrix_size: int,
    score_val: float,
    threshold_val: float,
    score_prefix: str,
    urgency_level: str,
) -> str:
    """Render 1x1 or 1x2 viewport with 4-corner overlays and status score chip."""
    cmp_op = "≥" if score_val >= threshold_val else "<"
    chip_text = f"{score_prefix}={score_val:.3f} {cmp_op} {threshold_val:.3f}"
    status_word = "POS" if score_val >= threshold_val else "NEG"

    corners_html = f"""
        <div class="vp-corner vp-corner-tl">{series_label}</div>
        <div class="vp-corner vp-corner-tr">{modality_tag}</div>
        <div class="vp-corner vp-corner-bl">
            Slice {slice_idx + 1} / {total_slices}<br>
            FOV {fov_val} mm · {kvp_val} kV · {ma_val} mA
        </div>
        <div class="vp-corner vp-corner-br">
            <span class="vp-score-chip {urgency_level}">{chip_text} ({status_word})</span><br>
            {window_label} · {matrix_size}×{matrix_size}
        </div>
    """

    if layout_mode == "1x2" and secondary_b64 is not None:
        return f"""
        <div class="scope-viewport-box">
            <div class="scope-viewport-grid">
                <div class="scope-viewport-pane">
                    <img class="scope-viewport-img" src="{primary_b64}" alt="Original CT slice" />
                    <div class="vp-corner vp-corner-tl">{series_label} · ASLI</div>
                    <div class="vp-corner vp-corner-bl">Slice {slice_idx + 1} / {total_slices}</div>
                </div>
                <div class="scope-viewport-pane">
                    <img class="scope-viewport-img" src="{secondary_b64}" alt="Grad-CAM CT slice" />
                    <div class="vp-corner vp-corner-tr">{modality_tag} · GRAD-CAM</div>
                    <div class="vp-corner vp-corner-br">
                        <span class="vp-score-chip {urgency_level}">{chip_text} ({status_word})</span><br>
                        {window_label} · {matrix_size}×{matrix_size}
                    </div>
                </div>
            </div>
        </div>
        """

    return f"""
    <div class="scope-viewport-box">
        <img class="scope-viewport-img" src="{primary_b64}" alt="CT viewport image" />
        {corners_html}
    </div>
    """


def create_slice_timeline_chart(
    slice_scores: List[float],
    threshold: float,
    current_slice_idx: int,
    modality: str = "kepala",
    lang: str = "id",
    best_run_slices: Optional[List[int]] = None,
) -> go.Figure:
    """Create interactive Plotly probability profile across slices (1-based X axis)."""
    n_slices = len(slice_scores)
    x = list(range(1, n_slices + 1))

    # For abdomen, use log axis safely by flooring zeros to 1e-7
    is_log = modality == "abdomen"
    y_plot = [max(float(v), 1e-7) for v in slice_scores] if is_log else slice_scores

    fig = go.Figure()

    # Highlight consecutive positive run zone >= MIN_RUN for head CT
    if modality == "kepala" and best_run_slices:
        x0 = best_run_slices[0] + 0.6
        x1 = best_run_slices[-1] + 1.4
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(239, 68, 68, 0.14)",
            line_width=0,
            annotation_text=t(lang, "chart_run_zone"),
            annotation_position="top right",
            annotation_font=dict(color="#fca5a5", size=10),
        )

    # Threshold horizontal dashed line
    fig.add_hline(
        y=max(threshold, 1e-7) if is_log else threshold,
        line_dash="dash",
        line_color="#ef4444" if modality == "kepala" else "#f59e0b",
        annotation_text=t(lang, "chart_thresh", thresh=threshold),
        annotation_position="top left",
        annotation_font=dict(color="#f87171", size=10),
    )

    # Main probability curve
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y_plot,
            customdata=slice_scores,
            mode="lines+markers",
            name="Score",
            line=dict(color="#2dd4bf", width=2),
            marker=dict(
                size=6,
                color=["#ef4444" if val >= threshold else "#2dd4bf" for val in slice_scores],
            ),
            hovertemplate="Slice #%{x}<br>Score: %{customdata:.5f}<extra></extra>",
        )
    )

    # Highlight active slice
    if 0 <= current_slice_idx < n_slices:
        fig.add_trace(
            go.Scatter(
                x=[current_slice_idx + 1],
                y=[y_plot[current_slice_idx]],
                customdata=[slice_scores[current_slice_idx]],
                mode="markers",
                name="Active",
                marker=dict(
                    size=12,
                    color="#ffffff",
                    symbol="diamond",
                    line=dict(color="#2dd4bf", width=2),
                ),
                hovertemplate="Active Slice #%{x}<br>Score: %{customdata:.5f}<extra></extra>",
            )
        )

    yaxis_cfg: Dict[str, Any] = dict(
        title=dict(text=t(lang, "chart_yaxis"), font=dict(color="#8a99a4", size=11)),
        color="#8a99a4",
        gridcolor="#1e2a31",
        zerolinecolor="#1e2a31",
    )
    if is_log:
        yaxis_cfg["type"] = "log"
        yaxis_cfg["range"] = [-7, 0.2]
    else:
        yaxis_cfg["range"] = [-0.03, max(1.02, max(slice_scores) * 1.08 if slice_scores else 1.02)]

    fig.update_layout(
        title=dict(
            text=t(lang, "chart_title"),
            font=dict(color="#d7e0e5", size=13),
        ),
        paper_bgcolor="#11191e",
        plot_bgcolor="#0b1115",
        margin=dict(l=48, r=18, t=38, b=36),
        height=210,
        xaxis=dict(
            title=dict(text=t(lang, "chart_xaxis"), font=dict(color="#8a99a4", size=11)),
            color="#8a99a4",
            gridcolor="#1e2a31",
            zerolinecolor="#1e2a31",
            dtick=max(1, n_slices // 15) if n_slices > 1 else 1,
        ),
        yaxis=yaxis_cfg,
        showlegend=False,
        clickmode="event+select",
    )
    return fig
