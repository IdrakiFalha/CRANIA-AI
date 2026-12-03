"""UI Components & Plotly Charts for CRANIA-AI Clinical Viewer.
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
    lang: str = "id",
) -> Tuple[str, str, str]:
    """Compute urgency level ('normal', 'urgent', 'critical'), badge label, and clinical reason for Head CT."""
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


def render_series_card(thumb_b64: str, n_slices: int, modality_tag: str, lang: str = "id") -> str:
    """Render anonymous series list card in the left panel."""
    return f"""
    <div class="crania-card">
        <div class="crania-card-header">
            <span>{t(lang, 'series_list_title')}</span>
            <span>{modality_tag}</span>
        </div>
        <div class="crania-series-item">
            <img class="crania-series-thumb" src="{thumb_b64}" alt="Series thumbnail" />
            <div class="crania-series-meta">
                <div class="crania-series-title">{t(lang, 'series_anon_label')}</div>
                <div class="crania-series-sub">CT · {n_slices} slice</div>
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
    <div class="crania-card">
        <div class="crania-card-header"><span>{t(lang, 'patient_info_title')}</span></div>
        <table class="crania-kv-table">
            <tr><td class="crania-kv-label">{t(lang, 'label_modality')}</td><td class="crania-kv-val">{metadata.get('Modality', 'CT')}</td></tr>
            <tr><td class="crania-kv-label">{t(lang, 'label_thickness')}</td><td class="crania-kv-val">{thick} mm</td></tr>
            <tr><td class="crania-kv-label">{t(lang, 'label_kvp')}</td><td class="crania-kv-val">{kvp} kV</td></tr>
            <tr><td class="crania-kv-label">{t(lang, 'label_ma')}</td><td class="crania-kv-val">{ma} mA</td></tr>
            <tr><td class="crania-kv-label">{t(lang, 'label_spacing')}</td><td class="crania-kv-val">{spacing} mm</td></tr>
        </table>
    </div>
    """


def render_urgency_card(level: str, badge_label: str, reason: str, lang: str = "id") -> str:
    """Render Urgency Badge (Normal / Urgent / Critical) with clinical reason."""
    icon_char = "✓" if level == "normal" else ("▲" if level == "urgent" else "!")
    return f"""
    <div class="crania-card">
        <div class="crania-card-header"><span>{t(lang, 'urgency_title')}</span></div>
        <div class="urgency-badge {level}">
            <span>[{icon_char}]</span>
            <span>{badge_label}</span>
        </div>
        <div class="urgency-reason">{reason}</div>
    </div>
    """


def render_aggregation_card(results: Dict[str, Any], lang: str = "id") -> str:
    """Render patient-level aggregation summary card for Head CT."""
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
            <td class="crania-kv-label">{t(lang, 'agg_longest_run')}</td>
            <td class="crania-kv-val" style="color:{run_color};font-weight:700;">{longest_run} (MIN_RUN ≥ {min_run})</td>
        </tr>
        <tr>
            <td class="crania-kv-label">{t(lang, 'agg_run_range')}</td>
            <td class="crania-kv-val">{range_str}</td>
        </tr>
        <tr>
            <td class="crania-kv-label">{t(lang, 'agg_total_pos')}</td>
            <td class="crania-kv-val">{total_pos} slice</td>
        </tr>
    """

    return f"""
    <div class="crania-card">
        <div class="crania-card-header"><span>{t(lang, 'agg_title')}</span></div>
        <table class="crania-kv-table">{rows_html}</table>
    </div>
    """


def render_subtype_bars(
    slice_details: Dict[str, Any],
    config: Dict[str, Any],
    slice_idx: int,
    lang: str = "id",
) -> str:
    """Render 6 horizontal bars with threshold markers for CT Head."""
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
        f'<div class="crania-card">'
        f'<div class="crania-card-header"><span>{t(lang, "subtypes_title", n=slice_idx + 1)}</span></div>'
        f'{joined_rows}'
        f'</div>'
    )


def create_slice_timeline_chart(
    slice_scores: List[float],
    threshold: float,
    current_slice_idx: int,
    lang: str = "id",
    best_run_slices: Optional[List[int]] = None,
) -> go.Figure:
    """Create interactive Plotly score profile across slices (1-based X axis)."""
    n_slices = len(slice_scores)
    x = list(range(1, n_slices + 1))

    fig = go.Figure()

    # Highlight consecutive positive run zone >= MIN_RUN for head CT
    if best_run_slices:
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
        y=threshold,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=t(lang, "chart_thresh", thresh=threshold),
        annotation_position="top left",
        annotation_font=dict(color="#f87171", size=10),
    )

    # Main score curve
    fig.add_trace(
        go.Scatter(
            x=x,
            y=slice_scores,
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
                y=[slice_scores[current_slice_idx]],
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
        range=[-0.03, max(1.02, max(slice_scores) * 1.08 if slice_scores else 1.02)],
    )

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
