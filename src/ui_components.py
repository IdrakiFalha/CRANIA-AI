"""UI Components & Plotly Charts for CRANIA-AI Clinical Viewer.
All styling lives in assets/theme.css; all text comes from src/i18n.py.
"""

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import plotly.graph_objects as go

from .i18n import t
from .inference import DEFAULT_MIN_RUN


THEME_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "theme.css"

# Display heuristic constant (documented in README & UI tooltip; not clinically validated)
CRITICAL_PEAK_SCORE: float = 0.70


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
                f'<img class="crania-series-thumb" src="{s_thumb}" alt="{label_str}" />'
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
            f'<img class="crania-series-thumb" src="{thumb_b64}" alt="Series thumbnail" />'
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
        f'<span>{modality_tag}</span>'
        f'</div>'
        f'{body_html}'
        f'</div>'
    )


def render_patient_info_card(metadata: Dict[str, Any], lang: str = "id") -> str:
    """Render anonymized DICOM technical info card. Never displays PatientName or PatientID."""
    thick = metadata.get("SliceThickness", "N/A")
    kvp = metadata.get("KVP", "N/A")
    ma = metadata.get("XRayTubeCurrent", "N/A")
    spacing_raw = metadata.get("PixelSpacing", ["N/A"])
    spacing = spacing_raw[0] if isinstance(spacing_raw, (list, tuple)) and spacing_raw else spacing_raw

    return (
        f'<div class="crania-card">'
        f'<div class="crania-card-header"><span>{t(lang, "patient_info_title")}</span></div>'
        f'<table class="crania-kv-table">'
        f'<tr><td class="crania-kv-label">{t(lang, "label_modality")}</td><td class="crania-kv-val">{metadata.get("Modality", "CT")}</td></tr>'
        f'<tr><td class="crania-kv-label">{t(lang, "label_thickness")}</td><td class="crania-kv-val">{thick} mm</td></tr>'
        f'<tr><td class="crania-kv-label">{t(lang, "label_kvp")}</td><td class="crania-kv-val">{kvp} kV</td></tr>'
        f'<tr><td class="crania-kv-label">{t(lang, "label_ma")}</td><td class="crania-kv-val">{ma} mA</td></tr>'
        f'<tr><td class="crania-kv-label">{t(lang, "label_spacing")}</td><td class="crania-kv-val">{spacing} mm</td></tr>'
        f'</table>'
        f'</div>'
    )


def render_urgency_card(level: str, badge_label: str, reason: str, lang: str = "id") -> str:
    """Render Urgency Badge with clinical reason, tooltip, and persistent heuristic disclaimer."""
    icon_map = {
        "unassessable": "—",
        "normal": "✓",
        "urgent": "▲",
        "critical": "!",
    }
    icon_char = icon_map.get(level, "•")
    tooltip_attr = html.escape(t(lang, "urgency_tooltip_body"))
    tooltip_label = html.escape(t(lang, "urgency_tooltip_label"))

    return (
        f'<div class="crania-card">'
        f'<div class="crania-card-header">'
        f'<span>{t(lang, "urgency_title")}</span>'
        f'<span title="{tooltip_attr}" style="cursor:help;color:#2dd4bf;text-transform:none;font-weight:500;">ⓘ {tooltip_label}</span>'
        f'</div>'
        f'<div class="urgency-badge {level}">'
        f'<span>[{icon_char}]</span>'
        f'<span>{badge_label}</span>'
        f'</div>'
        f'<div class="urgency-reason">{reason}</div>'
        f'<div class="urgency-heuristic-note">{t(lang, "urgency_heuristic_note")}</div>'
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
        range_str = f"#{best_slices[0] + 1} – #{best_slices[-1] + 1}"
    else:
        range_str = t(lang, "agg_no_run")

    run_color = "#ef4444" if longest_run >= min_run else "#d7e0e5"
    top3_fmt = f"{top3_mean:.4f}".replace(".", ",") if lang == "id" else f"{top3_mean:.4f}"

    return (
        f'<div class="crania-card">'
        f'<div class="crania-card-header"><span>{t(lang, "agg_title")}</span></div>'
        f'<table class="crania-kv-table">'
        f'<tr>'
        f'<td class="crania-kv-label">{t(lang, "agg_longest_run")}</td>'
        f'<td class="crania-kv-val" style="color:{run_color};font-weight:700;">{longest_run} (MIN_RUN ≥ {min_run})</td>'
        f'</tr>'
        f'<tr>'
        f'<td class="crania-kv-label">{t(lang, "agg_run_range")}</td>'
        f'<td class="crania-kv-val">{range_str}</td>'
        f'</tr>'
        f'<tr>'
        f'<td class="crania-kv-label">{t(lang, "agg_total_pos")}</td>'
        f'<td class="crania-kv-val">{total_pos} slice</td>'
        f'</tr>'
        f'<tr>'
        f'<td class="crania-kv-label">{t(lang, "agg_top3_score")}</td>'
        f'<td class="crania-kv-val" style="color:#2dd4bf;font-weight:600;">{top3_fmt}</td>'
        f'</tr>'
        f'</table>'
        f'<div style="font-size:0.71rem;color:#8a99a4;margin-top:6px;line-height:1.35;">'
        f'{t(lang, "agg_top3_caption")}'
        f'</div>'
        f'</div>'
    )


def render_subtype_bars(
    slice_details: Dict[str, Any],
    config: Dict[str, Any],
    slice_idx: int,
    lang: str = "id",
) -> str:
    """Render 6 horizontal model score bars with threshold markers for CT Head."""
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
    """Create interactive Plotly model score profile across slices (1-based X axis)."""
    n_slices = len(slice_scores)
    x = list(range(1, n_slices + 1))

    fig = go.Figure()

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

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=t(lang, "chart_thresh", thresh=threshold),
        annotation_position="top left",
        annotation_font=dict(color="#f87171", size=10),
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=slice_scores,
            customdata=slice_scores,
            mode="lines+markers",
            name="Model Score",
            line=dict(color="#2dd4bf", width=2),
            marker=dict(
                size=6,
                color=["#ef4444" if val >= threshold else "#2dd4bf" for val in slice_scores],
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
                    color="#ffffff",
                    symbol="diamond",
                    line=dict(color="#2dd4bf", width=2),
                ),
                hovertemplate="Slice Aktif #%{x}<br>Skor model: %{customdata:.5f}<extra></extra>",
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
