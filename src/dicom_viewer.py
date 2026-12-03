"""Client-side DICOM-style Cine Viewport Component using Streamlit Custom Components v2 (CCv2).
Provides smooth client-side slice navigation, keyboard shortcuts, play/pause cine animation,
zoom, pan, invert, and 1x1 / 1x2 synchronized layouts without triggering a Python rerun on every slice.
Synchronizes active slice back to Python via debounced setStateValue.
"""

from typing import Any, Dict, List, Optional
import streamlit as st
import streamlit.components.v2 as ccv2

_VIEWER_HTML = """
<div id="crania-cine-wrapper" class="cine-container">
    <div id="crania-toolbar" class="cine-toolbar">
        <div class="cine-btn-group">
            <button id="btn-zoom-in" class="cine-btn" title="Perbesar (+)">+</button>
            <button id="btn-zoom-out" class="cine-btn" title="Perkecil (-)">−</button>
            <button id="btn-pan" class="cine-btn" title="Mode Geser / Pan (Drag)">✋</button>
            <button id="btn-reset" class="cine-btn" title="Reset Tampilan (R)">↺</button>
            <button id="btn-invert" class="cine-btn" title="Invert Grayscale">◑</button>
        </div>
        <div class="cine-layout-group">
            <span id="label-layout" style="font-size:0.75rem; color:#8a99a4; margin-right:4px;">Layout:</span>
            <button id="btn-layout-1x1" class="cine-btn active">1×1</button>
            <button id="btn-layout-1x2" class="cine-btn">1×2</button>
        </div>
    </div>
    
    <div id="crania-viewport" class="cine-viewport">
        <!-- 4 Corner Overlays -->
        <div class="vp-corner vp-tl" id="vp-tl"></div>
        <div class="vp-corner vp-tr" id="vp-tr"></div>
        <div class="vp-corner vp-bl" id="vp-bl"></div>
        <div class="vp-corner vp-br" id="vp-br"></div>
        
        <!-- Image Canvas Container -->
        <div id="canvas-container" class="canvas-box">
            <div id="pane-orig" class="pane hidden">
                <img id="img-orig" class="cine-img" alt="Original CT" />
            </div>
            <div id="pane-main" class="pane">
                <img id="img-main" class="cine-img" alt="Main Viewport" />
            </div>
        </div>
    </div>

    <!-- Cine Bar -->
    <div id="crania-cine-bar" class="cine-bar">
        <button id="btn-play" class="cine-bar-btn" title="Putar Cine (Spasi)">▶</button>
        <select id="select-fps" class="cine-select" title="Kecepatan Cine">
            <option value="5">5 fps</option>
            <option value="10" selected>10 fps</option>
            <option value="15">15 fps</option>
            <option value="30">30 fps</option>
        </select>
        <input type="range" id="cine-slider" class="cine-slider" min="0" max="0" value="0" />
        <span id="cine-counter" class="cine-counter">Slice 1 / 1</span>
        <button id="btn-jump-peak" class="cine-bar-btn peak-btn" title="Lompat ke Slice Tertinggi (J)">🎯 Puncak</button>
    </div>
</div>
"""

_VIEWER_CSS = """
.cine-container {
    display: flex;
    flex-direction: column;
    background: #0b1115;
    border: 1px solid #1e2a31;
    border-radius: 8px;
    overflow: hidden;
    user-select: none;
    font-family: 'Inter', -apple-system, sans-serif;
    color: #d7e0e5;
}

.cine-toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #11191e;
    padding: 6px 12px;
    border-bottom: 1px solid #1e2a31;
}

.cine-btn-group, .cine-layout-group {
    display: flex;
    gap: 4px;
    align-items: center;
}

.cine-btn {
    background: #162026;
    border: 1px solid #1e2a31;
    color: #d7e0e5;
    border-radius: 4px;
    padding: 3px 8px;
    font-size: 0.76rem;
    cursor: pointer;
    transition: all 0.15s ease;
}

.cine-btn:hover {
    border-color: #2dd4bf;
    color: #2dd4bf;
}

.cine-btn.active {
    background: #2dd4bf;
    color: #0b1115;
    font-weight: 600;
}

.cine-viewport {
    position: relative;
    background: #05080a;
    min-height: 480px;
    height: 480px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    cursor: default;
}

.cine-viewport.pan-mode {
    cursor: grab;
}

.cine-viewport.panning {
    cursor: grabbing;
}

.canvas-box {
    display: flex;
    gap: 8px;
    width: 100%;
    height: 100%;
    align-items: center;
    justify-content: center;
    transform-origin: center center;
    transition: transform 0.05s ease-out;
}

.pane {
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 1;
    height: 100%;
    max-height: 480px;
    position: relative;
}

.pane.hidden {
    display: none;
}

.cine-img {
    max-width: 100%;
    max-height: 470px;
    object-fit: contain;
    display: block;
    pointer-events: none;
}

.cine-img.invert {
    filter: invert(1);
}

.vp-corner {
    position: absolute;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    line-height: 1.35;
    color: #cbd5e1;
    background: rgba(11, 17, 21, 0.75);
    padding: 4px 8px;
    border-radius: 4px;
    pointer-events: none;
    z-index: 10;
}

.vp-tl { top: 8px; left: 8px; text-align: left; }
.vp-tr { top: 8px; right: 8px; text-align: right; }
.vp-bl { bottom: 8px; left: 8px; text-align: left; }
.vp-br { bottom: 8px; right: 8px; text-align: right; }

.cine-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #11191e;
    padding: 8px 14px;
    border-top: 1px solid #1e2a31;
}

.cine-bar-btn {
    background: #162026;
    border: 1px solid #1e2a31;
    color: #d7e0e5;
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 0.8rem;
    cursor: pointer;
    font-weight: 600;
}

.cine-bar-btn:hover {
    border-color: #2dd4bf;
    color: #2dd4bf;
}

.cine-bar-btn.peak-btn {
    color: #f59e0b;
    border-color: rgba(245, 158, 11, 0.4);
}

.cine-bar-btn.peak-btn:hover {
    background: rgba(245, 158, 11, 0.15);
}

.cine-select {
    background: #162026;
    border: 1px solid #1e2a31;
    color: #d7e0e5;
    border-radius: 4px;
    padding: 3px 6px;
    font-size: 0.75rem;
}

.cine-slider {
    flex: 1;
    accent-color: #2dd4bf;
    cursor: pointer;
}

.cine-counter {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #8a99a4;
    white-space: nowrap;
}
"""

_VIEWER_JS = """
export default function (component) {
    const { parentElement, data, setStateValue } = component;
    if (!data) return;

    const slices = data.slices || [];
    const overlays = data.overlays || {};
    const totalSlices = slices.length;
    if (totalSlices === 0) return;

    let currentIndex = data.currentIndex !== undefined ? data.currentIndex : 0;
    let isPlaying = false;
    let playInterval = null;
    let fps = 10;
    let zoomLevel = 1.0;
    let panX = 0, panY = 0;
    let isPanMode = false;
    let isDragging = false;
    let dragStartX = 0, dragStartY = 0;
    let isInverted = false;
    let layoutMode = data.layoutMode || "1x1"; // "1x1" or "1x2"
    let debounceTimer = null;

    // DOM Elements
    const root = parentElement.querySelector("#crania-cine-wrapper");
    const viewport = parentElement.querySelector("#crania-viewport");
    const canvasBox = parentElement.querySelector("#canvas-container");
    const imgMain = parentElement.querySelector("#img-main");
    const imgOrig = parentElement.querySelector("#img-orig");
    const paneOrig = parentElement.querySelector("#pane-orig");
    const slider = parentElement.querySelector("#cine-slider");
    const counter = parentElement.querySelector("#cine-counter");
    const btnPlay = parentElement.querySelector("#btn-play");
    const selectFps = parentElement.querySelector("#select-fps");
    const btnJumpPeak = parentElement.querySelector("#btn-jump-peak");

    const vpTL = parentElement.querySelector("#vp-tl");
    const vpTR = parentElement.querySelector("#vp-tr");
    const vpBL = parentElement.querySelector("#vp-bl");
    const vpBR = parentElement.querySelector("#vp-br");

    const btnZoomIn = parentElement.querySelector("#btn-zoom-in");
    const btnZoomOut = parentElement.querySelector("#btn-zoom-out");
    const btnPan = parentElement.querySelector("#btn-pan");
    const btnReset = parentElement.querySelector("#btn-reset");
    const btnInvert = parentElement.querySelector("#btn-invert");
    const btn1x1 = parentElement.querySelector("#btn-layout-1x1");
    const btn1x2 = parentElement.querySelector("#btn-layout-1x2");

    // Init slider bounds
    slider.max = totalSlices - 1;
    slider.value = currentIndex;

    function emitSliceChange(idx) {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => {
            if (setStateValue) {
                setStateValue("selectedSliceIdx", idx);
            }
        }, 300);
    }

    function renderSlice(idx) {
        if (idx < 0) idx = 0;
        if (idx >= totalSlices) idx = totalSlices - 1;
        currentIndex = idx;
        slider.value = idx;

        const sliceItem = slices[idx] || {};
        const rawOnly = !!data.rawOnly;
        const sliceScore = sliceItem.score !== undefined ? sliceItem.score : 0.0;
        const thresh = data.threshold !== undefined ? data.threshold : 0.02;
        const isPos = !rawOnly && sliceScore >= thresh;

        // Choose image: rawOnly forces base image; otherwise show overlay if active & positive
        const hasOverlay = !!overlays[idx];
        const viewMode = data.viewMode || "target"; // "gradcam", "target", "orig", "heatmap"

        if (rawOnly || viewMode === "orig") {
            imgMain.src = sliceItem.baseUri || "";
        } else if (hasOverlay && isPos) {
            imgMain.src = overlays[idx];
        } else {
            imgMain.src = sliceItem.baseUri || "";
        }

        if (layoutMode === "1x2" && !rawOnly) {
            paneOrig.classList.remove("hidden");
            imgOrig.src = sliceItem.baseUri || "";
        } else {
            paneOrig.classList.add("hidden");
        }

        // Update Overlays
        vpTL.innerHTML = `<strong>${data.seriesLabel || "Head CT Series"}</strong><br><span style="color:#8a99a4;">Slice #${idx + 1} / ${totalSlices}</span>`;
        vpTR.innerHTML = `<span style="color:#2dd4bf;font-weight:600;">${data.modalityTag || "CT"}</span><br><span style="color:#8a99a4;">${data.thickness || "N/A"}</span>`;
        vpBL.innerHTML = `FOV: ${data.fov || "250 mm"}<br>kVp: ${data.kvp || "N/A"} · mA: ${data.ma || "N/A"}`;

        if (rawOnly) {
            vpBR.innerHTML = `Win: ${data.windowLabel || "Raw"}<br><span style="color:#8a99a4;">RAW VIEW ONLY</span>`;
            btnJumpPeak.style.display = "none";
        } else {
            const scoreColor = isPos ? "#ef4444" : "#2dd4bf";
            const scoreTag = isPos ? "URGENT" : "NORMAL";
            vpBR.innerHTML = `Win: ${data.windowLabel || "3-Win"}<br><span style="color:${scoreColor};font-weight:700;">p(any)=${sliceScore.toFixed(4)} [${scoreTag}]</span>`;
            btnJumpPeak.style.display = "";
        }

        counter.textContent = `Slice ${idx + 1} / ${totalSlices}`;
    }

    function updateTransform() {
        canvasBox.style.transform = `translate(${panX}px, ${panY}px) scale(${zoomLevel})`;
    }

    function resetView() {
        zoomLevel = 1.0;
        panX = 0;
        panY = 0;
        isInverted = false;
        imgMain.classList.remove("invert");
        imgOrig.classList.remove("invert");
        updateTransform();
    }

    function togglePlay() {
        isPlaying = !isPlaying;
        if (isPlaying) {
            btnPlay.textContent = "⏸";
            btnPlay.style.color = "#2dd4bf";
            playInterval = setInterval(() => {
                let nextIdx = (currentIndex + 1) % totalSlices;
                renderSlice(nextIdx);
            }, 1000 / fps);
        } else {
            btnPlay.textContent = "▶";
            btnPlay.style.color = "#d7e0e5";
            clearInterval(playInterval);
            emitSliceChange(currentIndex);
        }
    }

    // Event Bindings
    slider.oninput = (e) => {
        const val = parseInt(e.target.value, 10);
        renderSlice(val);
    };

    slider.onchange = (e) => {
        const val = parseInt(e.target.value, 10);
        emitSliceChange(val);
    };

    btnPlay.onclick = () => togglePlay();

    selectFps.onchange = (e) => {
        fps = parseInt(e.target.value, 10) || 10;
        if (isPlaying) {
            clearInterval(playInterval);
            playInterval = setInterval(() => {
                let nextIdx = (currentIndex + 1) % totalSlices;
                renderSlice(nextIdx);
            }, 1000 / fps);
        }
    };

    btnJumpPeak.onclick = () => {
        if (data.peakSliceIdx !== undefined) {
            renderSlice(data.peakSliceIdx);
            emitSliceChange(data.peakSliceIdx);
        }
    };

    btnZoomIn.onclick = () => {
        zoomLevel = Math.min(zoomLevel + 0.25, 4.0);
        updateTransform();
    };

    btnZoomOut.onclick = () => {
        zoomLevel = Math.max(zoomLevel - 0.25, 0.5);
        updateTransform();
    };

    btnPan.onclick = () => {
        isPanMode = !isPanMode;
        btnPan.classList.toggle("active", isPanMode);
        viewport.classList.toggle("pan-mode", isPanMode);
    };

    btnReset.onclick = () => resetView();

    btnInvert.onclick = () => {
        isInverted = !isInverted;
        imgMain.classList.toggle("invert", isInverted);
        imgOrig.classList.toggle("invert", isInverted);
    };

    btn1x1.onclick = () => {
        layoutMode = "1x1";
        btn1x1.classList.add("active");
        btn1x2.classList.remove("active");
        renderSlice(currentIndex);
    };

    btn1x2.onclick = () => {
        layoutMode = "1x2";
        btn1x2.classList.add("active");
        btn1x1.classList.remove("active");
        renderSlice(currentIndex);
    };

    // Pan interaction
    viewport.onmousedown = (e) => {
        if (!isPanMode) return;
        isDragging = true;
        dragStartX = e.clientX - panX;
        dragStartY = e.clientY - panY;
        viewport.classList.add("panning");
    };

    window.onmousemove = (e) => {
        if (!isDragging) return;
        panX = e.clientX - dragStartX;
        panY = e.clientY - dragStartY;
        updateTransform();
    };

    window.onmouseup = () => {
        if (isDragging) {
            isDragging = false;
            viewport.classList.remove("panning");
        }
    };

    // Wheel navigation (smooth scroll slice change)
    viewport.onwheel = (e) => {
        e.preventDefault();
        if (e.deltaY > 0) {
            renderSlice(currentIndex + 1);
        } else {
            renderSlice(currentIndex - 1);
        }
        emitSliceChange(currentIndex);
    };

    // Keyboard Shortcuts
    window.onkeydown = (e) => {
        if (["input", "textarea", "select"].includes(document.activeElement?.tagName?.toLowerCase())) return;

        if (e.key === "ArrowRight") {
            e.preventDefault();
            renderSlice(currentIndex + 1);
            emitSliceChange(currentIndex);
        } else if (e.key === "ArrowLeft") {
            e.preventDefault();
            renderSlice(currentIndex - 1);
            emitSliceChange(currentIndex);
        } else if (e.key === " " || e.code === "Space") {
            e.preventDefault();
            togglePlay();
        } else if (e.key === "Home") {
            e.preventDefault();
            renderSlice(0);
            emitSliceChange(0);
        } else if (e.key === "End") {
            e.preventDefault();
            renderSlice(totalSlices - 1);
            emitSliceChange(totalSlices - 1);
        } else if (e.key === "j" || e.key === "J") {
            e.preventDefault();
            btnJumpPeak.click();
        } else if (e.key === "r" || e.key === "R") {
            e.preventDefault();
            resetView();
        } else if (e.key === "+" || e.key === "=") {
            e.preventDefault();
            btnZoomIn.click();
        } else if (e.key === "-" || e.key === "_") {
            e.preventDefault();
            btnZoomOut.click();
        }
    };

    // Initial render
    renderSlice(currentIndex);
}
"""

_DICOM_CINE_COMPONENT = ccv2.component(
    "crania_dicom_cine_viewer",
    html=_VIEWER_HTML,
    css=_VIEWER_CSS,
    js=_VIEWER_JS,
)


def render_client_dicom_viewer(
    slices_data: List[Dict[str, Any]],
    overlays_dict: Dict[int, str],
    current_idx: int,
    peak_idx: int,
    threshold: float,
    view_mode: str = "target",
    layout_mode: str = "1x1",
    series_label: str = "Anonymous Head CT Series",
    modality_tag: str = "CT",
    window_label: str = "3-Win",
    fov: str = "250 mm",
    kvp: str = "120",
    ma: str = "200",
    thickness: str = "3.0 mm",
    raw_only: bool = False,
    key: str = "cine_viewer",
) -> int:
    """Mount the client-side DICOM cine viewer component and return the active slice index.
    
    Args:
        slices_data: List of slice dicts with 'baseUri' (data URI JPEG/PNG) and 'score' (float).
        overlays_dict: Dict of {slice_index: overlay_data_uri} for gated slices.
        current_idx: Initial active slice index.
        peak_idx: Index of slice with highest anomaly score.
        threshold: Classification threshold for visual gating.
        raw_only: If True, displays raw images without scores, overlays, or 1x2 Grad-CAM split.
    """
    comp_data = {
        "slices": slices_data,
        "overlays": overlays_dict,
        "currentIndex": current_idx,
        "peakSliceIdx": peak_idx,
        "threshold": threshold,
        "viewMode": view_mode,
        "layoutMode": layout_mode,
        "seriesLabel": series_label,
        "modalityTag": modality_tag,
        "windowLabel": window_label,
        "fov": fov,
        "kvp": kvp,
        "ma": ma,
        "thickness": thickness,
        "rawOnly": raw_only,
    }

    result = _DICOM_CINE_COMPONENT(
        data=comp_data,
        key=key,
    )

    if result and hasattr(result, "selectedSliceIdx") and result.selectedSliceIdx is not None:
        return int(result.selectedSliceIdx)
    return current_idx
