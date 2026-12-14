"""Client-side DICOM-style Cine Viewport Component using Streamlit Custom Components v2 (CCv2).
Provides smooth client-side slice navigation, keyboard shortcuts, play/pause cine animation,
zoom, pan, grayscale invert, strict below-threshold visual gating, and reliable 2-way slice sync
via monotonic client nonces and Python sync sequence counters.
"""

from typing import Any, Dict, List, Optional, Tuple
import streamlit.components.v2 as ccv2

CINE_FPS_OPTIONS: Tuple[int, ...] = (1, 2, 3, 5, 10, 15, 30)
DEFAULT_CINE_FPS: int = 3


def _build_fps_options_html(
    options: Tuple[int, ...] = CINE_FPS_OPTIONS,
    default_fps: int = DEFAULT_CINE_FPS,
) -> str:
    rows = []
    for fps in options:
        selected_attr = " selected" if fps == default_fps else ""
        rows.append(f'            <option value="{fps}"{selected_attr}>{fps} fps</option>')
    return "\n".join(rows)


_VIEWER_HTML = """
<div id="crania-cine-wrapper" class="cine-container" tabindex="0">
    <div id="crania-toolbar" class="cine-toolbar">
        <div class="cine-btn-group">
            <button id="btn-zoom-in" class="cine-btn" title="Perbesar (+)">+</button>
            <button id="btn-zoom-out" class="cine-btn" title="Perkecil (-)">−</button>
            <button id="btn-pan" class="cine-btn" title="Mode geser / pan (drag)">Geser</button>
            <button id="btn-ruler" class="cine-btn" title="Ukur jarak perkiraan mm (M): klik dan tarik">Ukur mm</button>
            <button id="btn-reset" class="cine-btn" title="Reset tampilan dan pengukuran (R)">↺ Reset</button>
            <button id="btn-invert" class="cine-btn" title="Inversi grayscale (aktif pada mode Brain/Subdural/Bone)">◑</button>
            <button id="btn-toggle-ov" class="cine-btn active" title="Tampil atau sembunyikan overlay (G)">G</button>
        </div>
        <div class="cine-layout-group">
            <span id="label-zoom-badge" class="cine-pill">100%</span>
            <span id="label-mode-badge" class="cine-mode-badge"></span>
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

        <!-- Interactive Caliper / Ruler Overlay -->
        <svg id="ruler-svg" class="ruler-svg"></svg>
    </div>

    <!-- Cine Bar -->
    <div id="crania-cine-bar" class="cine-bar">
        <button id="btn-prev" class="cine-bar-btn" title="Slice Sebelumnya (←)">◀</button>
        <button id="btn-play" class="cine-bar-btn" title="Putar / Jeda Cine (Spasi)">▶</button>
        <button id="btn-next" class="cine-bar-btn" title="Slice Berikutnya (→)">▶|</button>
        <select id="select-fps" class="cine-select" title="Kecepatan Cine (fps)" aria-label="Kecepatan pemutaran cine (fps)">
__FPS_OPTIONS__
        </select>
        <input type="range" id="cine-slider" class="cine-slider" min="0" max="0" value="0" />
        <span id="cine-counter" class="cine-counter">Slice 1 / 1</span>
        <button id="btn-next-pos" class="cine-bar-btn pos-btn" title="Lompat ke slice positif berikutnya (N)">Positif ›</button>
        <button id="btn-jump-peak" class="cine-bar-btn peak-btn" title="Lompat ke slice skor tertinggi (J)">Puncak</button>
    </div>

    <!-- Live Client Status / Gating Line -->
    <div id="cine-live-note" class="cine-live-note"></div>
</div>
""".replace("__FPS_OPTIONS__", _build_fps_options_html())

_VIEWER_CSS = """
.cine-container {
    display: flex;
    flex-direction: column;
    background: #1E272E;
    border: 1px solid rgba(245, 246, 250, 0.14);
    border-radius: 10px;
    overflow: hidden;
    user-select: none;
    font-family: 'IBM Plex Sans', -apple-system, sans-serif;
    color: #F5F6FA;
    outline: none;
}

.cine-toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    background: #253039;
    padding: 6px 12px;
    border-bottom: 1px solid rgba(245, 246, 250, 0.12);
}

.cine-btn-group, .cine-layout-group {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    align-items: center;
}

.cine-mode-badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #9AA8B5;
}

.cine-btn {
    background: #2D3A45;
    border: 1px solid rgba(245, 246, 250, 0.14);
    color: #F5F6FA;
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 0.76rem;
    cursor: pointer;
    transition: border-color 180ms ease-out, color 180ms ease-out, background-color 180ms ease-out;
}

.cine-btn:hover:not(:disabled) {
    background: #344452;
    border-color: rgba(245, 246, 250, 0.34);
    color: #F5F6FA;
}

.cine-btn:focus-visible,
.cine-bar-btn:focus-visible,
.cine-select:focus-visible,
.cine-slider:focus-visible {
    outline: 2px solid #2EB8B0;
    outline-offset: 2px;
    box-shadow: 0 0 0 3px rgba(46, 184, 176, 0.32);
}

.cine-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
}

.cine-btn.active {
    background: #344452;
    border-color: rgba(245, 246, 250, 0.34);
    color: #F5F6FA;
    box-shadow: inset 0 -2px 0 #2EB8B0;
    font-weight: 600;
}

.cine-viewport {
    position: relative;
    background: #0B1014;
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

.cine-viewport.ruler-mode {
    cursor: crosshair;
}

.ruler-svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 15;
}

.cine-pill {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.7rem;
    padding: 2px 7px;
    border-radius: 4px;
    background: #2D3A45;
    border: 1px solid rgba(245, 246, 250, 0.14);
    color: #CBD5E1;
    font-weight: 500;
}

.cine-bar-btn.pos-btn {
    color: #FF7A8F;
    border-color: rgba(255, 122, 143, 0.45);
}

.cine-bar-btn.pos-btn:hover {
    background: rgba(255, 122, 143, 0.14);
    border-color: #FF7A8F;
    color: #FF7A8F;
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
    min-width: 0;
    height: 100%;
    max-height: 480px;
    padding: 18px 12px;
    box-sizing: border-box;
    position: relative;
}

.pane.hidden {
    display: none;
}

.cine-img {
    height: min(416px, 100%);
    width: auto;
    max-width: 100%;
    max-height: 416px;
    aspect-ratio: 1 / 1;
    object-fit: contain;
    display: block;
    pointer-events: none;
}

.canvas-box.dual-pane .pane {
    padding: 16px 6px;
}

.canvas-box.dual-pane .cine-img {
    width: min(100%, 340px);
    height: auto;
    max-height: 360px;
}

.cine-img.invert {
    filter: invert(1);
}

.vp-corner {
    position: absolute;
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.72rem;
    line-height: 1.42;
    color: #CBD5E1;
    background: transparent;
    border: none;
    padding: 2px 4px;
    text-shadow: 0 1px 3px rgba(0, 0, 0, 0.96), 0 0 8px rgba(0, 0, 0, 0.88);
    pointer-events: none;
    z-index: 10;
}

.vp-tl { top: 8px; left: 10px; text-align: left; }
.vp-tr { top: 8px; right: 10px; text-align: right; }
.vp-bl { bottom: 8px; left: 10px; text-align: left; }
.vp-br { bottom: 8px; right: 10px; text-align: right; }

.cine-bar {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    background: #253039;
    padding: 8px 12px;
    border-top: 1px solid rgba(245, 246, 250, 0.12);
}

.cine-bar-btn {
    background: #2D3A45;
    border: 1px solid rgba(245, 246, 250, 0.14);
    color: #F5F6FA;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.78rem;
    cursor: pointer;
    font-weight: 600;
    transition: border-color 180ms ease-out, color 180ms ease-out, background-color 180ms ease-out;
}

.cine-bar-btn:hover {
    background: #344452;
    border-color: rgba(245, 246, 250, 0.34);
    color: #F5F6FA;
}

.cine-bar-btn.peak-btn {
    color: #F5F6FA;
    border-color: rgba(245, 246, 250, 0.24);
}

.cine-bar-btn.peak-btn:hover {
    background: rgba(46, 184, 176, 0.14);
    border-color: #2EB8B0;
    color: #F5F6FA;
}

.cine-select {
    background: #2D3A45;
    border: 1px solid rgba(245, 246, 250, 0.14);
    color: #F5F6FA;
    border-radius: 6px;
    padding: 4px 7px;
    font-size: 0.75rem;
    font-variant-numeric: tabular-nums;
    cursor: pointer;
}

.cine-slider {
    flex: 1;
    min-width: 110px;
    accent-color: #2EB8B0;
    cursor: pointer;
}

.cine-counter {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.75rem;
    color: #CBD5E1;
    white-space: nowrap;
}

.cine-live-note {
    background: #161D23;
    color: #CBD5E1;
    font-size: 0.74rem;
    text-align: center;
    padding: 6px 10px;
    border-top: 1px solid rgba(245, 246, 250, 0.12);
    min-height: 24px;
}

.cine-live-note:empty {
    display: none;
}

/* Light Mode overrides for viewer chrome (viewport stays dark for CT contrast) */
.cine-container.light-mode {
    background: #FCFDFE;
    border-color: #D5DCE6;
    color: #1E272E;
}

.cine-container.light-mode .cine-toolbar,
.cine-container.light-mode .cine-bar {
    background: #F5F6FA;
    border-color: #D5DCE6;
}

.cine-container.light-mode .cine-mode-badge {
    color: #475569;
}

.cine-container.light-mode .cine-btn,
.cine-container.light-mode .cine-bar-btn,
.cine-container.light-mode .cine-select {
    background: #FCFDFE;
    border-color: #B8C4D4;
    color: #1E272E;
}

.cine-container.light-mode .cine-btn:focus-visible,
.cine-container.light-mode .cine-bar-btn:focus-visible,
.cine-container.light-mode .cine-select:focus-visible,
.cine-container.light-mode .cine-slider:focus-visible {
    outline-color: #006B68;
    box-shadow: 0 0 0 3px rgba(0, 107, 104, 0.28);
}

.cine-container.light-mode .cine-btn:hover:not(:disabled),
.cine-container.light-mode .cine-bar-btn:hover {
    background: #E8EDF4;
    border-color: #64748B;
    color: #1E272E;
}

.cine-container.light-mode .cine-btn.active {
    background: #DDE5EF;
    border-color: #64748B;
    color: #1E272E;
    box-shadow: inset 0 -2px 0 #006B68;
}

.cine-container.light-mode .cine-bar-btn.peak-btn {
    color: #1E272E;
    border-color: #94A3B8;
}

.cine-container.light-mode .cine-bar-btn.peak-btn:hover {
    background: rgba(0, 107, 104, 0.10);
    border-color: #006B68;
    color: #006B68;
}

.cine-container.light-mode .cine-bar-btn.pos-btn {
    color: #B91C1C;
    border-color: rgba(185, 28, 28, 0.45);
}

.cine-container.light-mode .cine-bar-btn.pos-btn:hover {
    background: rgba(185, 28, 28, 0.10);
    color: #B91C1C;
    border-color: #B91C1C;
}

.cine-container.light-mode .cine-pill {
    background: #E8EDF4;
    border-color: #CBD5E1;
    color: #334155;
}

.cine-container.light-mode .cine-slider {
    accent-color: #006B68;
}

.cine-container.light-mode .cine-counter {
    color: #475569;
}

.cine-container.light-mode .cine-live-note {
    background: #E8EDF4;
    color: #334155;
    border-top-color: #D5DCE6;
}

@media (prefers-reduced-motion: reduce) {
    .cine-btn,
    .cine-bar-btn,
    .canvas-box {
        transition: none !important;
    }
}
"""

_VIEWER_JS = """
export default function (component) {
    const { parentElement, data, setStateValue } = component;
    if (!data) return;

    const slices = data.slices || [];
    const totalSlices = slices.length;
    if (totalSlices === 0) return;

    // Persist state across Streamlit re-hydrations on the same mounted element
    if (!parentElement._craniaState) {
        parentElement._craniaState = {
            currentIndex: data.currentIndex ?? 0,
            lastPySyncSeq: data.syncSeq ?? 0,
            nonceCounter: 0,
            isPlaying: false,
            playInterval: null,
            fps: __DEFAULT_CINE_FPS__,
            zoomLevel: 1.0,
            panX: 0,
            panY: 0,
            isPanMode: false,
            isRulerMode: false,
            isDrawingRuler: false,
            rulerStart: null,
            rulerEnd: null,
            isDragging: false,
            dragStartX: 0,
            dragStartY: 0,
            isInverted: false,
            overlayEnabled: true,
            debounceTimer: null,
            initialized: false,
        };
    }

    const st = parentElement._craniaState;
    st.data = data;

    // Sync slice index from Python ONLY on initial mount or when Python explicitly incremented syncSeq
    const incomingSeq = data.syncSeq ?? 0;
    if (!st.initialized || incomingSeq !== st.lastPySyncSeq) {
        st.currentIndex = Math.max(0, Math.min(totalSlices - 1, data.currentIndex ?? 0));
        st.lastPySyncSeq = incomingSeq;
    } else if (st.currentIndex >= totalSlices) {
        st.currentIndex = 0;
    }

    // Enforce grayscale-only invert rule
    if (!data.isGrayscale && st.isInverted) {
        st.isInverted = false;
    }

    const wrapper = parentElement.querySelector("#crania-cine-wrapper");
    if (wrapper) {
        wrapper.classList.toggle("light-mode", data.themeMode === "light");
    }

    const viewport = parentElement.querySelector("#crania-viewport");
    const canvasBox = parentElement.querySelector("#canvas-container");
    const imgMain = parentElement.querySelector("#img-main");
    const imgOrig = parentElement.querySelector("#img-orig");
    const paneOrig = parentElement.querySelector("#pane-orig");
    const slider = parentElement.querySelector("#cine-slider");
    const counter = parentElement.querySelector("#cine-counter");
    const btnPrev = parentElement.querySelector("#btn-prev");
    const btnPlay = parentElement.querySelector("#btn-play");
    const btnNext = parentElement.querySelector("#btn-next");
    const selectFps = parentElement.querySelector("#select-fps");
    const btnNextPos = parentElement.querySelector("#btn-next-pos");
    const btnJumpPeak = parentElement.querySelector("#btn-jump-peak");
    const liveNote = parentElement.querySelector("#cine-live-note");
    const modeBadge = parentElement.querySelector("#label-mode-badge");
    const zoomBadge = parentElement.querySelector("#label-zoom-badge");
    const rulerSvg = parentElement.querySelector("#ruler-svg");

    const vpTL = parentElement.querySelector("#vp-tl");
    const vpTR = parentElement.querySelector("#vp-tr");
    const vpBL = parentElement.querySelector("#vp-bl");
    const vpBR = parentElement.querySelector("#vp-br");

    const btnZoomIn = parentElement.querySelector("#btn-zoom-in");
    const btnZoomOut = parentElement.querySelector("#btn-zoom-out");
    const btnPan = parentElement.querySelector("#btn-pan");
    const btnRuler = parentElement.querySelector("#btn-ruler");
    const btnReset = parentElement.querySelector("#btn-reset");
    const btnInvert = parentElement.querySelector("#btn-invert");
    const btnToggleOv = parentElement.querySelector("#btn-toggle-ov");

    slider.max = totalSlices - 1;
    btnInvert.disabled = !data.isGrayscale;
    if (selectFps && selectFps.value !== String(st.fps)) {
        selectFps.value = String(st.fps);
    }

    function emitSliceChange(idx, immediate = false) {
        clearTimeout(st.debounceTimer);
        const send = () => {
            if (setStateValue) {
                st.nonceCounter += 1;
                setStateValue("clientEvent", {
                    idx: idx,
                    nonce: `${Date.now()}_${st.nonceCounter}`,
                });
            }
        };
        if (immediate) {
            send();
        } else {
            st.debounceTimer = setTimeout(send, 300);
        }
    }

    function formatNum(num, decimals) {
        return Number(num).toFixed(decimals);
    }

    function drawRuler() {
        if (!rulerSvg) return;
        if (!st.rulerStart || !st.rulerEnd) {
            rulerSvg.innerHTML = "";
            return;
        }
        const x1 = st.rulerStart.x;
        const y1 = st.rulerStart.y;
        const x2 = st.rulerEnd.x;
        const y2 = st.rulerEnd.y;
        const distPx = Math.hypot(x2 - x1, y2 - y1);

        // Calibrate mm using rendered CT image width vs DICOM FOV (mm)
        const imgRect = imgMain.getBoundingClientRect();
        const fovStr = String(st.data?.fov || "250").replace(/[^0-9.]/g, "");
        const fovMm = parseFloat(fovStr) || 250.0;
        const pxPerMm = imgRect.width > 10 ? imgRect.width / fovMm : 1.0;
        const distMm = distPx / pxPerMm;

        const mx = (x1 + x2) / 2;
        const my = (y1 + y2) / 2 - 12;
        const label = `~${distMm.toFixed(1)} mm`;

        rulerSvg.innerHTML = `
            <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#2EB8B0" stroke-width="2" stroke-dasharray="5,3" />
            <circle cx="${x1}" cy="${y1}" r="4" fill="#2EB8B0" stroke="#0B1014" stroke-width="1.5" />
            <circle cx="${x2}" cy="${y2}" r="4" fill="#2EB8B0" stroke="#0B1014" stroke-width="1.5" />
            <rect x="${mx - 36}" y="${my - 11}" width="72" height="20" rx="4" fill="rgba(11,16,20,0.92)" stroke="#2EB8B0" stroke-width="1" />
            <text x="${mx}" y="${my + 3}" text-anchor="middle" fill="#F5F6FA" font-family="IBM Plex Mono, monospace" font-size="11" font-weight="600">${label}</text>
        `;
    }

    function updateTransform() {
        canvasBox.style.transform = `translate(${st.panX}px, ${st.panY}px) scale(${st.zoomLevel})`;
        imgMain.classList.toggle("invert", st.isInverted && !!st.data.isGrayscale);
        imgOrig.classList.toggle("invert", st.isInverted && !!st.data.isGrayscale);
        btnToggleOv.classList.toggle("active", st.overlayEnabled);
        if (zoomBadge) {
            zoomBadge.textContent = `${Math.round(st.zoomLevel * 100)}%`;
        }
        drawRuler();
    }

    function renderSlice(idx) {
        const curData = st.data;
        const curSlices = curData.slices || [];
        const nTotal = curSlices.length;
        if (nTotal === 0) return;

        if (idx < 0) idx = 0;
        if (idx >= nTotal) idx = nTotal - 1;
        st.currentIndex = idx;
        slider.value = idx;

        const sliceItem = curSlices[idx] || {};
        const rawOnly = !!curData.rawOnly;
        const lang = curData.lang || "id";
        const sliceScore = sliceItem.score !== undefined ? Number(sliceItem.score) : 0.0;
        const thresh = curData.threshold !== undefined ? Number(curData.threshold) : 0.02;
        const isPos = !rawOnly && sliceScore >= thresh;

        const overlays = curData.overlays || {};
        const hasOverlay = Object.prototype.hasOwnProperty.call(overlays, String(idx)) || Object.prototype.hasOwnProperty.call(overlays, idx);
        const ovUri = overlays[idx] ?? overlays[String(idx)];
        const viewMode = curData.viewMode || "target";
        const layoutMode = curData.layoutMode || "1x1";

        // Strict visual gating: slices below threshold NEVER display heatmap or target
        const disclaimerText = curData.overlayDisclaimerText || "";
        let noteText = "";
        if (rawOnly || viewMode === "orig" || !st.overlayEnabled) {
            imgMain.src = sliceItem.baseUri || "";
        } else if (!isPos) {
            imgMain.src = sliceItem.baseUri || "";
            if (lang === "id") {
                noteText = `Skor slice (${formatNum(sliceScore, 4)}) < ambang (${formatNum(thresh, 4)}): overlay disembunyikan.`;
            } else {
                noteText = `Slice score (${formatNum(sliceScore, 4)}) < threshold (${formatNum(thresh, 4)}): overlay hidden.`;
            }
        } else if (hasOverlay && ovUri) {
            imgMain.src = ovUri;
            noteText = disclaimerText;
        } else {
            imgMain.src = sliceItem.baseUri || "";
            noteText = curData.loadingOverlayText || "Memuat overlay slice...";
        }

        const isDualPane = layoutMode === "1x2" && !rawOnly;
        canvasBox.classList.toggle("dual-pane", isDualPane);
        if (isDualPane) {
            paneOrig.classList.remove("hidden");
            imgOrig.src = sliceItem.baseUri || "";
            // In 1x2 mode, right pane shows gated overlay even if toolbar is set to 'orig'
            if (st.overlayEnabled && isPos && hasOverlay && ovUri) {
                imgMain.src = ovUri;
                if (!noteText) noteText = disclaimerText;
            }
        } else {
            paneOrig.classList.add("hidden");
        }

        liveNote.textContent = noteText;
        modeBadge.textContent = rawOnly ? "" : `${curData.modeDisplayLabel || ""} · ${layoutMode}`;

        // 4-Corner Borderless PACS Overlays (omit missing N/A tags cleanly)
        const isCleanVal = (v) => {
            const s = String(v ?? "").trim();
            return s.length > 0 && !/^N\/A(\b|$)/i.test(s);
        };
        vpTL.innerHTML = `<strong style="color:#F5F6FA;">${curData.seriesLabel || "Head CT"}</strong><br><span style="color:#CBD5E1;">Slice #${idx + 1} / ${nTotal}</span>`;
        const thickLine = isCleanVal(curData.thickness) ? `<br><span style="color:#9AA8B5;">${curData.thickness}</span>` : "";
        vpTR.innerHTML = `<span style="color:#E2E8F0;font-weight:600;">${curData.modalityTag || "CT"}</span>${thickLine}`;
        const expParts = [];
        if (isCleanVal(curData.kvp)) expParts.push(`kVp: ${curData.kvp}`);
        if (isCleanVal(curData.ma)) expParts.push(`mA: ${curData.ma}`);
        const expLine = expParts.length > 0 ? `<br><span style="color:#9AA8B5;">${expParts.join(" · ")}</span>` : "";
        vpBL.innerHTML = `FOV: ${curData.fov || "250.0 mm"}${expLine}`;

        if (rawOnly) {
            vpBR.innerHTML = `Win: ${curData.windowLabel || "Raw"}<br><span style="color:#9AA8B5;">RAW VIEW ONLY</span>`;
            btnJumpPeak.style.display = "none";
            if (btnNextPos) btnNextPos.style.display = "none";
            btnToggleOv.style.display = "none";
        } else {
            const cmpSym = isPos ? "≥" : "<";
            const scoreColor = isPos ? "#FF7A8F" : "#2ED573";
            const statusWord = isPos ? "≥ AMBANG" : "< AMBANG";
            const chipLabel = lang === "id"
                ? `skor any = ${formatNum(sliceScore, 4)} ${cmpSym} ambang (${formatNum(thresh, 4)})`
                : `any score = ${formatNum(sliceScore, 4)} ${cmpSym} threshold (${formatNum(thresh, 4)})`;
            const statusSuffix = lang === "id" ? statusWord : (isPos ? "ABOVE THRESH" : "BELOW THRESH");
            vpBR.innerHTML = `<span style="color:${scoreColor};font-weight:700;">${chipLabel} [${statusSuffix}]</span><br>${curData.windowLabel || "3-Win"} · ${curData.matrixSize || 224}×${curData.matrixSize || 224}`;
            btnJumpPeak.style.display = "";
            if (btnNextPos) btnNextPos.style.display = "";
            btnToggleOv.style.display = "";
        }

        counter.textContent = `Slice ${idx + 1} / ${nTotal}`;
        updateTransform();
    }

    function resetView() {
        st.zoomLevel = 1.0;
        st.panX = 0;
        st.panY = 0;
        st.isInverted = false;
        st.rulerStart = null;
        st.rulerEnd = null;
        updateTransform();
    }

    function jumpNextPositive() {
        stopPlay(false);
        const curSlices = st.data.slices || [];
        const thresh = Number(st.data.threshold ?? 0.02);
        const n = curSlices.length;
        if (n === 0) return;
        for (let offset = 1; offset <= n; offset++) {
            const cand = (st.currentIndex + offset) % n;
            if (Number(curSlices[cand]?.score ?? 0) >= thresh) {
                st.renderSlice(cand);
                st.emitSliceChange(cand, true);
                return;
            }
        }
    }

    function stopPlay(shouldEmit = true) {
        if (st.isPlaying) {
            st.isPlaying = false;
            btnPlay.textContent = "▶";
            btnPlay.style.color = "";
            clearInterval(st.playInterval);
            st.playInterval = null;
            if (shouldEmit) {
                emitSliceChange(st.currentIndex, true);
            }
        }
    }

    function togglePlay() {
        if (st.isPlaying) {
            stopPlay(true);
        } else {
            const nTotal = (st.data.slices || []).length;
            if (nTotal <= 1) return;
            st.isPlaying = true;
            btnPlay.textContent = "⏸";
            btnPlay.style.color = st.data.themeMode === "light" ? "#006B68" : "#2EB8B0";
            st.playInterval = setInterval(() => {
                const len = (st.data.slices || []).length;
                if (len === 0) return;
                renderSlice((st.currentIndex + 1) % len);
            }, Math.round(1000 / st.fps));
        }
    }

    st.renderSlice = renderSlice;
    st.resetView = resetView;
    st.togglePlay = togglePlay;
    st.stopPlay = stopPlay;
    st.emitSliceChange = emitSliceChange;

    if (!st.initialized) {
        slider.oninput = (e) => {
            stopPlay(false);
            const val = parseInt(e.target.value, 10);
            st.renderSlice(val);
            st.emitSliceChange(val, false);
        };

        btnPrev.onclick = () => {
            stopPlay(false);
            st.renderSlice(st.currentIndex - 1);
            st.emitSliceChange(st.currentIndex, true);
        };

        btnPlay.onclick = () => st.togglePlay();

        btnNext.onclick = () => {
            stopPlay(false);
            st.renderSlice(st.currentIndex + 1);
            st.emitSliceChange(st.currentIndex, true);
        };

        if (btnNextPos) {
            btnNextPos.onclick = () => jumpNextPositive();
        }

        selectFps.onchange = (e) => {
            const parsed = parseInt(e.target.value, 10);
            st.fps = Number.isFinite(parsed) && parsed > 0 ? parsed : __DEFAULT_CINE_FPS__;
            if (st.isPlaying) {
                clearInterval(st.playInterval);
                st.playInterval = setInterval(() => {
                    const len = (st.data.slices || []).length;
                    if (len === 0) return;
                    st.renderSlice((st.currentIndex + 1) % len);
                }, Math.round(1000 / st.fps));
            }
        };

        btnJumpPeak.onclick = () => {
            stopPlay(false);
            if (st.data.peakSliceIdx !== undefined) {
                st.renderSlice(st.data.peakSliceIdx);
                st.emitSliceChange(st.data.peakSliceIdx, true);
            }
        };

        btnZoomIn.onclick = () => {
            st.zoomLevel = Math.min(st.zoomLevel + 0.25, 4.0);
            updateTransform();
        };

        btnZoomOut.onclick = () => {
            st.zoomLevel = Math.max(st.zoomLevel - 0.25, 0.5);
            updateTransform();
        };

        btnPan.onclick = () => {
            st.isPanMode = !st.isPanMode;
            if (st.isPanMode) {
                st.isRulerMode = false;
                if (btnRuler) btnRuler.classList.remove("active");
                viewport.classList.remove("ruler-mode");
            }
            btnPan.classList.toggle("active", st.isPanMode);
            viewport.classList.toggle("pan-mode", st.isPanMode);
        };

        if (btnRuler) {
            btnRuler.onclick = () => {
                st.isRulerMode = !st.isRulerMode;
                if (st.isRulerMode) {
                    st.isPanMode = false;
                    btnPan.classList.remove("active");
                    viewport.classList.remove("pan-mode");
                }
                btnRuler.classList.toggle("active", st.isRulerMode);
                viewport.classList.toggle("ruler-mode", st.isRulerMode);
            };
        }

        btnReset.onclick = () => st.resetView();

        btnInvert.onclick = () => {
            if (!st.data.isGrayscale) return;
            st.isInverted = !st.isInverted;
            updateTransform();
        };

        btnToggleOv.onclick = () => {
            st.overlayEnabled = !st.overlayEnabled;
            st.renderSlice(st.currentIndex);
        };

        viewport.oncontextmenu = (e) => {
            if (st.rulerStart || st.rulerEnd) {
                e.preventDefault();
                st.rulerStart = null;
                st.rulerEnd = null;
                drawRuler();
            }
        };

        viewport.onmousedown = (e) => {
            if (e.button !== 0) return;
            if (st.isRulerMode) {
                const rect = viewport.getBoundingClientRect();
                st.isDrawingRuler = true;
                st.rulerStart = { x: e.clientX - rect.left, y: e.clientY - rect.top };
                st.rulerEnd = { x: e.clientX - rect.left, y: e.clientY - rect.top };
                drawRuler();
                return;
            }
            if (!st.isPanMode) return;
            st.isDragging = true;
            st.dragStartX = e.clientX - st.panX;
            st.dragStartY = e.clientY - st.panY;
            viewport.classList.add("panning");
        };

        parentElement.addEventListener("mousemove", (e) => {
            if (st.isDrawingRuler) {
                const rect = viewport.getBoundingClientRect();
                st.rulerEnd = { x: e.clientX - rect.left, y: e.clientY - rect.top };
                drawRuler();
                return;
            }
            if (!st.isDragging) return;
            st.panX = e.clientX - st.dragStartX;
            st.panY = e.clientY - st.dragStartY;
            updateTransform();
        });

        parentElement.addEventListener("mouseup", () => {
            if (st.isDrawingRuler) {
                st.isDrawingRuler = false;
            }
            if (st.isDragging) {
                st.isDragging = false;
                viewport.classList.remove("panning");
            }
        });

        viewport.onwheel = (e) => {
            e.preventDefault();
            stopPlay(false);
            if (e.deltaY > 0) {
                st.renderSlice(st.currentIndex + 1);
            } else {
                st.renderSlice(st.currentIndex - 1);
            }
            st.emitSliceChange(st.currentIndex, false);
        };

        const handleKey = (e) => {
            const tag = document.activeElement?.tagName?.toLowerCase();
            if (["input", "textarea", "select"].includes(tag) && document.activeElement !== slider) return;

            if (e.key === "ArrowRight") {
                e.preventDefault();
                stopPlay(false);
                st.renderSlice(st.currentIndex + 1);
                st.emitSliceChange(st.currentIndex, false);
            } else if (e.key === "ArrowLeft") {
                e.preventDefault();
                stopPlay(false);
                st.renderSlice(st.currentIndex - 1);
                st.emitSliceChange(st.currentIndex, false);
            } else if (e.key === " " || e.code === "Space") {
                e.preventDefault();
                st.togglePlay();
            } else if (e.key === "Home") {
                e.preventDefault();
                stopPlay(false);
                st.renderSlice(0);
                st.emitSliceChange(0, true);
            } else if (e.key === "End") {
                e.preventDefault();
                stopPlay(false);
                const last = Math.max(0, (st.data.slices || []).length - 1);
                st.renderSlice(last);
                st.emitSliceChange(last, true);
            } else if (e.key === "g" || e.key === "G") {
                e.preventDefault();
                btnToggleOv.click();
            } else if (e.key === "j" || e.key === "J") {
                e.preventDefault();
                btnJumpPeak.click();
            } else if (e.key === "n" || e.key === "N") {
                e.preventDefault();
                jumpNextPositive();
            } else if (e.key === "m" || e.key === "M") {
                e.preventDefault();
                if (btnRuler) btnRuler.click();
            } else if (e.key === "r" || e.key === "R") {
                e.preventDefault();
                st.resetView();
            } else if (e.key === "+" || e.key === "=") {
                e.preventDefault();
                btnZoomIn.click();
            } else if (e.key === "-" || e.key === "_") {
                e.preventDefault();
                btnZoomOut.click();
            }
        };

        wrapper.addEventListener("keydown", handleKey);
        if (!window._craniaGlobalKeyHandler) {
            window._craniaGlobalKeyHandler = handleKey;
            window.addEventListener("keydown", window._craniaGlobalKeyHandler);
        } else {
            window.removeEventListener("keydown", window._craniaGlobalKeyHandler);
            window._craniaGlobalKeyHandler = handleKey;
            window.addEventListener("keydown", window._craniaGlobalKeyHandler);
        }

        st.initialized = true;
    }

    renderSlice(st.currentIndex);
}
""".replace("__DEFAULT_CINE_FPS__", str(DEFAULT_CINE_FPS))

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
    sync_seq: int = 0,
    view_mode: str = "target",
    mode_display_label: str = "Target",
    layout_mode: str = "1x1",
    is_grayscale: bool = False,
    matrix_size: int = 224,
    lang: str = "id",
    loading_overlay_text: str = "Memuat overlay Grad-CAM untuk slice terpilih...",
    overlay_disclaimer_text: str = "",
    series_label: str = "Anonymous Head CT Series",
    modality_tag: str = "CT",
    window_label: str = "3-Win",
    fov: str = "250 mm",
    kvp: str = "120",
    ma: str = "200",
    thickness: str = "3.0 mm",
    raw_only: bool = False,
    theme_mode: str = "dark",
    key: str = "cine_viewer",
) -> Tuple[int, Optional[str]]:
    """Mount the client-side DICOM cine viewer component.

    Returns:
        (client_idx, client_nonce):
            - client_idx: slice index reported by the client (or current_idx if none)
            - client_nonce: unique nonce string emitted by the client event (or None)
    """
    comp_data = {
        "slices": slices_data,
        "overlays": overlays_dict,
        "currentIndex": current_idx,
        "peakSliceIdx": peak_idx,
        "threshold": threshold,
        "syncSeq": sync_seq,
        "viewMode": view_mode,
        "modeDisplayLabel": mode_display_label,
        "layoutMode": layout_mode,
        "isGrayscale": is_grayscale,
        "matrixSize": matrix_size,
        "lang": lang,
        "loadingOverlayText": loading_overlay_text,
        "overlayDisclaimerText": overlay_disclaimer_text,
        "seriesLabel": series_label,
        "modalityTag": modality_tag,
        "windowLabel": window_label,
        "fov": fov,
        "kvp": kvp,
        "ma": ma,
        "thickness": thickness,
        "rawOnly": raw_only,
        "themeMode": theme_mode,
    }

    result = _DICOM_CINE_COMPONENT(
        data=comp_data,
        key=key,
    )

    if result and hasattr(result, "clientEvent") and isinstance(result.clientEvent, dict):
        evt = result.clientEvent
        if "idx" in evt and evt.get("nonce") is not None:
            return int(evt["idx"]), str(evt["nonce"])
    return current_idx, None
