"""Client-side DICOM-style Cine Viewport Component using Streamlit Custom Components v2 (CCv2).
Provides smooth client-side slice navigation, keyboard shortcuts, play/pause cine animation,
zoom, pan, grayscale invert, strict below-threshold visual gating, and reliable 2-way slice sync
via monotonic client nonces and Python sync sequence counters.
"""

from typing import Any, Dict, List, Optional, Tuple
import streamlit.components.v2 as ccv2

_VIEWER_HTML = """
<div id="crania-cine-wrapper" class="cine-container" tabindex="0">
    <div id="crania-toolbar" class="cine-toolbar">
        <div class="cine-btn-group">
            <button id="btn-zoom-in" class="cine-btn" title="Perbesar (+)">+</button>
            <button id="btn-zoom-out" class="cine-btn" title="Perkecil (-)">−</button>
            <button id="btn-pan" class="cine-btn" title="Mode Geser / Pan (Drag)">✋</button>
            <button id="btn-reset" class="cine-btn" title="Reset Tampilan (R)">↺</button>
            <button id="btn-invert" class="cine-btn" title="Inversi Grayscale (aktif pada mode Grayscale)">◑</button>
            <button id="btn-toggle-ov" class="cine-btn active" title="Toggle Overlay (G)">G</button>
        </div>
        <div class="cine-layout-group">
            <span id="label-mode-badge" style="font-size:0.73rem; color:#8a99a4;"></span>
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
        <button id="btn-play" class="cine-bar-btn" title="Putar / Jeda Cine (Spasi)">▶</button>
        <select id="select-fps" class="cine-select" title="Kecepatan Cine">
            <option value="5">5 fps</option>
            <option value="10" selected>10 fps</option>
            <option value="15">15 fps</option>
            <option value="30">30 fps</option>
        </select>
        <input type="range" id="cine-slider" class="cine-slider" min="0" max="0" value="0" />
        <span id="cine-counter" class="cine-counter">Slice 1 / 1</span>
        <button id="btn-jump-peak" class="cine-bar-btn peak-btn" title="Lompat ke Slice Skor Tertinggi (J)">🎯 Puncak</button>
    </div>

    <!-- Live Client Status / Gating Line -->
    <div id="cine-live-note" class="cine-live-note"></div>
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
    outline: none;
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

.cine-btn:hover:not(:disabled) {
    border-color: #2dd4bf;
    color: #2dd4bf;
}

.cine-btn:disabled {
    opacity: 0.38;
    cursor: not-allowed;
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
    background: rgba(11, 17, 21, 0.78);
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

.cine-live-note {
    background: #0e151a;
    color: #8a99a4;
    font-size: 0.73rem;
    text-align: center;
    padding: 4px 10px;
    border-top: 1px solid #182229;
    min-height: 24px;
}

.cine-live-note:empty {
    display: none;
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
            fps: 10,
            zoomLevel: 1.0,
            panX: 0,
            panY: 0,
            isPanMode: false,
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
    const liveNote = parentElement.querySelector("#cine-live-note");
    const modeBadge = parentElement.querySelector("#label-mode-badge");

    const vpTL = parentElement.querySelector("#vp-tl");
    const vpTR = parentElement.querySelector("#vp-tr");
    const vpBL = parentElement.querySelector("#vp-bl");
    const vpBR = parentElement.querySelector("#vp-br");

    const btnZoomIn = parentElement.querySelector("#btn-zoom-in");
    const btnZoomOut = parentElement.querySelector("#btn-zoom-out");
    const btnPan = parentElement.querySelector("#btn-pan");
    const btnReset = parentElement.querySelector("#btn-reset");
    const btnInvert = parentElement.querySelector("#btn-invert");
    const btnToggleOv = parentElement.querySelector("#btn-toggle-ov");

    slider.max = totalSlices - 1;
    btnInvert.disabled = !data.isGrayscale;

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

    function formatNum(num, decimals, lang) {
        const s = Number(num).toFixed(decimals);
        return lang === "id" ? s.replace(".", ",") : s;
    }

    function updateTransform() {
        canvasBox.style.transform = `translate(${st.panX}px, ${st.panY}px) scale(${st.zoomLevel})`;
        imgMain.classList.toggle("invert", st.isInverted && !!st.data.isGrayscale);
        imgOrig.classList.toggle("invert", st.isInverted && !!st.data.isGrayscale);
        btnToggleOv.classList.toggle("active", st.overlayEnabled);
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
        let noteText = "";
        if (rawOnly || viewMode === "orig" || !st.overlayEnabled) {
            imgMain.src = sliceItem.baseUri || "";
        } else if (!isPos) {
            imgMain.src = sliceItem.baseUri || "";
            if (lang === "id") {
                noteText = `Skor model slice (${formatNum(sliceScore, 4, lang)}) di bawah ambang (${formatNum(thresh, 4, lang)}) — heatmap dan target tidak ditampilkan pada slice di bawah ambang.`;
            } else {
                noteText = `Slice model score (${formatNum(sliceScore, 4, lang)}) is below threshold (${formatNum(thresh, 4, lang)}) — heatmap and target hidden on below-threshold slice.`;
            }
        } else if (hasOverlay && ovUri) {
            imgMain.src = ovUri;
        } else {
            imgMain.src = sliceItem.baseUri || "";
            noteText = curData.loadingOverlayText || "Memuat overlay slice...";
        }

        if (layoutMode === "1x2" && !rawOnly) {
            paneOrig.classList.remove("hidden");
            imgOrig.src = sliceItem.baseUri || "";
            // In 1x2 mode, right pane shows gated overlay even if toolbar is set to 'orig'
            if (st.overlayEnabled && isPos && hasOverlay && ovUri) {
                imgMain.src = ovUri;
            }
        } else {
            paneOrig.classList.add("hidden");
        }

        liveNote.textContent = noteText;
        modeBadge.textContent = rawOnly ? "" : `${curData.modeDisplayLabel || ""} · ${layoutMode}`;

        // 4-Corner Overlays
        vpTL.innerHTML = `<strong>${curData.seriesLabel || "Head CT"}</strong><br><span style="color:#8a99a4;">Slice #${idx + 1} / ${nTotal}</span>`;
        vpTR.innerHTML = `<span style="color:#2dd4bf;font-weight:600;">${curData.modalityTag || "CT"}</span><br><span style="color:#8a99a4;">${curData.thickness || "N/A"}</span>`;
        vpBL.innerHTML = `FOV: ${curData.fov || "250 mm"}<br>kVp: ${curData.kvp || "N/A"} · mA: ${curData.ma || "N/A"}`;

        if (rawOnly) {
            vpBR.innerHTML = `Win: ${curData.windowLabel || "Raw"}<br><span style="color:#8a99a4;">RAW VIEW ONLY</span>`;
            btnJumpPeak.style.display = "none";
            btnToggleOv.style.display = "none";
        } else {
            const cmpSym = isPos ? "≥" : "<";
            const scoreColor = isPos ? "#ef4444" : "#22c55e";
            const statusWord = isPos ? "≥ AMBANG" : "< AMBANG";
            const chipLabel = lang === "id"
                ? `skor any = ${formatNum(sliceScore, 4, "id")} ${cmpSym} ambang (${formatNum(thresh, 4, "id")})`
                : `any score = ${formatNum(sliceScore, 4, "en")} ${cmpSym} threshold (${formatNum(thresh, 4, "en")})`;
            const statusSuffix = lang === "id" ? statusWord : (isPos ? "ABOVE THRESH" : "BELOW THRESH");
            vpBR.innerHTML = `<span style="color:${scoreColor};font-weight:700;">${chipLabel} [${statusSuffix}]</span><br>${curData.windowLabel || "3-Win"} · ${curData.matrixSize || 224}×${curData.matrixSize || 224}`;
            btnJumpPeak.style.display = "";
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
        updateTransform();
    }

    function stopPlay(shouldEmit = true) {
        if (st.isPlaying) {
            st.isPlaying = false;
            btnPlay.textContent = "▶";
            btnPlay.style.color = "#d7e0e5";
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
            btnPlay.style.color = "#2dd4bf";
            st.playInterval = setInterval(() => {
                const len = (st.data.slices || []).length;
                if (len === 0) return;
                renderSlice((st.currentIndex + 1) % len);
            }, 1000 / st.fps);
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

        btnPlay.onclick = () => st.togglePlay();

        selectFps.onchange = (e) => {
            st.fps = parseInt(e.target.value, 10) || 10;
            if (st.isPlaying) {
                clearInterval(st.playInterval);
                st.playInterval = setInterval(() => {
                    const len = (st.data.slices || []).length;
                    if (len === 0) return;
                    st.renderSlice((st.currentIndex + 1) % len);
                }, 1000 / st.fps);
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
            btnPan.classList.toggle("active", st.isPanMode);
            viewport.classList.toggle("pan-mode", st.isPanMode);
        };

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

        viewport.onmousedown = (e) => {
            if (!st.isPanMode) return;
            st.isDragging = true;
            st.dragStartX = e.clientX - st.panX;
            st.dragStartY = e.clientY - st.panY;
            viewport.classList.add("panning");
        };

        parentElement.addEventListener("mousemove", (e) => {
            if (!st.isDragging) return;
            st.panX = e.clientX - st.dragStartX;
            st.panY = e.clientY - st.dragStartY;
            updateTransform();
        });

        parentElement.addEventListener("mouseup", () => {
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

        const wrapper = parentElement.querySelector("#crania-cine-wrapper");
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
    sync_seq: int = 0,
    view_mode: str = "target",
    mode_display_label: str = "Target",
    layout_mode: str = "1x1",
    is_grayscale: bool = False,
    matrix_size: int = 224,
    lang: str = "id",
    loading_overlay_text: str = "Memuat overlay Grad-CAM untuk slice terpilih...",
    series_label: str = "Anonymous Head CT Series",
    modality_tag: str = "CT",
    window_label: str = "3-Win",
    fov: str = "250 mm",
    kvp: str = "120",
    ma: str = "200",
    thickness: str = "3.0 mm",
    raw_only: bool = False,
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

    if result and hasattr(result, "clientEvent") and isinstance(result.clientEvent, dict):
        evt = result.clientEvent
        if "idx" in evt and evt.get("nonce") is not None:
            return int(evt["idx"]), str(evt["nonce"])
    return current_idx, None
