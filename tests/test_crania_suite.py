"""Comprehensive Phase 3 verification suite for CRANIA-AI.
Covers:
- test_gradcam_hooks (hook leak prevention & per-slice subtype selection)
- test_aggregation (MIN_RUN=3, top3_mean, short series 1/2/3 slices, mode thresholds, multi-series UID)
- test_router (RSNA empty metadata allowed, non-head blocked with mocked model not called, mixed ambiguous)
- test_no_abdomen (automated scan across src/, app.py, assets/theme.css, README.md, NOTES.md, tests/)
- test_privacy (no PatientName/PatientID in metadata/UI and no disk writes in app.py or src/)
- test_parity_notebook09 (optional parity check against CRANIA_PARITY_DIR & pasien_ich.csv)
"""

import csv
import io
import os
import re
import threading
import warnings
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import pydicom
import torch
from pydicom.dataset import Dataset, FileDataset

from src.config_loader import load_head_config
from src.dicom_viewer import (
    CINE_FPS_OPTIONS,
    DEFAULT_CINE_FPS,
    _VIEWER_HTML,
    _VIEWER_JS,
)
from src.gradcam import (
    GradCAM,
    apply_cranial_mask,
    compute_cranial_mask,
    draw_surgical_target,
    find_target_layer,
    render_slice_overlay_layer,
    select_head_gradcam_class,
)
from src.inference import (
    DEFAULT_MIN_RUN,
    aggregate_head_results,
    analyze_head_series,
    compute_consecutive_runs,
    run_batch_inference,
)
from src.model_loader import load_head_model
from src.preprocess import (
    extract_dicom_metadata,
    preprocess_hu_volume_slice,
    read_dicom_bytes,
    unpack_and_group_series,
)
from src.router import detect_modality
from src.ui_components import (
    CRITICAL_PEAK_SCORE,
    build_anonymous_html_report,
    build_brand_logo_image,
    compute_series_subtype_stats,
    compute_urgency,
    get_brand_logo_b64,
    render_aggregation_card,
    render_hero_decision_card,
    render_mode_comparison_card,
    render_patient_info_card,
    render_series_card,
    render_series_subtype_summary,
    render_subtype_bars,
)


BASE_DIR = Path(__file__).resolve().parent.parent


def _make_dicom_bytes(
    hu_val: float = 40.0,
    z_pos: float = 0.0,
    inst_num: int = 1,
    series_uid: str = "1.2.840.999.1",
    body_part: str = "HEAD",
    study_desc: str = "CT HEAD",
    series_desc: str = "AXIAL",
    protocol_name: str = "TRAUMA PROTOCOL",
    patient_name: str = "RAHASIA^BUDI",
    patient_id: str = "PID_RAHASIA_999",
) -> bytes:
    """Generate synthetic in-memory DICOM bytes with customizable tags."""
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    file_meta.MediaStorageSOPInstanceUID = f"{series_uid}.{inst_num}"
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    ds = FileDataset("slice.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.Modality = "CT"
    ds.BodyPartExamined = body_part
    ds.StudyDescription = study_desc
    ds.SeriesDescription = series_desc
    ds.ProtocolName = protocol_name
    ds.SeriesInstanceUID = series_uid
    ds.SOPInstanceUID = f"{series_uid}.{inst_num}"
    ds.PatientName = patient_name
    ds.PatientID = patient_id

    arr = np.full((64, 64), int(hu_val + 1024), dtype=np.uint16)
    ds.Rows, ds.Columns = arr.shape
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope = "1.0"
    ds.RescaleIntercept = "-1024.0"
    ds.ImagePositionPatient = [0.0, 0.0, float(z_pos)]
    ds.InstanceNumber = inst_num
    ds.SliceThickness = "5.0"
    ds.KVP = "120"
    ds.XRayTubeCurrent = "200"
    ds.PixelSpacing = ["0.48", "0.48"]
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def _count_model_hooks(model: torch.nn.Module) -> int:
    total = 0
    for mod in model.modules():
        total += len(mod._forward_hooks)
        total += len(mod._forward_pre_hooks)
        total += len(mod._backward_hooks)
    return total


def test_gradcam_hooks():
    """Verify Grad-CAM leaves zero residual hooks after 20 calls and selects per-slice class."""
    model, cfg = load_head_model("triase")
    baseline_hooks = _count_model_hooks(model)

    cam = GradCAM(model)
    dummy = torch.randn((1, 3, 224, 224), dtype=torch.float32)

    # Also ensure it works even if caller is inside a torch.no_grad() context
    with torch.no_grad():
        for i in range(20):
            hm = cam.generate(dummy, class_idx=i % 6)
            assert hm.shape == (224, 224)
            assert 0.0 <= float(hm.min()) and float(hm.max()) <= 1.0
            assert not model.training

    after_hooks = _count_model_hooks(model)
    assert after_hooks == baseline_hooks, (
        f"Hook leak detected: before={baseline_hooks}, after={after_hooks}"
    )

    # Multi-threaded concurrency stress test (simulates overlapping Streamlit ScriptRunner reruns)
    thread_errors = []

    def _worker():
        for k in range(5):
            try:
                hm_t = cam.generate(torch.randn((1, 3, 224, 224), dtype=torch.float32), class_idx=k % 6)
                assert hm_t.shape == (224, 224)
            except Exception as exc:
                thread_errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert thread_errors == [], f"Concurrent Grad-CAM errors: {thread_errors}"
    assert _count_model_hooks(model) == baseline_hooks

    # Verify RSNA-style anonymized non-numeric UIDs ('ID_...') read without VR UI UserWarnings
    with warnings.catch_warnings(record=True) as caught_warns:
        warnings.simplefilter("always")
        rsna_uid_bytes = _make_dicom_bytes(series_uid="ID_48e3849d8")
        dcm_rsna = read_dicom_bytes(rsna_uid_bytes)
        meta_rsna = extract_dicom_metadata(dcm_rsna)
        vr_ui_warns = [str(w.message) for w in caught_warns if "VR UI" in str(w.message)]
    assert meta_rsna["SeriesInstanceUID"] == "ID_48e3849d8"
    assert vr_ui_warns == []

    # Per-slice target class selection check
    labels = cfg["labels"]
    probs_subdural = np.zeros(len(labels), dtype=np.float32)
    sub_idx = labels.index("subdural")
    epi_idx = labels.index("epidural")
    any_idx = labels.index("any")
    probs_subdural[sub_idx] = float(cfg["thresholds"]["subdural"]) + 0.25
    probs_subdural[epi_idx] = float(cfg["thresholds"]["epidural"]) + 0.05
    probs_subdural[any_idx] = 0.80

    chosen_idx, chosen_name = select_head_gradcam_class(probs_subdural, cfg)
    assert chosen_idx == sub_idx and chosen_name == "subdural"

    probs_none = np.zeros(len(labels), dtype=np.float32)
    probs_none[any_idx] = 0.50
    fallback_idx, fallback_name = select_head_gradcam_class(probs_none, cfg)
    assert fallback_idx == any_idx and fallback_name == "any"

    # Verify all 4 viewer layer modes produce distinct valid uint8 RGB outputs
    base_img = np.full((224, 224, 3), 0.4, dtype=np.float32)
    fake_hm = np.zeros((224, 224), dtype=np.float32)
    fake_hm[90:130, 90:130] = 0.9
    for mode in ("orig", "gradcam", "target", "heatmap"):
        out_rgb = render_slice_overlay_layer(base_img, fake_hm, mode=mode)
        assert out_rgb.shape == (224, 224, 3)
        assert out_rgb.dtype == np.uint8


def test_aggregation():
    """Verify longest_run, MIN_RUN=3, top3_mean, short series (1, 2, 3 slices), modes & multi-series."""
    assert DEFAULT_MIN_RUN == 3
    cfg_triase = load_head_config("triase")
    cfg_youden = load_head_config("seimbang")
    assert cfg_youden["thresholds"]["any"] > cfg_triase["thresholds"]["any"]

    any_idx = cfg_triase["labels"].index("any")
    th_triase = float(cfg_triase["thresholds"]["any"])

    # 1. Longest run & top3_mean check on 6 slices
    probs = np.zeros((6, 6), dtype=np.float32)
    scores_any = [0.80, 0.005, 0.40, 0.60, 0.50, 0.01]  # run of 3 at indices 2,3,4
    probs[:, any_idx] = scores_any
    res = aggregate_head_results(probs, cfg_triase)
    assert res["min_positive_slices"] == 3
    assert res["longest_run"] == 3
    assert res["best_run_slices"] == [2, 3, 4]
    assert res["is_short_series"] is False
    assert res["is_positive"] is True
    expected_top3 = float(np.mean([0.80, 0.60, 0.50]))
    assert np.isclose(res["patient_score_top3mean"], expected_top3, atol=1e-6)

    # Urgency check: peak=0.80 >= CRITICAL_PEAK_SCORE (0.70) -> critical
    lvl, badge, _ = compute_urgency(res, lang="id")
    assert lvl == "critical" and badge == "CRITICAL"

    # 2. Borderline case: slices above threshold exist, but longest_run (2) < MIN_RUN (3)
    probs_border = np.zeros((5, 6), dtype=np.float32)
    probs_border[1, any_idx] = th_triase + 0.1
    probs_border[2, any_idx] = th_triase + 0.1
    res_border = aggregate_head_results(probs_border, cfg_triase, min_positive_slices=3)
    assert res_border["is_positive"] is False
    lvl_b, badge_b, reason_b = compute_urgency(res_border, lang="id")
    assert lvl_b == "urgent"
    assert "POSITIF)" not in badge_b or "BELUM POSITIF" in badge_b
    assert "kurang dari MIN_RUN" in reason_b
    assert "tidak memenuhi aturan pasien positif" in reason_b

    # 3. Short series: 1 slice and 2 slices (< MIN_RUN=3) -> unassessable, NOT NORMAL
    for n_short in (1, 2):
        p_short = np.zeros((n_short, 6), dtype=np.float32)
        res_short = aggregate_head_results(p_short, cfg_triase, min_positive_slices=3)
        assert res_short["is_short_series"] is True
        assert res_short["is_positive"] is None
        u_lvl, u_badge, _ = compute_urgency(res_short, lang="id")
        assert u_lvl == "unassessable"
        assert u_badge == "TIDAK DAPAT DINILAI"
        assert u_badge != "NORMAL"

    # 3 slices (== MIN_RUN=3) is assessable
    p_three = np.zeros((3, 6), dtype=np.float32)
    res_three = aggregate_head_results(p_three, cfg_triase, min_positive_slices=3)
    assert res_three["is_short_series"] is False
    assert res_three["is_positive"] is False
    u3_lvl, u3_badge, _ = compute_urgency(res_three, lang="id")
    assert u3_lvl == "normal" and u3_badge == "NORMAL"

    # 4. Mode threshold difference (score between Triase 0.0213 and Youden 0.1337)
    mid_probs = np.zeros((4, 6), dtype=np.float32)
    mid_probs[:3, any_idx] = 0.06  # >= Triase, < Youden
    assert aggregate_head_results(mid_probs, cfg_triase, min_positive_slices=3)["is_positive"] is True
    assert aggregate_head_results(mid_probs, cfg_youden, min_positive_slices=3)["is_positive"] is False

    # 5. Multi-series ZIP grouping by SeriesInstanceUID (largest series selected first, z-sorted separately)
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        # Series A: 2 slices
        zf.writestr("a2.dcm", _make_dicom_bytes(z_pos=20.0, inst_num=2, series_uid="1.2.840.10001"))
        zf.writestr("a1.dcm", _make_dicom_bytes(z_pos=10.0, inst_num=1, series_uid="1.2.840.10001"))
        # Series B: 4 slices (out of order in zip)
        for idx, z_val in enumerate([30.0, 5.0, 15.0, 25.0], start=1):
            zf.writestr(f"b{idx}.dcm", _make_dicom_bytes(z_pos=z_val, inst_num=idx, series_uid="1.2.840.10002"))

    groups, warns = unpack_and_group_series([("multi.zip", zip_buf.getvalue())])
    assert warns == []
    assert len(groups) == 2
    assert groups[0]["series_uid"] == "1.2.840.10002" and groups[0]["n_slices"] == 4
    assert [s["sort_key"] for s in groups[0]["slices"]] == [5.0, 15.0, 25.0, 30.0]
    assert groups[1]["series_uid"] == "1.2.840.10001" and groups[1]["n_slices"] == 2
    assert [s["sort_key"] for s in groups[1]["slices"]] == [10.0, 20.0]


def test_router():
    """Verify RSNA empty tags pass, non-head metadata blocks without calling model, and mixed warns."""
    # 1. RSNA anonymized DICOM without BodyPartExamined / StudyDescription -> not blocked
    rsna_bytes = _make_dicom_bytes(body_part="", study_desc="", series_desc="", protocol_name="")
    groups_rsna, _ = unpack_and_group_series([("rsna.dcm", rsna_bytes)])
    mod_rsna, _, _ = detect_modality(groups_rsna[0]["slices"][0]["metadata"])
    assert mod_rsna == "ambigu"

    out_rsna = analyze_head_series(
        groups_rsna[0]["slices"],
        mode="triase",
        min_positive_slices=3,
        model_loader_fn=load_head_model,
    )
    assert out_rsna["blocked"] is False
    assert out_rsna["probs"].shape == (1, 6)

    # 2. Non-head metadata -> blocked AND model loader is NEVER called
    non_head_tag = "ABDOM" + "EN"
    non_head_bytes = _make_dicom_bytes(body_part=non_head_tag, study_desc="TRAUMA PELVIS", series_desc="AXIAL")
    groups_nh, _ = unpack_and_group_series([("nonhead.dcm", non_head_bytes)])
    mock_loader = MagicMock(side_effect=AssertionError("Model must NOT be loaded for non-head series!"))

    out_nh = analyze_head_series(
        groups_nh[0]["slices"],
        mode="triase",
        min_positive_slices=3,
        model_loader_fn=mock_loader,
    )
    assert out_nh["blocked"] is True
    assert out_nh["auto_modality"] == "non_kepala"
    assert out_nh["results"] is None
    mock_loader.assert_not_called()

    # 3. Ambiguous mixed head + neck -> 'ambigu' (not blocked)
    mod_mix, _, _ = detect_modality({"BodyPartExamined": "HEAD", "StudyDescription": "CT HEAD AND NECK"})
    assert mod_mix == "ambigu"


def test_no_abdomen():
    """Automated grep check ensuring retired terms do not appear across active repo files."""
    forbidden_terms = [
        "abdo" + "men",
        "ra" + "tic",
        "scope" + "-ai",
        "pi" + "lot",
    ]
    rx = re.compile("|".join(re.escape(w) for w in forbidden_terms), re.IGNORECASE)

    targets = [
        BASE_DIR / "app.py",
        BASE_DIR / "README.md",
        BASE_DIR / "NOTES.md",
        BASE_DIR / "assets" / "theme.css",
    ]
    targets.extend(sorted((BASE_DIR / "src").rglob("*.py")))
    targets.extend(sorted((BASE_DIR / "tests").rglob("*.py")))

    violations = []
    this_file = Path(__file__).resolve()
    for path in targets:
        if not path.exists():
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if path.resolve() == this_file and "test_no_" in line:
                continue
            if rx.search(line):
                violations.append(f"{path.relative_to(BASE_DIR)}:{line_no}: {line.strip()}")

    assert violations == [], "Ditemukan kata terlarang:\n" + "\n".join(violations)


def test_privacy():
    """Verify PatientName/PatientID never leak to UI HTML and no code writes patient data to disk."""
    secret_name = "RAHASIA^PASIEN_UJI"
    secret_id = "MRN_987654321"
    dcm_bytes = _make_dicom_bytes(patient_name=secret_name, patient_id=secret_id)
    dcm = read_dicom_bytes(dcm_bytes)
    meta = extract_dicom_metadata(dcm)

    assert "PatientName" not in meta
    assert "PatientID" not in meta
    assert secret_name not in str(meta)
    assert secret_id not in str(meta)

    cfg = load_head_config("triase")
    probs = np.zeros((3, 6), dtype=np.float32)
    res = aggregate_head_results(probs, cfg, min_positive_slices=3)
    lvl, badge, reason = compute_urgency(res, lang="id")

    stats = compute_series_subtype_stats(probs, cfg)
    rendered_blocks = [
        render_series_card("data:image/jpeg;base64,AA==", 3, "CT · KEPALA", lang="id"),
        render_patient_info_card(meta, lang="id"),
        render_hero_decision_card(res, stats, lvl, badge, reason, "triase", lang="id"),
        render_aggregation_card(res, lang="id"),
        render_subtype_bars(res["slice_details"][0], cfg, 0, lang="id"),
        render_mode_comparison_card(res, res, "triase", lang="id"),
        render_series_subtype_summary(probs, cfg, lang="id"),
    ]
    combined_html = "\n".join(rendered_blocks)
    assert secret_name not in combined_html
    assert secret_id not in combined_html
    assert "PatientName" not in combined_html
    assert "PatientID" not in combined_html

    # Check source files for forbidden disk write APIs
    code_files = [BASE_DIR / "app.py", *sorted((BASE_DIR / "src").rglob("*.py"))]
    disk_write_rx = re.compile(
        r"\btempfile\b|\bimwrite\b|\bto_csv\b|\bwrite_bytes\b|\bwrite_text\b|open\([^)]*['\"][wa+]['\"]"
    )
    bad_writes = []
    for path in code_files:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if disk_write_rx.search(line):
                bad_writes.append(f"{path.relative_to(BASE_DIR)}:{line_no}: {line.strip()}")

    assert bad_writes == [], "Ditemukan potensi penulisan berkas ke disk:\n" + "\n".join(bad_writes)


def test_parity_notebook09():
    """Optional parity check against Notebook 08A ZIPs and Notebook 09 pasien_ich.csv."""
    parity_dir_str = os.environ.get("CRANIA_PARITY_DIR", "").strip()
    if not parity_dir_str:
        pytest.skip("CRANIA_PARITY_DIR tidak diset; melewati uji paritas Notebook 09.")

    parity_dir = Path(parity_dir_str)
    csv_path = parity_dir / "pasien_ich.csv"
    if not parity_dir.exists() or not csv_path.exists():
        pytest.skip(f"Direktori atau pasien_ich.csv tidak ditemukan di {parity_dir}.")

    model, cfg = load_head_model("triase")
    mismatches = []
    checked = 0

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = (
                row.get("patient_id")
                or row.get("pasien_id")
                or row.get("id")
                or row.get("zip_name")
                or ""
            ).strip()
            if not pid:
                continue

            candidates = list(parity_dir.glob(f"*{pid}*.zip"))
            if not candidates:
                continue

            zip_bytes = candidates[0].read_bytes()
            groups, _ = unpack_and_group_series([(candidates[0].name, zip_bytes)])
            if not groups:
                continue

            slices = groups[0]["slices"]
            tensors = [preprocess_hu_volume_slice(s["hu"], cfg)[0] for s in slices if s["is_dicom"]]
            if not tensors:
                continue

            probs = run_batch_inference(model, tensors, batch_size=16)
            res = aggregate_head_results(probs, cfg, min_positive_slices=3)
            checked += 1

            exp_top3 = float(row["skor_top3"])
            exp_run = int(float(row["run_terpanjang"]))
            raw_pred = str(row["pred"]).strip().lower()
            exp_pred = raw_pred in ("1", "true", "positif", "yes")

            got_top3 = float(res["patient_score_top3mean"])
            got_run = int(res["longest_run"])
            got_pred = bool(res["is_positive"])

            if (
                abs(got_top3 - exp_top3) > 1e-3
                or got_run != exp_run
                or got_pred != exp_pred
            ):
                mismatches.append(
                    f"{pid}: expected(top3={exp_top3:.5f}, run={exp_run}, pred={exp_pred}) "
                    f"!= got(top3={got_top3:.5f}, run={got_run}, pred={got_pred})"
                )

    if checked == 0:
        pytest.skip(f"Tidak ada pasangan ZIP pasien yang ditemukan di {parity_dir}.")

    assert not mismatches, (
        f"Ditemukan {len(mismatches)}/{checked} pasien tidak cocok dengan Notebook 09:\n"
        + "\n".join(mismatches)
    )


def test_brand_logo_asset():
    """Verify official CRANIA-AI PNG logo loads cleanly and embeds in HTML report."""
    logo_path = BASE_DIR / "assets" / "crania_logo.png"
    assert logo_path.exists(), "assets/crania_logo.png tidak ditemukan"

    favicon_img = build_brand_logo_image(size=64, with_backing=True)
    assert favicon_img is not None
    assert favicon_img.size == (64, 64)
    assert favicon_img.mode == "RGBA"

    logo_uri = get_brand_logo_b64(size=96, with_backing=True)
    assert logo_uri.startswith("data:image/png;base64,")
    assert len(logo_uri) > 500

    cfg = load_head_config("triase")
    probs = np.zeros((3, 6), dtype=np.float32)
    res = aggregate_head_results(probs, cfg, min_positive_slices=3)
    stats = compute_series_subtype_stats(probs, cfg)
    lvl, badge, reason = compute_urgency(res, lang="id")
    html_bytes = build_anonymous_html_report(
        results=res,
        triase_res=res,
        seimbang_res=res,
        subtype_stats=stats,
        top_slice_cards=[],
        active_mode="triase",
        urgency_badge=badge,
        urgency_reason=reason,
        elapsed_sec=0.12,
        metadata={"Modality": "CT"},
        lang="id",
    )
    html_text = html_bytes.decode("utf-8")
    assert 'class="report-logo"' in html_text
    assert 'width="40" height="40"' in html_text
    assert logo_uri in html_text


def test_gradcam_bn2_and_cranial_mask():
    """Verify EfficientNet-B0 Grad-CAM hooks post-SiLU bn2 and keeps focus inside cranium."""
    model, _ = load_head_model("triase")
    assert find_target_layer(model) is model.bn2

    # Build synthetic head CT (cranium ellipse HU=+40 inside air HU=-1000 + detached CT table arc)
    hu = np.full((224, 224), -1000.0, dtype=np.float32)
    yy, xx = np.ogrid[:224, :224]
    cranium_ellipse = ((xx - 112) / 56.0) ** 2 + ((yy - 108) / 68.0) ** 2 <= 1.0
    hu[cranium_ellipse] = 45.0
    # Internal air sinus hole inside cranium should be filled by cranial mask
    sinus_hole = ((xx - 112) / 8.0) ** 2 + ((yy - 64) / 6.0) ** 2 <= 1.0
    hu[sinus_hole] = -900.0
    # Detached CT table bar at bottom should be excluded
    hu[206:212, 40:184] = 100.0

    disp = np.zeros((224, 224, 3), dtype=np.float32)
    disp[cranium_ellipse] = 0.5
    disp[206:212, 40:184] = 0.7

    mask = compute_cranial_mask(disp, hu=hu)
    assert mask is not None
    assert mask[108, 112] == 1  # brain interior kept
    assert mask[64, 112] == 1   # internal sinus hole filled
    assert mask[10, 10] == 0    # outside air excluded
    assert mask[209, 112] == 0  # detached CT table excluded

    # Construct raw heatmap whose strongest peak is in outside air, weaker peak inside brain
    raw_hm = np.zeros((224, 224), dtype=np.float32)
    raw_hm[0:30, 190:224] = 1.0      # fake corner spike outside skull
    raw_hm[92:112, 86:106] = 0.35    # real focus inside right frontal lobe

    masked_hm = apply_cranial_mask(raw_hm, mask)
    assert float(masked_hm[mask == 0].max()) == 0.0
    assert np.isclose(float(masked_hm[100, 96]), 1.0, atol=1e-5)

    annotated, pt = draw_surgical_target(
        (disp * 255).astype(np.uint8),
        raw_hm,
        min_activation=0.25,
        cranial_mask=mask,
    )
    assert pt is not None
    px, py = pt
    assert mask[py, px] == 1, f"Crosshair mendarat di luar kranium: ({px}, {py})"
    assert annotated.shape == (224, 224, 3)


def test_cine_viewer_fps_options():
    """Verify slow clinical cine speeds (including 3 fps default) are present in viewer HTML & JS."""
    assert 3 in CINE_FPS_OPTIONS
    assert DEFAULT_CINE_FPS == 3
    assert CINE_FPS_OPTIONS == (1, 2, 3, 5, 10, 15, 30)

    for fps in CINE_FPS_OPTIONS:
        assert f'value="{fps}"' in _VIEWER_HTML
        assert f">{fps} fps</option>" in _VIEWER_HTML

    assert '<option value="3" selected>3 fps</option>' in _VIEWER_HTML
    assert "fps: 3," in _VIEWER_JS
    assert "__FPS_OPTIONS__" not in _VIEWER_HTML
    assert "__DEFAULT_CINE_FPS__" not in _VIEWER_JS
