# Catatan Teknis & Audit Kesesuaian (NOTES.md)
Proyek: **CRANIA-AI** — *Cranial Radiological Analysis for Neuro-hemorrhage Identification using AI* (CT Kepala ICH)

---

## 1. Spesifikasi Model & Pipeline Training CT Kepala (RSNA ICH)
- **File config**: `model/kepala/config.json` (Triase) dan `model/kepala/config_youden.json` (Seimbang)
- **File checkpoint**: `model/kepala/best.pt` (~15,6 MB, dimuat pada CPU dengan `strict=True`)
- **Arsitektur**: `efficientnet_b0` (`timm`, `in_chans=3`, `num_classes=6`)
- **Urutan Label**: `epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`, `any` (indeks terakhir).
- **Urutan Preprocessing Tensor (`preprocess_hu_volume_slice`)**:
  1. Konversi HU (`px * slope + intercept` + koreksi 12-bit unsigned RSNA).
  2. Windowing 3-kanal: `brain (40, 80)`, `subdural (80, 200)`, `bone (600, 2800)` ke `[0, 1]`.
  3. Kuantisasi `(x * 255).astype(uint8)` → `cv2.resize` `224×224` dengan `cv2.INTER_AREA` → `/ 255.0`.
  4. Normalisasi ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
  *(Jalur `display_rgb` dipisahkan dari `tensor_chw`.)*

---

## 2. Aturan Evaluasi Tingkat Pasien & Gating
1. **Keputusan Pasien (`MIN_RUN = 3`)**: Positif bila panjang deret berurutan terpanjang (`longest_run`) slice dengan `skor_any >= ambang_any` minimal `3` slice.
2. **Skor AUC Pasien (`patient_score_top3mean`)**: Rata-rata dari 3 skor model `any` tertinggi pada seri.
3. **Seri Pendek (`n_slices < MIN_RUN`)**: Keputusan tingkat pasien tidak diterbitkan (`TIDAK DAPAT DINILAI`), kartu agregasi disembunyikan, hanya skor per slice yang ditampilkan.
4. **Heuristik Urgensi (`CRITICAL_PEAK_SCORE = 0.70`)**: Heuristik tampilan semata (belum divalidasi klinis).
5. **Manajemen Hook & Lokalisasi Grad-CAM**: Forward hook pada `bn2` (pasca-BatchNorm + pasca-SiLU tepat sebelum `global_pool`) dilepas di blok `finally` pada setiap pemanggilan `generate()` agar tidak menumpuk pada model yang di-cache `@st.cache_resource`, dan visualisasi heatmap dibatasi pada kontur kranium (`compute_cranial_mask`) agar fokus tidak bocor ke area udara luar.
6. **Kecepatan Pemutaran Cine Viewer**: Dropdown kecepatan cine di `src/dicom_viewer.py` menyediakan opsi `1, 2, 3, 5, 10, 15, 30 fps` dengan default `3 fps` agar dokter dapat meninjau pergeseran antar-slice CT kepala secara lebih lambat dan teliti.
