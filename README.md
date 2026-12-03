# CRANIA-AI — Triase Pendarahan CT Kepala

**CRANIA-AI** (*Cranial Radiological Analysis for Neuro-hemorrhage Identification using AI*) adalah prototipe dashboard berbasis Streamlit untuk triase cepat dan lokalisasi spasial pendarahan intrakranial (*Intracranial Hemorrhage* / ICH) pada pemindaian CT kepala.

![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU%20Only-orange?style=flat-square)

---

## Kapabilitas Model (CT Kepala — RSNA ICH Multi-label)

Dashboard ini menjalankan model Convolutional Neural Network (`efficientnet_b0` via `timm`) di CPU:
- **6 target luaran:** `epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`, dan `any`.
- **Windowing HU 3-channel:** Brain `(40, 80)`, Subdural `(80, 200)`, Bone `(600, 2800)`.
- **Mode Ambang Ganda:** **Triase** (Sensitivitas Tinggi, `model/kepala/config.json`) dan **Seimbang** (Youden J Index, `model/kepala/config_youden.json`).
- **Router Otomatis (Khusus Kepala):** Seri dengan metadata anatomi jelas non-kepala tidak dijalankan ke model AI (hanya menampilkan citra mentah), sedangkan metadata kosong/ambigu (umum pada DICOM RSNA anonim) tetap dapat dianalisis dengan peringatan netral.

---

## Panduan Instalasi & Menjalankan

### 1. Buat Virtual Environment
```bash
python -m venv .venv
```

### 2. Aktifkan Virtual Environment
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 4. Menjalankan Dashboard
```bash
streamlit run app.py
```

### 5. Menjalankan Pengujian Otomatis
```bash
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## Arsitektur Antarmuka (Workstation DICOM Modern)

1. **Top Bar:** Brand **CRANIA-AI — Triase Pendarahan CT Kepala**, toggle bahasa **ID | EN**, popover pintasan keyboard, dan popover pengaturan mode ambang serta `MIN_RUN`.
2. **Tata Letak 3 Zona:**
   - **Panel Kiri:** Unggah berkas in-memory (`.dcm`, `.dicom`, `.zip`, `.png`, `.jpg`, `.jpeg`), daftar seri dengan thumbnail, metadata pasien ter-deidentifikasi (tanpa `PatientName`/`PatientID`), dan peringatan router.
   - **Zona Tengah (Viewport & Cine):** Viewer DICOM sisi klien dengan overlay telemetri 4 sudut, kontrol mode overlay (*Grad-CAM*, *Target*, *Citra Asli*, *Heatmap Saja*), tata letak 1×1 dan 1×2 tersinkronisasi, serta bilah cine interaktif (play/pause, fps, slider, zoom, pan, invert, lompat ke puncak).
   - **Panel Kanan:** Kartu tingkat urgensi (*NORMAL / URGENT / CRITICAL*), kartu agregasi tingkat pasien, grafik bar 6 subtipe perdarahan pada slice terpilih, dan 3 thumbnail slice teratas.
3. **Bawah:** Grafik profil interaktif per slice (Plotly) dengan garis ambang dan sorotan deret positif.
4. **Lisensi Ikon & Aset:**
   - Ikon antarmuka menggunakan **Google Material Symbols** dan **Lucide Icons** di bawah lisensi [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

---

## Privasi Data & Sangkalan Klinis
- **Pemrosesan murni dalam memori (`io.BytesIO`):** Berkas pasien tidak pernah disimpan ke disk.
- **De-identifikasi:** `PatientName` dan `PatientID` disaring dan tidak pernah ditampilkan.
- **Sangkalan:** Prototipe edukasi, bukan perangkat medis. Hasil hanya pendukung; keputusan klinis tetap pada dokter. Jangan unggah data pasien nyata.
