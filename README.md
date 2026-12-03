# SCOPE-AI // Surgical Trauma HUD Dashboard

Dashboard sistem pendukung keputusan bedah trauma (*Surgical Trauma Decision Support Console*) berbasis Streamlit untuk triase cepat dan lokalisasi spasial lesi pendarahan dari pemindaian CT Scan.

![SCOPE-AI Status](https://img.shields.io/badge/Status-Clinical%20Research%20Pilot-00e5ff?style=flat-square)
![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU%20Only-orange?style=flat-square)

---

## 🎯 Kapabilitas Model

Dashboard ini mengintegrasikan dua model Convolutional Neural Network (EfficientNet-B0 via `timm`) yang telah dilatih secara khusus:
1. **CT Kepala (RSNA ICH Multi-label)**:
   - 6 target luaran: `epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`, dan `any`.
   - Windowing HU 3-channel: Brain (40, 80), Subdural (80, 200), Bone (600, 2800).
   - Mode Ambang Ganda: **Triase** (Sensitivitas Tinggi) dan **Seimbang** (Youden J Index).
   - Aturan agregasi pasien terkonfigurasi (minimal $N$ slice positif).
2. **CT Abdomen (RATIC Ekstravasasi Trauma)**:
   - Deteksi ekstravasasi aktif media kontras dari trauma tumpul abdomen (1 keluaran).
   - Windowing HU 3-channel: Soft Tissue (40, 400), Organ Kontras (80, 200), Terang (300, 1500).
   - Ambang pasien berbasis rata-rata 3 slice tertinggi (`top3mean`).
   - *Catatan: Model pilot RATIC v2b dengan performa terbatas untuk demonstrasi riset.*

---

## 🚀 Panduan Instalasi & Menjalankan

### 1. Buat Virtual Environment
```bash
python -m venv .venv
```

### 2. Aktifkan Virtual Environment
- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS**:
  ```bash
  source .venv/bin/activate
  ```

### 3. Instalasi Dependensi
Gunakan PyTorch versi CPU untuk efisiensi komputasi:
```bash
pip install -r requirements.txt
```

### 4. Menjalankan Dashboard
```bash
streamlit run app.py
```

---

## 🎨 Arsitektur Antarmuka (DICOM Workstation Modern)

Dashboard didesain ulang mengadopsi prinsip tata letak penampil DICOM modern:
1. **Top Bar**: Penanda status SCOPE-AI, tab modalitas tersinkronisasi CT Kepala (ICH) & CT Abdomen (RATIC), toggle bahasa ID | EN, popover pintasan keyboard, dan popover pengaturan klinis.
2. **3-Zone Layout**:
   - **Panel Kiri**: Unggah berkas in-memory, daftar seri dengan thumbnail, metadata pasien anonim (tanpa PatientName/PatientID), dan saran router modalitas.
   - **Zona Tengah (Viewport & Cine)**: Viewer DICOM dengan overlay telemetri 4 sudut, kontrol segmented (Grad-CAM, Target, Citra Asli, Heatmap), tata letak 1×1 dan 1×2 tersinkronisasi, serta bilah cine interaktif (play/pause, fps, slider slice, zoom, pan, invert, dan lompat ke slice tertinggi).
   - **Panel Kanan**: Kartu badge urgensi (Normal / Urgent / Critical), kartu agregasi tingkat pasien, 3 thumbnail slice teratas, dan diagram distribusi 6 subtipe perdarahan (kepala).
3. **Bawah**: Grafik profil probabilitas interaktif per slice (Plotly) dengan garis ambang batas dan sorotan deret positif $\ge \text{MIN\_RUN}$.
4. **Lisensi Ikon & Aset**:
   - Ikon UI menggunakan **Google Material Symbols** dan **Lucide Icons** di bawah lisensi [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

---

## 🔒 Privasi Data & Batasan Klinis
- **Pemrosesan murni dalam memori (`io.BytesIO`)**: Berkas pasien tidak pernah disimpan ke disk.
- **De-identifikasi**: Data identitas pasien (PatientName, PatientID) disaring dan tidak ditampilkan.
- **Bukan Perangkat Medis**: Alat penelitian/edukasi untuk demonstrasi lokalisasi AI. Keputusan klinis tetap berada pada dokter penanggung jawab.
streamlit run app.py
```

### 5. Menjalankan Automated Unit Tests
```bash
pytest tests/test_pipeline.py -v
```

---

## 🔒 Privasi & Keamanan Data Pasien
- Sesuai standar kepatuhan privasi medis, berkas DICOM diproses murni di dalam memori (`io.BytesIO`) tanpa disimpan ke media penyimpanan lokal (disk).
- Seluruh metadata identitas personal (`PatientName`, `PatientID`) difilter secara ketat dan tidak pernah ditampilkan di antarmuka pengguna.
- Penamaan hasil negatif menggunakan terminologi objektif (*"Tidak terdeteksi perdarahan"* / *"Tidak terdeteksi ekstravasasi aktif"*), tanpa pernah melabeli pasien sebagai *"sehat"* atau *"normal"*.

---

## ⚠️ Pernyataan Sangkalan Klinis
Aplikasi ini ditujukan murni untuk kepentingan penelitian dan edukasi kedokteran/teknik biomedis. Sistem ini **bukan** merupakan alat diagnosis medis mandiri. Keputusan intervensi bedah dan perawatan pasien sepenuhnya menjadi tanggung jawab dokter spesialis penanggung jawab pasien.
