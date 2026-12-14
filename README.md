# CRANIA-AI — Triase Pendarahan CT Kepala

**CRANIA-AI** (*Cranial Radiological Analysis for Neuro-hemorrhage Identification using AI*) adalah prototipe dashboard edukasi berbasis Streamlit untuk triase dan lokalisasi spasial pendarahan intrakranial (*Intracranial Hemorrhage* / ICH) pada pemindaian CT kepala.

![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU%20Only-orange?style=flat-square)

---

## Kapabilitas Model & Pipeline Evaluasi (CT Kepala — RSNA ICH)

Dashboard ini diselaraskan dengan pipeline training dan evaluasi kami menggunakan `efficientnet_b0` (`timm`) di CPU:
- **6 target luaran (urutan dari config):** `epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`, dan `any` (indeks terakhir).
- **Konversi DICOM → HU:** `px * slope + intercept` dengan koreksi *12-bit unsigned wrap-around* RSNA (`BitsStored == 12`, `PixelRepresentation == 0`, `intercept > -100`).
- **Pra-pemrosesan 3-Window (`224×224`):**
  1. Stack 3 kanal HU: `brain (40, 80)`, `subdural (80, 200)`, `bone (600, 2800)` dalam rentang `[0, 1]`.
  2. Kuantisasi `(x * 255).astype(uint8)` → `cv2.resize(..., (224, 224), interpolation=cv2.INTER_AREA)` → `/ 255.0`.
  3. Normalisasi ImageNet (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`) → tensor `(3, 224, 224)`.
  *(Jalur tampilan `display_rgb` dipisahkan dari tensor model.)*
- **Mode Ambang Deteksi (dibaca dinamis dari JSON):**
  - **Triase (Sensitivitas Tinggi):** `model/kepala/config.json` (`any ≈ 0.02133`).
  - **Seimbang (Youden J Index):** `model/kepala/config_youden.json` (`any ≈ 0.13367`).
- **Agregasi Tingkat Pasien:**
  - Pasien positif jika `longest_run(skor_any >= ambang_any) >= MIN_RUN`, dengan **`MIN_RUN = 3`** (default evaluasi).
  - **`patient_score_top3mean`**: rata-rata 3 skor model `any` tertinggi pada seri (dipakai untuk perhitungan AUC tingkat pasien pada evaluasi).
  - **Seri Pendek (`jumlah slice < MIN_RUN`):** keputusan tingkat pasien ditahan, kartu agregasi disembunyikan, dan status ditampilkan sebagai **`TIDAK DAPAT DINILAI`** (abu-abu netral).
- **Multi-Seri (`SeriesInstanceUID`):** Arsip ZIP multi-seri dikelompokkan secara terpisah per `SeriesInstanceUID` (`Seri 1`, `Seri 2`, dst.) tanpa mencampur z-order antar seri; default memilih seri dengan slice terbanyak.
- **Router Khusus Kepala:**
  - Seri dengan kata kunci anatomi non-kepala (tanpa kata kunci kepala) **diblokir dari inferensi AI** dan hanya menampilkan citra mentah.
  - Seri dengan metadata kosong (umum pada DICOM RSNA anonim) atau campuran (mis. *"HEAD AND NECK"*) diperlakukan sebagai `ambigu`: analisis tetap berjalan disertai peringatan netral.
- **Lokalisasi Fokus Grad-CAM (`bn2` + Masking Kontur Kranium):**
  - Grad-CAM mengambil aktivasi pasca-BatchNorm/SiLU (`bn2`, `7×7`) dengan default target **`Any`** (tetap menyediakan opsi `Otomatis (subtipe tertinggi)` dan subtipe spesifik di menu Opsi), disertai masking kontur kranium (`HU > -300` untuk DICOM) agar sorotan dan crosshair tetap di dalam kepala.
- **CT Cine Viewer Sisi Klien:**
  - Mendukung kecepatan pemutaran **`1, 2, 3, 5, 10, 15, 30 fps`** (default **`3 fps`** untuk pembacaan klinis yang lebih teliti), zoom/pan, kaliper `Ukur mm`, pintasan keyboard, dan sinkronisasi 2-arah.

---

## Aturan Tingkat Urgensi (`compute_urgency`)

> **Penting:** Tingkat urgensi di panel kanan adalah **heuristik tampilan, belum divalidasi klinis**. Seluruh skor keluaran sigmoid disebut sebagai **skor model** (bukan probabilitas risiko terkalibrasi).

| Status Badge | Kondisi Logika | Asal Ambang / Konstanta |
| :--- | :--- | :--- |
| **`TIDAK DAPAT DINILAI`** (Abu-abu) | `jumlah_slice < MIN_RUN` | `MIN_RUN` (default evaluasi = `3`) |
| **`NORMAL`** (Hijau) | `jumlah_slice >= MIN_RUN` dan `0` slice memiliki `skor_any >= ambang_any` | `ambang_any` dari `config.json` / `config_youden.json` |
| **`PERLU TINJAUAN (BELUM POSITIF)`** (Kuning) | `≥ 1` slice memiliki `skor_any >= ambang_any`, tetapi `longest_run < MIN_RUN` (tidak memenuhi aturan pasien positif) | `ambang_any` dari config & `MIN_RUN` |
| **`URGENT`** (Kuning) | `longest_run >= MIN_RUN` dan `peak(skor_any) < CRITICAL_PEAK_SCORE` | `MIN_RUN` & `CRITICAL_PEAK_SCORE = 0.70` |
| **`CRITICAL`** (Merah) | `longest_run >= MIN_RUN` dan `peak(skor_any) >= CRITICAL_PEAK_SCORE` | `CRITICAL_PEAK_SCORE = 0.70` *(heuristik tampilan di `src/ui_components.py`, belum divalidasi)* |

---

## Panduan Instalasi & Menjalankan

### 1. Buat & Aktifkan Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Menjalankan Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.port 8501
```

### 3. Menjalankan Seluruh Tes Otomatis
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
*(Opsional: set environment variable `CRANIA_PARITY_DIR` ke folder berisi ZIP pasien dari Notebook 08A dan `pasien_ich.csv` dari Notebook 09 untuk mengaktifkan `test_parity_notebook09`.)*

---

## Prosedur Tes Manual Sinkronisasi 2-Arah Slice
Saat menguji seri multi-slice di browser (`http://localhost:8501`), verifikasi keempat interaksi berikut menghasilkan nomor slice aktif (1-based) yang konsisten di **Viewport**, **Subtipe Perdarahan**, **3 Slice Skor Tertinggi**, dan **Diamond Grafik Plotly**:
1. **Klik titik pada grafik Plotly** di bagian bawah → viewport, subtipe, dan highlight thumbnail langsung berpindah ke slice tersebut tanpa melompat balik.
2. **Klik tombol `"Pilih Slice #N"`** pada kartu *3 Slice Skor Tertinggi* di panel kanan → viewport, counter cine, subtipe, dan grafik berpindah ke `#N`.
3. **Klik tombol `"Puncak"` (atau tekan `J`)** pada viewer → semua panel berpindah ke slice dengan skor `any` tertinggi.
4. **Geser slider cine / scroll roda mouse / tekan panah `←`/`→`**, lalu berhenti selama `≥ 300 ms` → panel kanan dan diamond pada grafik memperbarui indeks sesuai posisi akhir slider.

---

## Lisensi Ikon, Privasi & Sangkalan
- **Lisensi Ikon:** Menggunakan **Google Material Symbols** dan **Lucide Icons** di bawah [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- **Privasi Data:** Pemrosesan 100% di memori (`io.BytesIO`), tanpa menyimpan berkas pasien ke disk, dan tanpa mengekstrak/menampilkan `PatientName` maupun `PatientID`.
- **Sangkalan:** Prototipe edukasi, bukan perangkat medis. Hasil hanya pendukung; keputusan klinis tetap pada dokter. Jangan unggah data pasien nyata.
