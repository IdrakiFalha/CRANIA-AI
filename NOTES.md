# Catatan Teknis & Hasil Inspeksi (NOTES.md)
Proyek: **SCOPE-AI** — Dashboard Deteksi Perdarahan & Ekstravasasi Trauma (CT Kepala + Abdomen)

---

## 1. Hasil Inspeksi Model & Konfigurasi (LANGKAH 0)

### A. Model CT Abdomen
- **File config**: `model/abdomen/config.json`
- **File checkpoint**: `model/abdomen/best.pt` (ukuran: ~16.3 MB)
- **Field "run"**: `"model_ratic_v2b"` (Tervalidasi sesuai syarat verifikasi)
- **Arsitektur**: `efficientnet_b0` (via pustaka `timm`, `timm.create_model('efficientnet_b0', num_classes=1, pretrained=False)`)
- **Format Checkpoint**: Direct `OrderedDict` (state_dict langsung, tersimpan dari PyTorch device `cuda:0`, dimuat dengan `torch.load(..., map_location='cpu')`)
- **Input Image Size**: $320 \times 320$ px
- **Output Layer**: 1 keluaran (`classifier.weight`: shape `(1, 1280)`, `classifier.bias`: shape `(1,)`)
- **Ambang Batas**:
  - `threshold_slice`: $1.7366719475830905 \times 10^{-5}$
  - `threshold_pasien_top3mean`: $0.028855793178081512$
  - `target_sens_val`: $0.85$
- **Normalisasi**:
  - Mean: `[0.485, 0.456, 0.406]`
  - Std: `[0.229, 0.224, 0.225]`
- **Windowing HU**:
  - `soft_tissue`: $[40, 400]$ (Level 40, Width 400 $\rightarrow [-160, 240]$)
  - `organ_kontras`: $[80, 200]$ (Level 80, Width 200 $\rightarrow [-20, 180]$)
  - `terang`: $[300, 1500]$ (Level 300, Width 1500 $\rightarrow [-450, 1050]$)
- **Augmentasi/Flip**: `flip_horizontal: false`

### B. Model CT Kepala (RSNA ICH)
- **File config**: `model/kepala/config.json` dan `model/kepala/config_youden.json`
- **File checkpoint**: `model/kepala/best.pt` (ukuran: ~16.3 MB)
- **Arsitektur**: `efficientnet_b0` (via pustaka `timm`, `timm.create_model('efficientnet_b0', num_classes=6, pretrained=False)`)
- **Format Checkpoint**: Direct `OrderedDict` (state_dict langsung, `cuda:0`, dimuat dengan `map_location='cpu'`)
- **Input Image Size**: $224 \times 224$ px
- **Output Layer**: 6 keluaran multi-label (`classifier.weight`: shape `(6, 1280)`, `classifier.bias`: shape `(6,)`)
- **Urutan Label**:
  1. `epidural`
  2. `intraparenchymal`
  3. `intraventricular`
  4. `subarachnoid`
  5. `subdural`
  6. `any`
- **Ambang Batas**:
  - **Mode Triase (Sensitivitas Tinggi / config.json)**:
    - epidural: 0.0397949
    - intraparenchymal: 0.0133743
    - intraventricular: 0.0218201
    - subarachnoid: 0.0156021
    - subdural: 0.0208893
    - any: 0.0213318
  - **Mode Seimbang (Youden J Index / config_youden.json)**:
    - epidural: 0.0399475
    - intraparenchymal: 0.0133743
    - intraventricular: 0.0217438
    - subarachnoid: 0.0156021
    - subdural: 0.0261993
    - any: 0.1336670
- **Normalisasi**:
  - Mean: `[0.485, 0.456, 0.406]`
  - Std: `[0.229, 0.224, 0.225]`
- **Windowing HU**:
  - `brain`: $[40, 80]$ (Level 40, Width 80 $\rightarrow [0, 80]$)
  - `subdural`: $[80, 200]$ (Level 80, Width 200 $\rightarrow [-20, 180]$)
  - `bone`: $[600, 2800]$ (Level 600, Width 2800 $\rightarrow [-800, 2000]$)

---

## 2. Asumsi Teknis & Parameter Rekonstruksi

1. **Pustaka Model Backbone**:
   - Berdasarkan struktur penamaan key state_dict (`conv_stem`, `bn1`, `blocks.0.0...`, `conv_head`, `bn2`, `classifier`), model dilatih menggunakan pustaka `timm` (`timm.create_model('efficientnet_b0', ...)`), bukan `torchvision` (yang menggunakan format `features...`).
2. **Urutan Channel Windowing (3 Channel)**:
   - Sesuai urutan key dalam `config.json`:
     - Kepala: Channel 0 = `brain` (40, 80), Channel 1 = `subdural` (80, 200), Channel 2 = `bone` (600, 2800).
     - Abdomen: Channel 0 = `soft_tissue` (40, 400), Channel 1 = `organ_kontras` (80, 200), Channel 2 = `terang` (300, 1500).
3. **Target Layer untuk Grad-CAM**:
   - Konvolusi terakhir sebelum pooling pada `efficientnet_b0` (`timm`) adalah `conv_head` (atau `bn2`).
   - Feature map diambil dari output `conv_head` ($1280 \times H \times W$), yang merupakan representasi spasial konvolusi fitur tertinggi sebelum adaptive average pooling dan classifier.
4. **Aturan Agregasi Pasien (CT Kepala)**:
   - **CATATAN KHUSUS**: Aturan agregasi pasien positif jika minimal $N$ slice (default $N=2$) memiliki probabilitas $\text{any} \ge \text{ambang}$ belum divalidasi secara klinis/statistik pada dataset eksternal. Nilai $N$ dapat diatur di sidebar (slider $N \in [1, 5]$).
5. **Privasi & Keamanan Pasien**:
   - Semua tag identitas langsung (`PatientName`, `PatientID`) di-anonymize / tidak ditampilkan di UI.
   - Pemrosesan berkas DICOM dilakukan murni di dalam memori (`io.BytesIO`) tanpa penyimpanan file sementara ke disk.


---

## 3. Catatan Penyempurnaan & Logika Klinis Tambahan

1. **Gating Grad-CAM pada Slice Negatif**:
   - Untuk mencegah artefak aktivasi visual (heatmap) yang menyebar ke area latar belakang pada slice normal (di mana probabilitas kelainan $< \text{ambang}$), sistem menerapkan *threshold gating*. Jika skor probabilitas berada di bawah ambang deteksi, citra ditampilkan dalam mode CT windowed original dengan keterangan bahwa lokalisasi dinonaktifkan.
2. **Kriteria Agregasi Multi-slice Deret Berurutan (MIN_RUN)**:
   - Pada CT Kepala (ICH), lesi klinis perdarahan umumnya melintasi beberapa irisan CT yang berurutan. Evaluasi agregasi tingkat pasien menghitung panjang deret slice positif berurutan terpanjang (*longest consecutive run*). Pasien dinyatakan positif jika deret berurutan $\ge \text{MIN\_RUN}$ (default = 2 slice berurutan).
3. **Navigasi Cepat Slice Kritis**:
   - Pada input multi-slice (.ZIP), disediakan tombol interaktif *"Lompat ke Slice Skor Tertinggi"* yang langsung mengarahkan tampilan konsol ke irisan dengan probabilitas lesi tertinggi tanpa perlu menggeser slider secara manual.
