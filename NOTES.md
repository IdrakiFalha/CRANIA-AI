# Catatan Teknis & Hasil Inspeksi (NOTES.md)
Proyek: **CRANIA-AI** — *Cranial Radiological Analysis for Neuro-hemorrhage Identification using AI* (CT Kepala ICH)

---

## 1. Spesifikasi Model CT Kepala (RSNA ICH)
- **File config**: `model/kepala/config.json` (Triase) dan `model/kepala/config_youden.json` (Seimbang)
- **File checkpoint**: `model/kepala/best.pt` (ukuran: ~16.3 MB)
- **Arsitektur**: `efficientnet_b0` (via `timm`, `in_chans=3`, `num_classes=6`, dimuat pada CPU dengan `strict=True`)
- **Input Image Size**: $224 \times 224$ px
- **Urutan Label**:
  1. `epidural`
  2. `intraparenchymal`
  3. `intraventricular`
  4. `subarachnoid`
  5. `subdural`
  6. `any`
- **Ambang Batas**:
  - **Mode Triase (`config.json`)**: epidural `0.0397949`, intraparenchymal `0.0133743`, intraventricular `0.0218201`, subarachnoid `0.0156021`, subdural `0.0208893`, any `0.0213318`.
  - **Mode Seimbang (`config_youden.json`)**: epidural `0.0399475`, intraparenchymal `0.0133743`, intraventricular `0.0217438`, subarachnoid `0.0156021`, subdural `0.0261993`, any `0.1336670`.
- **Normalisasi**: Mean `[0.485, 0.456, 0.406]`, Std `[0.229, 0.224, 0.225]`
- **Windowing HU (3 Channel)**:
  - Channel 0: `brain` `[40, 80]`
  - Channel 1: `subdural` `[80, 200]`
  - Channel 2: `bone` `[600, 2800]`

---

## 2. Catatan Teknis & Privasi
1. **Target Layer Grad-CAM**: Konvolusi terakhir sebelum pooling pada `efficientnet_b0` (`timm`) adalah `conv_head`.
2. **Privasi & Keamanan**: `PatientName` dan `PatientID` tidak diekstrak maupun ditampilkan di UI. Seluruh berkas diproses di memori (`io.BytesIO`) tanpa penulisan ke disk.
3. **Gating Visual Slice Normal**: Slice dengan skor `any` di bawah ambang tidak ditampilkan overlay Grad-CAM/target agar tidak menimbulkan artefak visual pada slice normal.
