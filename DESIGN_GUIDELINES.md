# CRANIA-AI Design Guidelines

Dokumen ini menjadi acuan tetap arah desain antarmuka untuk **CRANIA-AI** (*Cranial Radiological Analysis for Neuro-hemorrhage Identification using AI*).

---

## 1. Arsitektur & Arah Desain (High-Contrast Tech Clinical Workstation)

* **Product:** Konsol triase CT kepala edukasi untuk dokter bedah saraf dan radiologi dalam memeriksa kecurigaan perdarahan intrakranial serta area fokus model secara cepat.
* **Character:** Presisi, tenang, berkontras tinggi seperti konsol diagnostik ruang baca radiologi (*high-contrast, data-driven, clinical precision*).
* **Visual System (60/30/10 High-Contrast Tech):**
  * **Dark Mode (Default):** 60% *Night Black* (`#1E272E`) sebagai fondasi ruang baca, 30% *Cloud White* (`#F5F6FA`) + *Electric Blue* (`#0984E3` non-teks / `#54A9F7` teks) untuk keterbacaan dan hierarki struktural, serta 10% *Cyan Neon* (`#00CEC9`) terbatas untuk aksi utama dan indikator aktif.
  * **Light Mode:** Permukaan *Cloud White* (`#F5F6FA`, tanpa latar putih murni `#FFFFFF`) dengan panel `#FCFDFE`, aksen utama *Deep Clinical Teal* (`#006B68`, lolos WCAG AA), dan *Deep Electric Blue* (`#0769B8`). Kanvas CT tetap gelap (`#0B1014`) demi kontras radiologi.
* **Layout (2-Zona Lega 70/30 + Native Collapsible Sidebar):**
  * **`st.sidebar` Native:** Menampung unggah berkas DICOM/ZIP/PNG, pemilih seri multi-seri, daftar seri anonim, dan metadata teknis DICOM. Bisa ditutup penuh saat membaca CT.
  * **Zona Kiri (~70% lebar):** Toolbar 1 baris ringkas (Mode Overlay, Preset Window CT, Popover Opsi Overlay), **CT Viewport utama**, dan **Filmstrip 5 Slice Skor Tertinggi** di bawahnya. Saat belum ada unggahan, menampilkan *empty stage* terstruktur dengan logo resmi CRANIA-AI (`assets/crania_logo.png`) dan panduan alur kerja 3 langkah.
  * **Zona Kanan (~30% lebar, Clinical Inspector Dock):** **Kartu Hero Keputusan Klinis** (elevasi terkontrol 1 dari 2, angka skor puncak berukuran besar, badge urgensi, tombol aksi cepat + tombol pop-up `Profil & mode` dan popover `Aturan`) di atas, diikuti **2 Tab Dock** (`Subtipe`, `Ekspor`). Analisis **Profil & mode** dibuka dalam modal pop-up lebar (`@st.dialog`, elevasi terkontrol 2 dari 2) agar tidak menciptakan ruang kosong panjang di bawah viewport CT.
  * **Top Command Bar (Sticky & Ramping):** Tetap menempel di atas saat halaman di-scroll; memuat logo resmi CRANIA-AI (`assets/crania_logo.png`) + wordmark `CRANIA-AI`, chip ringkasan seri aktif beraksen *Electric Blue*, popover **Laporan**, switch **Gelap/Terang**, dan popover **Pengaturan**.
* **Signature:** Angka skor puncak *hero numeral* (`IBM Plex Mono`, `tabular-nums`), daftar 6 subtipe otomatis terurut dari skor tertinggi ke terendah, penanda ambang vertikal tipis pada setiap bar subtipe, dan kaliper `Ukur mm` beraksen *Cyan Neon*.
* **Dials:** `ENERGY 2 (Focused)` · `RHYTHM 2 (Asymmetric 70/30)` · `MOTION 1 (180-200ms hover / state feedback only)`.

---

## 2. Tipografi (`R-06`)

* **Interface Sans:** `IBM Plex Sans` (`400`, `500`, `600`).
* **Numeric / Mono:** `IBM Plex Mono` (`400`, `500`, `600`) dengan `font-variant-numeric: tabular-nums` untuk seluruh skor model, ambang, dan parameter DICOM (termasuk 4 sudut overlay viewer).
* **Aturan:** *Sentence case* di seluruh header kartu, tab, dan tabel; format skor seragam 4 angka di belakang koma (`0.9537`); tanpa em dash (`R-02`) dan tanpa emoji sebagai ikon (`R-04`).

---

## 3. Palet Warna Terverifikasi WCAG AA (`R-01`, `R-21`, `R-25`, `R-29`, `R-34`)

### Dark Mode (60% Night Black · 30% Cloud White + Electric Blue · 10% Cyan Neon)
* Background aplikasi: `#1E272E`
* Sidebar drawer: `#161D23`
* Surface panel / dock: `#253039`
* Surface elevasi / hover: `#2D3A45`
* Kanvas CT Viewport: `#0B1014`
* Border hairline: `rgba(245, 246, 250, 0.12)` (subtle) / `rgba(245, 246, 250, 0.24)` (strong)
* Teks: Primary `#F5F6FA` (`14.04:1` pada `#1E272E`), Secondary `#CBD5E1`, Muted `#9AA8B5` (`5.54:1` pada `#253039`)
* Struktur sekunder: Electric Blue `#0984E3` (border/bar/track non-teks) dan `#54A9F7` (teks/garis grafik, `5.38:1` pada `#253039`)
* Aksen interaktif utama (maks. 10%): Cyan Neon `#00CEC9` (`6.84:1` pada `#253039`, tint `rgba(0, 206, 201, 0.14)`)
* Semantik klinis (dipisah tegas dari kontrol interaktif): Critical `#FF7A8F` (`5.40:1`), Urgent `#F59E0B` (`6.27:1`), Normal `#2ED573` (`6.97:1`)
* Tombol primary Dark Mode wajib memakai teks gelap `#1E272E` di atas `#00CEC9` (`7.71:1` PASS).

### Light Mode (Cloud White + Deep Clinical Teal + Deep Electric Blue)
* Background aplikasi: `#F5F6FA`
* Sidebar drawer: `#ECEFF5`
* Surface panel / dock: `#FCFDFE`
* Surface elevasi: `#E8EDF4`
* Kanvas CT Viewport: `#0B1014` (tetap gelap demi kontras radiologi)
* Border hairline: `#D5DCE6` (subtle) / `#B8C4D4` (strong)
* Teks: Primary `#1E272E` (`14.04:1`), Secondary `#334155`, Muted `#475569` (`7.44:1`)
* Struktur sekunder: Electric Blue `#0984E3` (non-teks) dan `#0769B8` (teks/grafik, `5.54:1`)
* Aksen interaktif utama: Deep Clinical Teal `#006B68` (`5.51:1` pada tint aktif; tombol primary `#F5F6FA` di atas `#006B68`)
* Semantik klinis: Critical `#B91C1C` (`6.35:1`), Urgent `#9A3412` (`7.17:1`), Normal `#15803D` (`4.92:1`)

---

## 4. Spasi, Radius, Elevasi & Aksesibilitas (`R-11`, `R-12`, `R-27`, `R-32`, `R-39`, `R-40`)

* Grid spasi kelipatan `4px` dengan *precision nested radius* (`12px` modal dialog, `10px` panel & viewer, `8px` tombol/input/item, `4px` pill/thumbnail/track).
* **Batas dosis elevasi & sorotan (`R-12`, `R-13`):** Bayangan teknis `0 8px 24px rgba(0,0,0,0.35)` + garis tepi Cyan tipis hanya digunakan pada 2 permukaan fokus utama: **Hero Decision Card** dan **Modal Dialog `Profil & mode`**. Kartu lain tetap datar dengan hairline bersih.
* Seluruh kontrol interaktif memiliki `cursor: pointer` (dan `cursor: not-allowed` saat disabled), cincin fokus `:focus-visible` (`0 0 0 3px rgba(0, 206, 201, 0.35)`), transisi `190ms ease-out`, serta dukungan `@media (prefers-reduced-motion: reduce)`.
* Tata letak responsif 3 register (Desktop `> 1180px`, Tablet/Laptop `768-1180px`, Mobile `<= 768px` dengan target sentuh minimal `44px` dan tanpa overflow horizontal).
* Seluruh `<img>` kustom wajib memiliki `width` dan `height` eksplisit; semua pemrosesan pasien 100% di memori (`io.BytesIO`), tanpa PHI, dan disclaimer edukasi permanen di footer.
