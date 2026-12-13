<div align="center">

<h1>
  <img src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f480/512.gif" width="36" align="center" />
  Multi-Task HayabusaNet
</h1>

<p><b>End-to-End Brain Tumor MRI 4-Class Classification &amp; Pixel-Wise Lesion Segmentation on BRISC 2027</b></p>

<!-- Animated Radiology Terminal Typewriter -->
<a href="https://github.com/RoihansLab/Brain-Tumor-MRI-Classification">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=17&duration=3000&pause=900&color=22D3EE&center=true&vCenter=true&width=840&height=42&lines=%5BMRI-SCAN%5D+Multi-Task+HayabusaNet+%7C+1%2C041%2C984+Params+(3.97+MB+FP32);%5BBRISC-2027%5D+Test+Accuracy+98.88%25+%7C+Macro+F1+98.86%25+%7C+ROC-AUC+0.9994;%5BU-NET+SEG%5D+Tumor+Dice+0.8100+%7C+Tumor+IoU+0.7250+%7C+Healthy+FP+0.0+px;%5BCLINICAL%5D+False+Negative+(Tumor+-%3E+No-Tumor)+Reduced+by+87.5%25+(8+-%3E+1)" alt="Typing SVG" />
</a>

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21%20%7C%20Keras%203-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Dataset](https://img.shields.io/badge/Dataset-BRISC%202027-10b981?style=for-the-badge)](https://www.kaggle.com/datasets/briscdataset/brisc2027)
[![GPU](https://img.shields.io/badge/Trained%20On-NVIDIA%20L4%20GPU-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#-5-formulasi-matematis-loss-function--strategi-optimasi)
[![License](https://img.shields.io/badge/License-MIT-f59e0b?style=for-the-badge)](LICENSE)

[![Open Notebook 1 in Colab](https://img.shields.io/badge/Colab_Notebook_1-Data_Preparation_%26_EDA-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/RoihansLab/Brain-Tumor-MRI-Classification/blob/main/Brain_Tumor_Detection_Data_Preparation.ipynb)
[![Open Notebook 2 in Colab](https://img.shields.io/badge/Colab_Notebook_2-Multi--Task_Modeling_%26_Audit-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/RoihansLab/Brain-Tumor-MRI-Classification/blob/main/Brain_Tumor_Detection_Modeling.ipynb)

<br/><br/>

<!-- Custom Animated Skull & Brain Tumor MRI Laser Scanner HUD -->
<img src="assets/mri_skull_scanner.svg" width="100%" alt="Animated MRI Skull & Brain Tumor Scanner HUD" />

</div>

---

## 📑 Daftar Isi

1. [Latar Belakang, Identifikasi Masalah, & Kontribusi](#-1-latar-belakang-identifikasi-masalah--kontribusi)
2. [Data Understanding & Temuan Akar Masalah pada BRISC 2027 (`Notebook 1`)](#️-2-data-understanding--temuan-akar-masalah-pada-brisc-2027-notebook-1)
3. [Pipeline Data Preparation Deterministik & Verifikasi Kuantitatif](#️-3-pipeline-data-preparation-deterministik--verifikasi-kuantitatif)
4. [Bedah Arsitektur Multi-Task HayabusaNet (Layer demi Layer)](#-4-bedah-arsitektur-multi-task-hayabusanet-layer-demi-layer)
5. [Formulasi Matematis Loss Function & Strategi Optimasi](#-5-formulasi-matematis-loss-function--strategi-optimasi)
6. [Hasil Eksperimen Utama, Ablasi, & Error Analysis (BRISC 2027)](#-6-hasil-eksperimen-utama-ablasi--error-analysis-brisc-2027)
7. [Evaluasi Lintas-Dataset (`Zero-Shot` External Kaggle)](#-7-evaluasi-lintas-dataset-zero-shot-external-kaggle)
8. [Perbandingan Komprehensif terhadap 3 Paper Referensi](#-8-perbandingan-komprehensif-terhadap-3-paper-referensi)
9. [Explainable AI (`XAI Fig. 12 Upgrade`), Uji Statistik, & Audit Forensik](#-9-explainable-ai-xai-fig-12-upgrade-uji-statistik--audit-forensik)
10. [Batasan Penelitian (*Limitations*)](#️-10-batasan-penelitian-limitations)
11. [Struktur Repositori, Arsip Artefak, & Cara Menjalankan](#-11-struktur-repositori-arsip-artefak--cara-menjalankan)
12. [Referensi Ilmiah](#-12-referensi-ilmiah)

---

## <img src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f480/512.gif" width="26" align="center" /> 1. Latar Belakang, Identifikasi Masalah, & Kontribusi

Diagnosis tumor otak melalui citra *Magnetic Resonance Imaging* (MRI) membutuhkan dua informasi klinis sekaligus: **jenis tumor** (*glioma, meningioma, adenoma pituitari, atau jaringan otak sehat*) serta **lokasi dan batas anatomis lesi** untuk perencanaan tindakan medis.

### Celah Penelitian (*Research Gaps*) pada 3 Studi Referensi Utama
Proyek ini dirancang berdasarkan evaluasi kritis terhadap tiga studi referensi terkini:
1. **Paper 1 — HayabusaNet *(Prayogo et al., 2026, Expert Systems With Applications)***: Mengusulkan CNN *multiscale* ringan (`1,319M` parameter) dengan *CBAM + Self-Attention*. Namun penulis secara eksplisit mencatat dua keterbatasan pada *Section 4.5* dan *Section 5.4*: **(a)** lokalisasi lesi hanya mengandalkan *Grad-CAM* yang bersifat kualitatif dan menyebar kasar (*coarse*), tanpa segmentasi tingkat piksel; serta **(b)** belum menyertakan uji signifikansi statistik formal maupun *confidence interval*.
2. **Paper 2 — ShuffleUNet-Lite *(Afzal & Lee, 2027)***: Mengadopsi topologi berbentuk U-Net (`1,975M` parameter) pada resolusi rendah `128×128`, tetapi **hanya digunakan untuk klasifikasi** tanpa menghasilkan *output segmentation mask*.
3. **Paper 3 — Modified InceptionResNetV2 *(Akhbari & Nazmdeh, 2027)***: Mengandalkan *transfer learning* berskala besar (**`56,60M` parameter**) yang membebani memori serta waktu inferensi, dan hanya menyelesaikan tugas klasifikasi.
4. **Celah Metodologis Lintas Studi**: Ketiga studi di atas belum mengaudit *data leakage* berbasis *perceptual hash* lintas-split maupun lintas-dataset publik (*BRISC* vs *Kaggle*), padahal dataset MRI publik kerap berbagi irisan sumber data yang sama.

### Solusi yang Dikembangkan: `Multi-Task HayabusaNet`
Kami merancang dan melatih ***from scratch*** (tanpa bobot *pretrained* ImageNet) arsitektur **Multi-Task HayabusaNet** (`1.041.984` parameter / `3,97 MB`) yang mengeksekusi **klasifikasi 4 kelas** dan **segmentasi piksel lesi tumor** secara simultan:
- Memanfaatkan *ground-truth mask* radiolog pada **BRISC 2027** tidak hanya sebagai target output kedua, tetapi juga sebagai **regularisasi spasial (*inductive bias*)** yang mengarahkan *shared encoder* agar fokus pada morfologi lesi sebenarnya, bukan artefak tengkorak atau *background*.
- Menekan parameter menjadi **21,0% lebih kecil dari Paper 1**, **47,2% lebih kecil dari Paper 2**, dan **54,3× lebih ringan dari Paper 3**, sekaligus meningkatkan akurasi BRISC 2027 dari `98,10%` (*Single-Task*) menjadi **`98,88%`** dan memangkas *false negative* klinis (`tumor → no_tumor`) sebesar **`-87,5%`**.

---

## 🗂️ 2. Data Understanding & Temuan Akar Masalah pada BRISC 2027 (`Notebook 1`)

Dataset utama adalah **BRISC 2027** (*Brain Tumor Image Segmentation & Classification*, Fateh et al., *Scientific Data — Nature Portfolio*), terdiri dari **5.757 citra MRI T1-weighted** (`4.864` Train & `893` Test) pada `classification_task` serta **4.550 pasangan citra tumor + *ground-truth mask*** (`3.797` Train & `753` Test) pada `segmentation_task`.

### Lima Temuan Empiris EDA yang Menentukan Desain Pipeline & Arsitektur
Pemeriksaan menyeluruh pada [`Brain_Tumor_Detection_Data_Preparation.ipynb`](Brain_Tumor_Detection_Data_Preparation.ipynb) mengungkap lima karakteristik teknis yang wajib ditangani dari akarnya:
1. **Kecocokan Pasangan Klasifikasi–Segmentasi 100%:** Jumlah sampel `segmentation_task` (`3.797` Train + `753` Test) sama persis dengan total ketiga kelas tumor pada `classification_task` (`1.147 + 1.217 + 1.433 = 3.797` Train; `253 + 205 + 295 = 753` Test). Citra `no_tumor` dapat langsung dipasangkan dengan *mask* biner nol (`M = 0`) sehingga seluruh **5.748 citra bersih** dapat dilatih dalam skema *Multi-Task* utuh.
2. **106 Variasi Resolusi & Outlier Rasio Aspek Ekstrem (`187×369`):** Ditemukan `106` kombinasi dimensi citra berbeda. Lima citra dengan rasio aspek paling sempit (`187×369`) seluruhnya berasal dari kelas `no_tumor` — artinya *resize* langsung ke `224×224` akan membuat kepala tampak melebar khusus di kelas `no_tumor` dan menciptakan *shortcut* bias bentuk bagi model.
3. **Dominasi *Background* Hitam hingga `82,15%`:** Ruang kosong hitam mendominasi bingkai MRI (rata-rata `52,30%` pada `glioma` dan `49,54%` pada `meningioma`, dengan puncak `82,15%`), yang memperkecil skala efektif objek tumor apabila tidak dipangkas terlebih dahulu.
4. **Fenomena *Multi-Lesion* (`>1` Gumpalan Tumor Terpisah):** Analisis komponen terhubung (`cv2.connectedComponents` setelah binarisasi `mask >= 128`) menemukan lebih dari satu fokus lesi terpisah pada **`8,2%` citra `glioma` (`94 / 1.147`)**, **`3,9%` `pituitary` (`56 / 1.433`)**, dan **`3,0%` `meningioma` (`37 / 1.217`)**. Fakta ini menjadi dasar ilmiah dipasangnya **Multi-Head Self-Attention (`MHSA`)** untuk menangkap korelasi konteks jarak jauh antar-gumpalan tumor di seluruh bidang otak.
5. **Audit Duplikat MD5 Mentah:** Terdeteksi **`0` kebocoran silang (`0` overlap)** antara `Train` dan `Test`, namun ditemukan **`9` duplikat identik** di dalam `Train` (seluruhnya `no_tumor` bidang *sagittal*) yang langsung dihapus sebelum *splitting*, serta `1` duplikat internal di `Test` (`no_tumor` *coronal*) yang dibiarkan utuh demi menjaga kesetaraan jumlah sampel benchmark resmi (`893` citra).

### Tabel Pembagian Data Eksak (`Joint-Stratified 80/20` pada `Class × View`, `SEED = 42`)

| Indeks | Kelas | Raw Train | Duplikat Dihapus | Clean Train (`80%`) | Clean Val (`20%`) | Official Test | Total Bersih | `CLASS_WEIGHT` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | **`glioma`** | `1.147` | `0` | **`917`** | **`230`** | **`253`** | **`1.400`** | `1,0589` |
| `1` | **`meningioma`** | `1.217` | `0` | **`974`** | **`243`** | **`205`** | **`1.422`** | `0,9969` |
| `2` | **`no_tumor`** | `1.067` | `-9` *(sagittal)* | **`847`** | **`211`** | **`140`** | **`1.198`** | `1,1464` |
| `3` | **`pituitary`** | `1.433` | `0` | **`1.146`** | **`287`** | **`295`** | **`1.728`** | `0,8473` |
| — | **TOTAL** | **`4.864`** | **`-9`** | **`3.884`** (`122` batch) | **`971`** (`31` batch) | **`893`** (`28` batch) | **`5.748`** | *Balanced* |

**Distribusi Eksak per Bidang Irisan MRI (`Clean Train` / `Clean Val` / `Official Test`):**
- **Axial:** `1.223` / `306` / `331` (Total bersih: `1.860`)
- **Coronal:** `1.314` / `328` / `281` (Total bersih: `1.923`)
- **Sagittal:** `1.347` / `337` / `281` (Total bersih: `1.965`)

---

## ⚙️ 3. Pipeline Data Preparation Deterministik & Verifikasi Kuantitatif

Untuk mengatasi ke-5 akar masalah di atas tanpa menimbulkan artefak baru, setiap citra dan *mask* melewati 4 tahap pemrosesan deterministik:

1. **Smart Brain Contour Cropping (`thresh = 15`, `pad = 10 px`):**
   - Menghaluskan citra *grayscale* dengan `GaussianBlur(5×5)` lalu melakukan *thresholding* biner (`> 15`) dan ekstraksi kontur terluar (`cv2.findContours`).
   - Jika luas kontur terbesar `> 5%` area citra, kanvas dipotong mengikuti *bounding box* jaringan kepala ditambah margin pelindung `10 px`. Koordinat `(x1, y1, x2, y2)` yang **sama persis** diterapkan pada *ground-truth mask*.
2. **Aspect-Ratio Preserving Square Padding (`1:1`) & Dual-Interpolation Resize (`224×224`):**
   - Potongan kepala diletakkan tepat di pusat kanvas persegi hitam berukuran $S \times S$ dengan $S = \max(H_{\text{crop}}, W_{\text{crop}})$ agar geometri kepala `187×369` tidak terdistorsi.
   - Citra MRI di-*resize* ke `224×224` memakai `cv2.INTER_AREA` (*bebas aliasing*), sedangkan *mask* memakai `cv2.INTER_NEAREST` diikuti binarisasi tegas (`mask >= 128 → {0, 1}`) agar tepi *mask* tidak mengalami gradasi nilai semu.
3. **Background-Protected CLAHE (`clipLimit = 2.0`, `tileGridSize = 8×8`):**
   - Mencatat piksel latar belakang murni (`bg_mask = (img == 0)`), menerapkan CLAHE untuk menajamkan batas infiltrasi tumor terhadap jaringan otak, lalu mengunci kembali `enhanced[bg_mask] = 0` agar ruang hitam di luar tengkorak tetap bernilai `0` murni.
4. **Synchronized Multi-Task `tf.data` Augmentation (Khusus `Train`, `BATCH_SIZE = 32`):**
   - Menggabungkan citra `[0, 1]` dan *mask* `{0, 1}` menjadi satu tensor `(224, 224, 2)` sebelum melewati `RandomFlip("horizontal")`, `RandomRotation(±8%)`, `RandomTranslation(±6%, ±6%)`, dan `RandomZoom(±8%)` (`fill_value = 0.0`) — **tanpa *vertical flip*** (menjaga orientasi anatomis kranial–kaudal) dan **tanpa *RandomContrast*** (menjaga kestabilan statistik `BatchNormalization`), lalu memisahkan kembali menjadi citra 3-saluran `(224, 224, 3)` dan *mask* biner `(>= 0.5)`.

### Bukti Kuantitatif *Before vs After Data Preparation* pada Data `Train` (`n = 3.884`)

| Kelas | Before: Area Hitam (`≤10`) | After: Area Hitam (`≤10`) | Before: Rata-rata Piksel | After: Rata-rata Piksel | Mask Tumor Kosong (`Train/Val/Test`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`glioma`** | `52,30%` | **`29,79%`** *(`-22,51%`)* | `33,10` | **`63,83`** | `0 / 0 / 0` |
| **`meningioma`** | `49,54%` | **`23,03%`** *(`-26,51%`)* | `40,83` | **`74,56`** | `0 / 0 / 0` |
| **`no_tumor`** | `41,90%` | **`36,60%`** *(`-5,30%`)* | `50,57` | **`70,63`** | *Semua `0 px` (`0` non-zero)* |
| **`pituitary`** | `31,82%` | **`14,55%`** *(`-17,27%`)* | `49,19` | **`79,12`** | `0 / 0 / 0` |

> **Audit Ukuran Lesi Minimum Pasca-Resize `224×224`:** Lesi tumor terkecil yang tersimpan berukuran **`6` piksel** di `Train`, **`70` piksel** di `Val`, dan **`41` piksel** di `Test` — membuktikan **tidak ada satu pun lesi mikro yang hilang** selama proses *cropping* maupun *downsampling*.

---

## <img src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f916/512.gif" width="26" align="center" /> 4. Bedah Arsitektur Multi-Task HayabusaNet (Layer demi Layer)

```mermaid
flowchart TD
    A["Input Tensor: 224 x 224 x 3 (float32, [0, 1])"] --> B1["Branch 1 (mt_b3): Kernel 3x3<br/>4 Stages: 32 -> 64 -> 128 -> 256"]
    A --> B2["Branch 2 (mt_b5): Kernel 5x5<br/>4 Stages: 32 -> 64 -> 128 -> 256"]
    A --> B3["Branch 3 (mt_b7): Kernel 7x7<br/>4 Stages: 32 -> 64 -> 128 -> 256"]

    B1 & B2 & B3 --> F1["mt_fuse_112 (Add): 112 x 112 x 32"]
    B1 & B2 & B3 --> F2["mt_fuse_56 (Add): 56 x 56 x 64"]
    B1 & B2 & B3 --> F3["mt_fuse_28 (Add): 28 x 28 x 128"]
    B1 & B2 & B3 --> F4["mt_fuse_14 (Add): 14 x 14 x 256"]

    F4 --> BN["BN(0.9) + SpatialDropout2D(0.15)"]
    BN --> CBAM["CBAM Block (Ratio=8)<br/>Channel MLP + 7x7 Spatial Gate"]
    CBAM --> MHSA["Multi-Head Self-Attention<br/>196 Tokens x 256 | 4 Heads (key_dim=64) + Residual + LayerNorm"]

    MHSA --> CLS["Head 1: Classification Head<br/>GAP(256) -> Dense(256)+BN+ReLU+Drop(0.4) -> Softmax(4)"]
    MHSA --> D28["dec_28: Bilinear Up 2x + Concat(mt_fuse_28)<br/>2x SepConv2D(128, 3x3) -> 28 x 28 x 128"]

    F3 -. "Skip 28x28x128" .-> D28
    D28 --> D56["dec_56: Bilinear Up 2x + Concat(mt_fuse_56)<br/>2x SepConv2D(64, 3x3) -> 56 x 56 x 64"]
    F2 -. "Skip 56x56x64" .-> D56
    D56 --> D112["dec_112: Bilinear Up 2x + Concat(mt_fuse_112)<br/>2x SepConv2D(32, 3x3) -> 112 x 112 x 32"]
    F1 -. "Skip 112x112x32" .-> D112
    D112 --> D224["dec_224: Bilinear Up 2x (No Skip)<br/>2x SepConv2D(16, 3x3) -> 224 x 224 x 16"]
    D224 --> SEG["Head 2: seg_output<br/>Conv2D(1, 1x1, Sigmoid) -> 224 x 224 x 1"]

    style A fill:#0f172a,stroke:#38bdf8,color:#f8fafc,stroke-width:2px
    style CBAM fill:#1e1b4b,stroke:#818cf8,color:#f8fafc,stroke-width:1.5px
    style MHSA fill:#311042,stroke:#c084fc,color:#f8fafc,stroke-width:2px
    style CLS fill:#064e3b,stroke:#34d399,color:#f8fafc,stroke-width:2px
    style SEG fill:#4c0519,stroke:#fb7185,color:#f8fafc,stroke-width:2px
```

### Detail Teknis 5 Blok Penyusun Arsitektur

1. **Parallel 3-Branch Multiscale Residual Separable Encoder (`595.705` param / `57,17%`):**
   - Tiga jalur konvolusi paralel memproses input dengan *receptive field* komplementer: **`3×3`** (batas tajam & lesi mikro hingga `6 px`), **`5×5`** (morfologi lesi menengah), dan **`7×7`** (konteks anatomi makro & deformasi ventrikel sekitar edema).
   - Tiap jalur terdiri dari 4 tahap (`s1..s4`) dengan progresi *filter* `[32, 64, 128, 256]`.
   - Tiap `sep_conv_block` memuat **`2× SeparableConv2D`** (*depthwise + pointwise*, regularisasi $L_2 = 10^{-4}$, `use_bias=False`) + `BatchNormalization(momentum=0.9)` + `ReLU`, diperkuat ***Residual Projection Shortcut*** (`Conv2D 1×1 + BN` → `Add`) sebelum `MaxPooling2D(2×2)` agar aliran gradien dari kedua kepala *output* tetap stabil hingga layer awal.
2. **Multi-Scale Element-Wise Feature Fusion (`mt_fuse_112/56/28/14`):**
   - Ketiga cabang digabung menggunakan **penjumlahan elemen (`layers.Add`)** pada keempat skala spasial: $(112^2 \times 32)$, $(56^2 \times 64)$, $(28^2 \times 128)$, dan $(14^2 \times 256)$.
   - Strategi ini menghindari pembengkakan `3×` lebar *channel* akibat `Concatenate` (`768` → tetap `256` *channel*) sekaligus menyediakan **3 tingkat *multiscale-fused skip connections*** langsung ke *decoder* segmentasi.
3. **Post-Fusion Hybrid Attention Bottleneck (`281.474` param / `27,01%`):**
   - `mt_fuse_14` melewati `BN(0.9)` dan `SpatialDropout2D(0.15)`, lalu disaring oleh:
     - **CBAM (`reduction_ratio = 8`):** *Channel Attention* menggabungkan `GlobalAveragePooling2D` dan `GlobalMaxPooling2D` lewat *shared MLP* (`256 → 32 → 256`, `ReLU` + `Sigmoid`), diikuti *Spatial Attention* melalui custom serializable layer `ChannelPool` (rata-rata & maksimum lintas *channel* → `14×14×2`) dan `Conv2D(1, 7×7, Sigmoid)`.
     - **Multi-Head Self-Attention (`MHSA`):** Meratakan fitur `(14, 14, 256)` menjadi **`196` token spasial** berukuran `256`, diproses oleh `MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.1)` + *residual `Add`* + `LayerNormalization(epsilon=1e-6)`, lalu dikembalikan ke `(14, 14, 256)` untuk menangani kasus *multi-lesion* (`8,2%` pada `glioma`).
4. **Kepala Output 1 — Classification Head (`67.588` param / `6,49%`):**
   - `GlobalAveragePooling2D` (`256`) → `Dense(256, L2=1e-4, use_bias=False)` → `BN(0.9)` → `ReLU` → `Dropout(0.4)` → `Dense(4, Softmax)` menghasilkan probabilitas kelas $\hat{p} \in \mathbb{R}^4$.
5. **Kepala Output 2 — Lightweight Separable U-Net Decoder (`97.217` param / `9,33%`):**
   - Empat tahap *upsampling* (`dec_28 → dec_56 → dec_112 → dec_224`) dengan lebar *filter* `[128, 64, 32, 16]`.
   - Menggunakan `UpSampling2D(2×2, interpolation="bilinear")` (`0` parameter tambahan & bebas artefak *checkerboard*), `Concatenate` dengan `mt_fuse_28/56/112`, `2× [SeparableConv2D(3×3) + BN(0.9) + ReLU]`, serta `Conv2D(1, 1×1, Sigmoid)` untuk menghasilkan peta probabilitas lesi $\hat{M} \in [0, 1]^{224 \times 224 \times 1}$.

### Tabel Komposisi Parameter (*Table 2 Style*)

| Komponen Multi-Task HayabusaNet | Prefix Layer | Tensor Output | Parameter | Proporsi (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Encoder Branch 1 (`3×3`)** | `mt_b3_s1..s4` | `14 × 14 × 256` | `185.371` | `17,79%` |
| **Encoder Branch 2 (`5×5`)** | `mt_b5_s1..s4` | `14 × 14 × 256` | `196.683` | `18,88%` |
| **Encoder Branch 3 (`7×7`)** | `mt_b7_s1..s4` | `14 × 14 × 256` | `213.651` | `20,50%` |
| **Hybrid Attention (`Fusion + CBAM + MHSA`)** | `mt_fusion / mt_cbam / mt_mhsa` | `14 × 14 × 256` | `281.474` | `27,01%` |
| **Classification Head (`4` Kelas)** | `mt_gap / mt_fc1 / class_output` | `(B, 4)` | `67.588` | `6,49%` |
| **Segmentation Decoder (`4-Stage U-Net`)** | `dec_28..224 / seg_output` | `(B, 224, 224, 1)` | `97.217` | **`9,33%`** |
| **TOTAL (`Trainable: 1.031.360` · `Non-Trainable: 10.624`)** | — | **Dual Output** | **`1.041.984`** | **`100,00%`** |

---

## 📐 5. Formulasi Matematis Loss Function & Strategi Optimasi

### Fungsi Objektif Gabungan (*Composite Multi-Task Loss*)
1. **Classification Loss ($\mathcal{L}_{\text{cls}}$):** *Class-Weighted Categorical Cross-Entropy* dengan *Label Smoothing* ($\epsilon = 0.05$) untuk meredam *logit overconfidence* sekaligus menyeimbangkan gradien antarkelas:

$$y^{\text{smooth}}_k = (1 - \epsilon)y_k + \frac{\epsilon}{K}, \qquad \mathcal{L}_{\text{cls}} = -w_{c} \sum_{k=1}^{4} y^{\text{smooth}}_k \log(\hat{p}_k)$$

2. **Segmentation Loss ($\mathcal{L}_{\text{seg}}$):** Kombinasi `0,5` *Binary Cross-Entropy* (konvergensi piksel yang mulus) dan `0,5` *Soft Dice Loss* (mencegah model mengabaikan lesi kecil berukuran puluhan piksel):

$$\text{Dice}(M, \hat{M}) = \frac{2 \sum_{i,j} M_{ij}\hat{M}_{ij} + 1}{\sum_{i,j} M_{ij} + \sum_{i,j} \hat{M}_{ij} + 1}, \qquad \mathcal{L}_{\text{seg}} = 0.5 \cdot \text{BCE}(M, \hat{M}) + 0.5 \cdot \big(1 - \text{Dice}(M, \hat{M})\big)$$

3. **Total Multi-Task Loss ($\mathcal{L}_{\text{total}}$) dengan Bobot $\lambda_{\text{seg}} = 0.5$:**

$$\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_{\text{cls}} + 0.5 \cdot \mathcal{L}_{\text{seg}}$$

### Hiperparameter Pelatihan & *Config-Fingerprinted Caching*
- **Optimizer:** `AdamW` (`learning_rate = 1e-3`, `weight_decay = 1e-4`, `clipnorm = 1.0`).
- **Jadwal & Callbacks (`80` Epoch di GPU NVIDIA L4):**
  - `ModelCheckpoint(monitor="val_loss", mode="min", save_best_only=True)` → mencapai **Best Epoch = `79 / 80`** (`Best Val Loss = 0,3365`, `Val Cls Acc = 98,87%`, `Val Seg Dice = 0,8490`, durasi pelatihan `75,34` menit).
  - `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6)` → menurunkan *learning rate* secara adaptif (`1e-3 → 5e-4 → 2.5e-4 → 1.25e-4`).
  - `EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)`.
- **Smart Cache Verification:** Setiap file `_history.json` menyimpan *fingerprint* `TRAIN_CONFIG` lengkap. Saat notebook dijalankan ulang, pelatihan **otomatis dilewati** jika seluruh parameter konfigurasi cocok, dan **otomatis dilatih ulang** jika terdeteksi perubahan parameter.

---

## <img src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f3c6/512.gif" width="26" align="center" /> 6. Hasil Eksperimen Utama, Ablasi, & Error Analysis (BRISC 2027)

### 6.1 Studi Ablasi Internal: *Single-Task* (Checkpoint 1) vs *Multi-Task* (Checkpoint 2)

| Metrik Evaluasi (`BRISC 2027 Test`, `n = 893`) | Checkpoint 1: Single-Task | Checkpoint 2: Multi-Task | Perubahan ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Total Parameter & Ukuran FP32** | `944.767` (`3,60 MB`) | `1.041.984` (`3,97 MB`) | `+97.217` (`+10,29%`) |
| **Kompleksitas & Latensi GPU L4 (`batch=1`)** | `2,999 GFLOPs` · `4,94 ms` | `3,480 GFLOPs` · `5,84 ms` | `+0,481 G` · `+0,90 ms` |
| **Test Accuracy** | `98,10%` | **`98,88%`** | **`+0,78%`** |
| **Macro Precision / Macro Recall** | `97,76%` / `98,06%` | **`98,83%` / `98,89%`** | **`+1,07%` / `+0,83%`** |
| **Macro F1-Score** | `97,87%` | **`98,86%`** | **`+0,99%`** |
| **Macro ROC-AUC** | `0,9967` | **`0,9994`** | **`+0,0027`** |
| **Stabilitas Val Acc 80 Epoch (`Median / IQR / Max`)** | `94,64% / 6,90% / 98,87%` | **`96,29% / 5,59% / 99,07%`** | **Median `+1,65%`, IQR `-1,31%`** |
| **Total Salah Prediksi (`dari 893 citra`)** | `17` citra (`1,90%`) | **`10` citra (`1,12%`)** | **`-41,2%` error** |
| **False Negative Kritis (`Meningioma → No-Tumor`)** | `8` kasus | **`1` kasus** | **`-87,5%` missed tumor** |
| **Segmentasi Tumor (`Dice / IoU`, `n = 753`)** | — | **`0,8100` / `0,7250`** | Kapabilitas Klinis Baru |
| **False Positive Mask Otak Sehat (`n = 140`)** | — | **`0,0 px`** *(dari `50.176 px`)* | Nol Halusinasi Lesi |

### 6.2 Rincian Metrik Klasifikasi per Kelas (`Multi-Task HayabusaNet`, `n = 893`)

| Kelas | Precision | Recall | F1-Score | ROC-AUC | PR-AP | Visual F1 | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`glioma`** | `98,81%` | `98,42%` | **`98,61%`** | `0,9990` | `0,9978` | `███████████████████░` | `253` |
| **`meningioma`** | `97,58%` | `98,54%` | **`98,06%`** | `0,9986` | `0,9963` | `███████████████████░` | `205` |
| **`no_tumor`** | `99,29%` | `99,29%` | **`99,29%`** | **`1,0000`** | **`0,9999`** | `████████████████████` | `140` |
| **`pituitary`** | `99,66%` | `99,32%` | **`99,49%`** | **`0,9999`** | **`0,9999`** | `████████████████████` | `295` |
| **Macro Avg** | **`98,83%`** | **`98,89%`** | **`98,86%`** | **`0,9994`** | **`0,9985`** | `████████████████████` | **`893`** |
| **Weighted Avg** | **`98,88%`** | **`98,88%`** | **`98,88%`** | — | — | `████████████████████` | **`893`** |

### 6.3 Bedah *Error Analysis* (`10` Kasus Salah & Evaluasi per Bidang Anatomi)
- **Akurasi Berdasarkan Sudut Pandang MRI:**
  - **Coronal:** `279 / 281` benar (**`99,29%`**, meningkat tajam dari `97,15%` pada *Single-Task*).
  - **Sagittal:** `278 / 281` benar (**`98,93%`**).
  - **Axial:** `326 / 331` benar (**`98,49%`**).
- **Distribusi Lengkap ke-10 Kesalahan Prediksi (`True → Predicted`):**
  - `glioma → meningioma`: **`4` citra** (lesi glioma perifer berbatas tegas yang menyerupai meningioma dural).
  - `meningioma → glioma`: **`1` citra** | `meningioma → no_tumor`: **`1` citra** | `meningioma → pituitary`: **`1` citra** (lokasi parasellar berdekatan dengan sella turcica).
  - `no_tumor → glioma`: **`1` citra** | `pituitary → glioma`: **`1` citra** | `pituitary → meningioma`: **`1` citra**.

---

## 🌍 7. Evaluasi Lintas-Dataset (`Zero-Shot` External Kaggle)

Untuk menguji ketahanan terhadap *domain shift* secara murni (*pure zero-shot*, tanpa *fine-tuning* pada data eksternal), model yang dilatih di BRISC 2027 diuji langsung pada folder `Testing/` **Kaggle Brain Tumor MRI Dataset** *(Nickparvar — benchmark utama Paper 1, `1.600` citra seimbang `400 × 4`)*.

### 7.1 Dampak Konsistensi Preprocessing (`Clean Prep` vs `Raw Resize`)

| Skenario Uji Eksternal (`n = 1.600`) | Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro ROC-AUC | Tumor → No-Tumor FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Task — Ujian 2A (`Clean Prep`)** | **`89,06%`** | **`89,46%`** | **`89,06%`** | **`88,95%`** | **`0,9709`** | **`24` kasus** *(`-56,4%` vs ST)* |
| **Multi-Task — Ujian 2B (`Raw Resize`)** | `55,50%` | `72,91%` | `55,50%` | `55,66%` | `0,8215` | Terdistorsi rasio & kontras |
| **Single-Task — Kaggle (`Clean Prep`)** | `89,62%` | `89,56%` | `89,62%` | `89,52%` | `0,9652` | `55` kasus |

> **Analisis:** Walaupun akurasi titik *Single-Task* terpaut tipis (`+0,56%`), **Multi-Task unggul pada `Macro ROC-AUC` (`0,9709` vs `0,9652`)** dan **memangkas kasus *missed tumor* (`tumor → no_tumor`) sebesar `-56,4%` (`55 → 24` kasus)**. Lonjakan **`+33,56%`** antara *Clean Prep* dan *Raw Resize* membuktikan secara empiris bahwa *Smart Crop + Square Pad + Protected CLAHE* adalah komponen krusial untuk menekan *domain shift* lintas rumah sakit.

### 7.2 Rincian Per Kelas pada *External Kaggle Clean Prep* (`n = 1.600`)

| Kelas Eksternal (`400` / kelas) | Precision | Recall | F1-Score | Analisis Domain Shift |
| :--- | :---: | :---: | :---: | :--- |
| **`pituitary`** | `98,51%` | `99,50%` | **`99,00%`** | Sangat konsisten lintas-dataset berkat posisi anatomis dasar tengkorak yang khas |
| **`meningioma`** | `82,58%` | `96,00%` | **`88,79%`** | Sensitivitas deteksi (*recall*) sangat tinggi (`96,00%`) |
| **`no_tumor`** | `92,77%` | `77,00%` | **`84,15%`** | Presisi tinggi (`92,77%`); model bersikap konservatif agar tidak melewatkan lesi |
| **`glioma`** | `83,96%` | `83,75%` | **`83,85%`** | Paling sensitif terhadap variasi sekuens/kontras kompilasi sumber Figshare & SARTAJ |

---

## <img src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f92f/512.gif" width="26" align="center" /> 8. Perbandingan Komprehensif terhadap 3 Paper Referensi

| Studi / Arsitektur | Pelatihan | Resolusi | Tugas | Params (M) | Size (MB) | FLOPs (G) | Acc In-Domain / Cross\* | Macro F1 (%) | ROC-AUC | Tumor Dice / IoU |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper 1: HayabusaNet** *(Prayogo et al., 2026)* | Scratch (Kaggle) | `224×224` | Klasifikasi | `1,319` | `5,03` | `0,810` | `98,86%` / `97,80%*` *(BRISC)* | `98,81 / 97,57*` | `0,9990` | — |
| **Paper 2: ShuffleUNet-Lite** *(Afzal & Lee, 2027)* | Scratch (Kaggle) | `128×128` | Klasifikasi *(tanpa mask)* | `1,975` | — | `0,096` | `98,97%` / `97,33%` *(Figshare)* | `98,90 / 97,00` | — | — |
| **Paper 3: Mod. IncResNetV2** *(Akhbari, 2027)* | Pretrained (Kaggle 5-Fold) | `299×299` | Klasifikasi | `56,600` | >`215` | — | `98,70%` | `98,70` | — | — |
| **Ours (CP-1): Single-Task HayabusaNet** | Scratch (BRISC) | `224×224` | Klasifikasi | **`0,945`** | **`3,60`** | `2,999` | `98,10%` / `89,62%*` *(Kaggle)* | `97,87 / 89,52*` | `0,9967 / 0,9652*` | — |
| **Ours (CP-2): Multi-Task HayabusaNet** | **Scratch (BRISC)** | **`224×224`** | **Klasifikasi + Segmentasi** | **`1,042`** | **`3,97`** | `3,480` | **`98,88%`** / `89,06%*` *(Kaggle)* | **`98,86`** / `88,95*` | **`0,9994`** / `0,9709*` | **`0,8100 / 0,7250`** |

---

## 🔬 9. Explainable AI (`XAI Fig. 12 Upgrade`), Uji Statistik, & Audit Forensik

### 9.1 Mekanisme Teknis XAI Grad-CAM Bebas Saturasi + Verifikasi Segmentasi Kuantitatif
Pada model berakurasi `~99%`, probabilitas *Softmax* sering menyentuh `1.0000` sehingga gradien langsung $\partial \hat{p}_c / \partial A^k$ meluruh mendekati nol (*softmax saturation*). Pada `Sel 6.4`, kami menerapkan dua solusi:
1. Menghitung gradien dari **log-probabilitas** $s_c = \log(\hat{p}_c + 10^{-7})$ terhadap tensor fusi **pasca-ReLU sebelum BatchNorm** (`mt_fuse_14` dan `multiscale_fusion`) sehingga aktivasi terjamin non-negatif ($A^k_{ij} \ge 0$).
2. Menyandingkan 5 panel visual untuk `glioma`, `meningioma`, dan `pituitary` pada seluruh bidang (`axial`, `coronal`, `sagittal`): **[MRI Asli] → [Ground-Truth Radiolog] → [Grad-CAM Single-Task] → [Grad-CAM Multi-Task] → [Prediksi Mask Multi-Task + Skor Dice/IoU]** (mencapai **`Dice = 0,925–0,978`**, `IoU = 0,860–0,957` pada sampel representatif).

### 9.2 Uji Signifikansi Statistik (*Exact McNemar's Test* & *95% Paired Bootstrap CI*)
Menjawab keterbatasan *Section 5.4* Paper 1 pada `893` citra uji BRISC 2027:
- **Matriks Kontingensi *Exact McNemar's Test*:** Keduanya benar = **`871`** | Keduanya salah = **`5`** | Diperbaiki Multi-Task ($n_{01}$) = **`12` citra** | Regresi Multi-Task ($n_{10}$) = **`5` citra** (`p = 0,1435`; perbaikan bersih `+7` citra atau `2,4×` lipat regresi, dengan $p \ge 0.05$ mencerminkan *ceiling effect* alami di atas akurasi `98%`).

| Metrik Evaluasi | Checkpoint 1: Single-Task (`95% CI`) | Checkpoint 2: Multi-Task (`95% CI`) | Selisih $\Delta$ (`MT - ST`, `2.000` Resamples) |
| :--- | :---: | :---: | :---: |
| **Accuracy (`n = 893`)** | `98,10% [97,09%, 98,99%]` | **`98,88% [98,10%, 99,55%]`** | **`+0,78% [-0,11%, +1,68%]`** |
| **Macro F1-Score (`n = 893`)** | `97,87% [96,81%, 98,85%]` | **`98,86% [98,05%, 99,54%]`** | **`+0,99% [-0,03%, +2,01%]`** |
| **Tumor Dice Score (`n = 753`)** | — | **`0,8100 [0,7939, 0,8251]`** | Fitur Baru |
| **Tumor IoU Score (`n = 753`)** | — | **`0,7250 [0,7070, 0,7419]`** | Fitur Baru |

### 9.3 Audit Forensik *Data Leakage* (`SHA-256` & `64-bit Perceptual dHash`)
Seluruh array pasca-*preprocessing* diaudit menggunakan **Exact Hash (`SHA-256`)** dan **64-bit Difference Hash (`dHash`, *Hamming Distance* $\le 2$)** untuk menguji pengaruh irisan MRI berdekatan (*adjacent slices*, mengingat BRISC 2027 tidak menyertakan `patient_id`) serta irisan antar-dataset publik:

| Pasangan Partisi yang Diaudit | Exact Overlap (`SHA-256`) | Near-Duplicate (`dHash ≤ 2`) | Persentase Near-Dup | Evaluasi Akurasi Ketat (*Strict*, Bebas Overlap) |
| :--- | :---: | :---: | :---: | :--- |
| **`Train ↔ Val` (BRISC 2027)** | **`0`** | `76 / 971` | `7,83%` | Bebas kebocoran citra identik 100% |
| **`Train ↔ Test` (BRISC 2027)** | **`0`** | `114 / 893` | `12,77%` | **Strict BRISC Test (`n = 779`): `98,72%`** *(hanya `-0,16%` dari `98,88%`)* |
| **`BRISC Train ↔ External Kaggle Test`** | **`84`** | `215 / 1.600` | `13,44%` | **Strict Zero-Shot Kaggle (`n = 1.385`): `87,73%` Acc / `88,34%` Macro F1** |

### 9.4 Audit *Overfitting* & Kalibrasi *Confidence* (`Best Epoch = 79 / 80`)

| Metrik pada Best Epoch (`79`) | Train (`n = 3.884`) | Validation (`n = 971`) | Official Test (`n = 893`) | Gap `Train – Val` | Gap `Val – Test` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Classification Accuracy (%)** | `99,90%` | `98,87%` | **`98,88%`** | `+1,03%` | **`-0,01%`** |
| **Classification Loss** | `0,2118` | `0,2287` | **`0,2379`** | `0,0169` | **`0,0092`** |
| **Segmentation Dice (All Images)** | `0,8957` | `0,8490` | **`0,8350`** | `0,0468` | **`0,0140`** |

- **Kalibrasi Keyakinan Prediksi (`Test Set`):** Rata-rata *Softmax confidence* pada `883` prediksi benar mencapai **`95,57%`**, sedangkan pada `10` prediksi salah turun ke **`80,40%`** (selisih kalibrasi sehat `15,17%`).

---

## ⚖️ 10. Batasan Penelitian (*Limitations*)

1. **Kompleksitas FLOPs (`3,480 GFLOPs`) & Ketiadaan `patient_id`:** Operasi konvolusi paralel resolusi `224×224` + *decoder* 4 tahap menghasilkan FLOPs lebih tinggi dibanding Paper 1 (`0,810 GFLOPs`), meskipun latensi empiris di GPU NVIDIA L4 tetap *real-time* (`5,84 ms/citra`). Selain itu, karena dataset resmi BRISC 2027 tidak menyediakan metadata `patient_id`, pembagian dilakukan pada tingkat irisan (*slice-level*) dan dimitigasi melalui pengujian **Strict Perceptual `dHash` (`98,72%`)**.
2. **Domain Shift pada Evaluasi *Zero-Shot*:** Skor *zero-shot* Kaggle (`89,06%`, *Strict* `87,73%`) tidak sebanding langsung dengan skor *in-domain* Paper 1–3 (`98,70–98,97%`) yang melatih model pada distribusi Kaggle.
3. **Daya Uji Statistik pada Rezim Akurasi `>98%`:** Dengan `n = 893` dan hanya `17` *discordant pairs*, nilai `p = 0,1435` pada McNemar dibatasi oleh *ceiling effect*, namun didukung peningkatan konsisten pada seluruh metrik klasifikasi dan segmentasi.

---

## 📁 11. Struktur Repositori, Arsip Artefak, & Cara Menjalankan

```text
Brain-Tumor-MRI-Classification/
├── assets/
│   └── mri_skull_scanner.svg                       # Animasi SVG MRI Scanner & panel telemetri metrik model
├── BRISC 2027/
│   └── brisc2027/                                  # Dataset resmi BRISC 2027 (5.757 citra MRI & 4.550 mask)
│       ├── classification_task/                    # train/ (4.864) & test/ (893) — 4 kelas tumor & sehat
│       ├── segmentation_task/                      # train/ (3.797) & test/ (753) — pasangan citra & mask
│       └── brisc2027_descriptors_*.csv / *.jsonl   # Metadata deskriptor resmi BRISC 2027
├── Brain_Tumor_Detection_Data_Preparation.ipynb    # Notebook 1: EDA 106 resolusi, deduplikasi MD5, Smart Crop + Pad + CLAHE
├── Brain_Tumor_Detection_Modeling.ipynb            # Notebook 2: Single-Task & Multi-Task HayabusaNet, XAI, Statistik, & Audit
├── .gitignore                                      # Aturan eksklusi arsip lokal & cache sementara
├── LICENSE                                         # Lisensi MIT
└── README.md                                       # Dokumentasi teknis end-to-end proyek
```

### Artefak yang Dihasilkan Otomatis ke Google Drive (`/content/drive/MyDrive/Brain_Tumor_BRISC2027/`)
- `prepared/brisc2027_img224_cropTrue_claheTrue_seed42.npz` & `_meta.json` — Bundel tensor bersih `X`, `y`, `M` (`Train=3.884`, `Val=971`, `Test=893`) dan `CLASS_WEIGHT`.
- `prepared/brisc2027_splits_seed42.csv` — Manifest lengkap *path*, label kelas, bidang anatomi (`axial`/`coronal`/`sagittal`), dan partisi akhir.
- `models/hayabusanet_multitask_img224_cropTrue_claheTrue_seed42_best.keras` — Model terbaik Keras 3 (termasuk custom layer/loss `@register_keras_serializable`).
- `results/hayabusanet_multitask_..._history.json` & `_metrics.json` — Log 80 *epoch*, *config fingerprint*, serta arsip metrik lengkap.
- `results/table2_architecture_...csv` & `table16_master_comparison_...csv` — Tabel ekspor siap pakai untuk laporan dan presentasi.

### Panduan Reproduksi di Google Colab
1. **Tahap 1 — Data Understanding & Preparation:** Jalankan [`Brain_Tumor_Detection_Data_Preparation.ipynb`](Brain_Tumor_Detection_Data_Preparation.ipynb) di Google Colab untuk mengeksekusi EDA, pembersihan 9 duplikat `Train`, *Smart Crop + Square Pad + Protected CLAHE*, dan menyimpan bundel `.npz` ke Google Drive.
2. **Tahap 2 — Multi-Task Modeling & Evaluation:** Jalankan [`Brain_Tumor_Detection_Modeling.ipynb`](Brain_Tumor_Detection_Modeling.ipynb) di Google Colab (**GPU NVIDIA L4 / A100**) melalui **Runtime → Run all**:
   - **Mode *Cache Hit* (`FORCE_RETRAIN = False`):** Memuat bobot `.keras` dari Google Drive dan menyelesaikan seluruh evaluasi dalam **±2–3 menit**.
   - **Mode Latih Ulang (`FORCE_RETRAIN = True`):** Melatih model penuh dari nol selama 80 *epoch* (**±75 menit** pada GPU L4).

---

## 📚 12. Referensi Ilmiah

1. **Prayogo, R. D., Karimah, S. A., & Nambo, H. (2026).** *HayabusaNet: Hybrid attention-based multiscale fusion CNN for accurate and efficient brain tumor classification in MRI scans*. **Expert Systems With Applications**, 331, 133135. ([GitHub Resmi](https://github.com/rizaldp/HayabusaNet))
2. **Fateh, et al. (2026).** *BRISC: Annotated dataset for brain tumor segmentation and classification*. **Scientific Data (Nature Portfolio)**, DOI: `10.1038/s41597-026-06753-y` — Rilisan Benchmark **BRISC 2027** (`briscdataset/brisc2027`).
3. **Afzal, M., & Lee, S. (2027).** *ShuffleUNet-Lite: Lightweight U-Net-Based Architecture for Brain Tumor MRI Classification*.
4. **Akhbari, M., & Nazmdeh, H. (2027).** *Modified InceptionResNetV2 for 4-Class Brain Tumor MRI Classification*.
5. **Nickparvar, M.** *Brain Tumor MRI Dataset* (`masoudnickparvar/brain-tumor-mri-dataset`, Kaggle — digunakan sebagai benchmark evaluasi *External Zero-Shot Cross-Dataset*).

---

<div align="center">
  <sub>Dikembangkan oleh <b>Roihan Saputra</b> (<a href="https://github.com/RoihansLab">@RoihansLab</a>) · Didistribusikan di bawah <a href="LICENSE">MIT License</a></sub>
</div>
