# 🧠 Brain Tumor MRI Classification — HayabusaNet on BRISC 2027

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RoihansLab/Brain-Tumor-MRI-Classification/blob/main/Brain_Tumor_Detection.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.x-orange.svg)
![Dataset](https://img.shields.io/badge/Dataset-BRISC%202027-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

Klasifikasi citra MRI tumor otak ke dalam **4 kelas** (`glioma`, `meningioma`, `no_tumor`, dan `pituitary`) menggunakan arsitektur CNN ringan **HayabusaNet** (*Hybrid Attention-Based Multiscale Fusion CNN*) pada dataset **BRISC 2027**, lengkap dengan analisis *Data Understanding* mendalam serta rencana pengembangan berbasis *preprocessing* presisi dan *segmentation mask*.

---

## 📌 Latar Belakang & Tujuan Proyek
1. **Reproduksi Baseline:** Mengimplementasikan arsitektur ringan **HayabusaNet** (*from scratch*, ~1,32 juta parameter) pada dataset MRI terbaru **BRISC 2027**.
2. **Analisis Kualitas Data (EDA):** Mengidentifikasi potensi *noise*, bias resolusi, duplikat, kebocoran data, serta skala ukuran tumor dari *ground-truth mask* dokter radiologi.
3. **Peningkatan Performa (*Upgrade*):** Mengatasi celah pada metode *baseline* (khususnya kebingungan antar kelas *Meningioma* vs *Glioma*, *background* hitam dominan, dan variasi kontras) melalui *Smart Brain Cropping*, *Square Padding*, *CLAHE*, serta pemanfaatan *segmentation mask* BRISC 2027.

---

## 🗂️ Dataset — BRISC 2027
Dataset yang digunakan adalah **BRISC 2027** (`briscdataset/brisc2027`), kumpulan citra MRI T1-weighted beresolusi tinggi dari 3 sudut pandang (*Axial*, *Coronal*, *Sagittal*) yang telah diverifikasi oleh dokter radiologi dan dilengkapi *ground-truth* klasifikasi maupun *segmentation mask*.

| Kelas | Train | Test | Total |
| :--- | :---: | :---: | :---: |
| **Glioma** | 1.147 | 253 | 1.400 |
| **Meningioma** | 1.217 | 205 | 1.422 |
| **No Tumor** | 1.067 | 140 | 1.207 |
| **Pituitary** | 1.433 | 295 | 1.728 |
| **TOTAL** | **4.864** | **893** | **5.757** |

---

## 🔍 Ringkasan Temuan *Data Understanding* (EDA)
Berdasarkan eksplorasi seluruh **5.757 citra MRI** pada notebook [`Brain_Tumor_Detection.ipynb`](Brain_Tumor_Detection.ipynb):

- **Integritas & Kebocoran Data:** **0 file rusak** dan **0 kebocoran data** (*exact MD5 hash*) antara `Train` dan `Test`. Ditemukan **9 gambar duplikat** di dalam `Train` (dibersihkan pada *Data Preparation*).
- **Sudut Pandang Seimbang:** *Axial* (`1.860`), *Coronal* (`1.923`), dan *Sagittal* (`1.974`) tersebar merata di seluruh kelas.
- **Variasi Resolusi & Bias Ukuran:** Terdapat **106 variasi resolusi unik** (`174×195` hingga `1365×1427`), dengan citra memanjang (*aspect ratio* hingga `0,51`) terkonsentrasi pada kelas `no_tumor` (`187×369`).
- **Dominasi *Background* Hitam vs Ukuran Tumor:** Rata-rata **43,41%** piksel citra adalah area hitam kosong (puncaknya **82,15%** pada `meningioma`/`glioma`), sedangkan luas tumor asli dari *ground-truth mask* hanya **1,23%–2,09%** dari total gambar (rentang `0,04%` hingga `10,42%`, variasi >200× lipat).
- **Variasi Kecerahan:** Rata-rata intensitas piksel berkisar sangat lebar (`13,69`–`120,16`), dengan `glioma` cenderung paling gelap (`33,35`).

> Temuan variasi ukuran tumor >200× lipat ini secara langsung mendukung pemilihan arsitektur **Multiscale CNN** (`3×3`, `5×5`, `7×7`) pada **HayabusaNet**, sekaligus menjadi dasar penerapan *Smart Brain Contour Cropping*, *Square Padding*, dan *CLAHE*.

---

## 🏗️ Arsitektur Model — HayabusaNet
HayabusaNet terdiri dari 3 tahap utama dengan total hanya **~1,32M parameter**:

```text
Input MRI (224×224×3)
   ├── Branch 1: 5× [SepConv2D (3×3) + ReLU + MaxPool] ──┐
   ├── Branch 2: 5× [SepConv2D (5×5) + ReLU + MaxPool] ──┼─► Element-wise Add (7×7×512)
   └── Branch 3: 5× [SepConv2D (7×7) + ReLU + MaxPool] ──┘              │
                                                                        ▼
                                                     Post-Fusion Hybrid Attention
                                                 (CBAM Local + Self-Attention Global)
                                                                        │
                                                                        ▼
                                                 GAP → Dense(512) → Dropout(0.3)
                                                     → Dense(256) → Dropout(0.3)
                                                     → Softmax (4 Kelas)
```

---

## 📁 Struktur Repositori
```text
Brain-Tumor-MRI-Classification/
├── Brain_Tumor_Detection.ipynb   # Notebook utama (Google Colab GPU T4)
├── BRISC 2027/
│   └── brisc2027/
│       ├── classification_task/  # Folder train & test (4 kelas)
│       ├── segmentation_task/    # Pasangan images & masks radiolog
│       └── *.csv / *.jsonl       # Metadata & quantitative descriptors
├── LICENSE
└── README.md
```

---

## 🚀 Cara Menjalankan (Google Colab — GPU T4)
1. Klik tombol **Open in Colab** di bagian atas README ini.
2. Pilih runtime **GPU (T4)**: `Runtime → Change runtime type → T4 GPU`.
3. Jalankan sel secara berurutan — dataset **BRISC 2027** akan diunduh otomatis via `kagglehub` ke penyimpanan lokal Colab.

---

## 📈 Progres & Roadmap Proyek
- [x] **Tahap 1:** Import Library & Setup Lingkungan GPU T4 Colab
- [x] **Tahap 2:** Akuisisi Dataset BRISC 2027
- [x] **Tahap 3:** *Data Understanding* & Eksplorasi Statistik/Mask Lengkap
- [ ] **Tahap 4:** *Data Preparation* (Hapus Duplikat, *Smart Brain Cropping*, *Square Padding*, *Split Train/Val*, Augmentasi)
- [ ] **Tahap 5:** Implementasi & Pelatihan *Baseline* HayabusaNet
- [ ] **Tahap 6:** Evaluasi Metrik Keseluruhan (*Accuracy, Precision, Recall, Macro F1, Confusion Matrix, ROC-AUC, PR-AUC, Grad-CAM*)
- [ ] **Tahap 7:** Eksperimen *Upgrade* (*CLAHE* & Pemanfaatan *Segmentation Mask* BRISC 2027)

---

## 📚 Referensi
- **HayabusaNet:** Prayogo, R. D., Karimah, S. A., & Nambo, H. (2026). *HayabusaNet: Hybrid attention-based multiscale fusion CNN for accurate and efficient brain tumor classification in MRI scans*. Expert Systems With Applications, 331, 133135. ([GitHub Resmi](https://github.com/rizaldp/HayabusaNet))
- **BRISC Dataset:** Fateh, A., et al. (2026). *BRISC: Annotated dataset for brain tumor segmentation and classification*. Scientific Data (Nature Portfolio). DOI: `10.1038/s41597-026-06753-y`.
