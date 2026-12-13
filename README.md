# 🧠 Multi-Task HayabusaNet: Brain Tumor MRI Classification & Segmentation (BRISC 2027)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21%20%7C%20Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Dataset](https://img.shields.io/badge/Dataset-BRISC%202027-2ea44f)](https://www.kaggle.com/datasets/briscdataset/brisc2027)
[![Accuracy](https://img.shields.io/badge/BRISC%20Test%20Acc-98.88%25-brightgreen)](#hasil-evaluasi-utama-brisc-2027)
[![Tumor Dice](https://img.shields.io/badge/Tumor%20Dice-0.8100-blue)](#hasil-evaluasi-utama-brisc-2027)
[![Params](https://img.shields.io/badge/Parameters-1.04M%20(3.97%20MB)-orange)](#arsitektur-multi-task-hayabusanet)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[![Open Notebook 1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RoihansLab/Brain-Tumor-MRI-Classification/blob/main/Brain_Tumor_Detection.ipynb) **Notebook 1 — Data Preparation & EDA**  
[![Open Notebook 2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RoihansLab/Brain-Tumor-MRI-Classification/blob/main/Brain_Tumor_Detection_Modeling.ipynb) **Notebook 2 — Multi-Task Modeling & Evaluation**

---

## 📌 Ringkasan Proyek

Repositori ini mengembangkan dan mengevaluasi **Multi-Task HayabusaNet** — sebuah arsitektur *deep learning* ringan yang dibangun ***from scratch*** menggunakan TensorFlow/Keras untuk melakukan **klasifikasi 4 kelas tumor otak** (`glioma`, `meningioma`, `no_tumor`, `pituitary`) **sekaligus segmentasi *mask* lesi tumor tingkat piksel** pada citra MRI **BRISC 2027** (`axial`, `coronal`, `sagittal`).

Arsitektur ini merupakan **pengembangan *multi-task* yang terinspirasi dan dibandingkan langsung terhadap tiga studi referensi**:
1. **HayabusaNet** *(Prayogo et al., 2026)* — *3-Branch Multiscale CNN (`3×3`, `5×5`, `7×7`) + CBAM + Multi-Head Self-Attention*.
2. **ShuffleUNet-Lite** *(Afzal & Lee, 2027)* — arsitektur ringan berbasis U-Net *(hanya klasifikasi tanpa output mask)*.
3. **Modified InceptionResNetV2** *(Akhbari & Nazmdeh, 2027)* — pendekatan *heavyweight transfer learning* (`56,60M` parameter).

---

## ✨ Sorotan & Kontribusi Utama

- **Dwi-Tugas (*Multi-Task Learning*) Ultra-Ringkas (`1,042M` Param / `3,97 MB`):** Menambahkan *Segmentation Decoder* bergaya U-Net (`97.217` param / `9,33%`), tetapi tetap **21,0% lebih kecil dari HayabusaNet asli (`1,319M`)**, **47,2% lebih kecil dari ShuffleUNet-Lite (`1,975M`)**, dan **54× lebih ringan dari Modified InceptionResNetV2 (`56,60M`)**.
- **Akurasi & Segmentasi Presisi pada BRISC 2027 (`n = 893`):**
  - **Accuracy `98,88%`** (`Macro F1 = 98,86%`, **`Macro ROC-AUC = 0,9994`**, `Macro PR-AP = 0,9985`), melampaui *baseline Single-Task* (`98,10%`) dan benchmark BRISC Paper 1 (`97,80%`).
  - **Tumor Dice `0,8100`** (`Tumor IoU = 0,7250`) dengan **`0,0 px` *False Positive Mask*** pada seluruh `140` citra otak sehat (`no_tumor`).
- **Keamanan Klinis Lebih Tinggi (*False Negative* Turun Drastis):** Sinyal gradien dari *decoder* segmentasi menekan kesalahan klinis paling kritis (**pasien tumor diprediksi `no_tumor`**) dari **`8 → 1` kasus (`-87,5%`)** di BRISC 2027 dan dari **`55 → 24` kasus (`-56,4%`)** pada uji *zero-shot* eksternal Kaggle.
- **XAI Kuantitatif (*Fig. 12 Upgrade*):** Menutup keterbatasan Grad-CAM kualitatif pada Paper 1 dengan menyandingkan *MRI Asli*, *Ground-Truth Radiolog*, *Grad-CAM Single-Task vs Multi-Task*, dan *Predicted Segmentation Mask* + skor `Dice/IoU` kuantitatif di seluruh bidang anatomi.
- **Rigour Statistik & Audit Integritas Ilmiah:** Dilengkapi **Exact McNemar's Test**, **95% Paired Bootstrap CI (`2.000` iterasi)**, serta audit ***Data Leakage* (`SHA-256` & `dHash`) + *Overfitting*** lintas-split dan lintas-dataset (`BRISC ↔ Kaggle`).

---

## 🗂️ Dataset & Pipeline Preprocessing (Notebook 1)

Dataset utama yang digunakan adalah **BRISC 2027** (`briscdataset/brisc2027`) dengan pasangan citra MRI T1-weighted dan *ground-truth segmentation mask* dari radiolog pada 3 sudut pandang (**Axial, Coronal, Sagittal**).

| Split | Jumlah Citra Bersih | Resolusi Input | Mask Biner (`M`) | Keterangan |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | `3.884` | `224 × 224 × 1` | `{0, 1}` | 9 duplikat *exact* dalam `Train` telah dibersihkan |
| **Validation** | `971` | `224 × 224 × 1` | `{0, 1}` | *Stratified split* (`80/20` berdasarkan kelas & *view*, `SEED=42`) |
| **Test (Resmi)** | `893` | `224 × 224 × 1` | `{0, 1}` | Partisi uji resmi BRISC 2027 (tidak tersentuh saat *training*) |
| **External Test** | `1.600` | `224 × 224 × 1` | — | Kaggle Brain Tumor MRI *(Nickparvar, `400 × 4`)* untuk uji *zero-shot* |

**Pipeline Preprocessing Deterministik (identik untuk BRISC & External Test):**
1. **Smart Brain Cropping:** Deteksi kontur jaringan otak otomatis untuk membuang margin hitam berlebih.
2. **Aspect-Ratio Preserving Square Padding:** Menjaga proporsi anatomi tengkorak sebelum *resize* ke `224×224`.
3. **Background-Protected CLAHE (`clipLimit=2.0`, `tileGridSize=8×8`):** Meningkatkan kontras batas jaringan tumor tanpa menimbulkan *noise* pada latar belakang hitam.

---

## 🏗️ Arsitektur Multi-Task HayabusaNet

```mermaid
flowchart TD
    A["Input MRI 224x224x3<br/>(Smart Crop + Square Pad + CLAHE)"] --> B1["Branch 1: Conv 3x3<br/>(Tekstur Halus)"]
    A --> B2["Branch 2: Conv 5x5<br/>(Fitur Menengah)"]
    A --> B3["Branch 3: Conv 7x7<br/>(Konteks Global)"]

    B1 --> F["Multiscale Fusion (14x14)<br/>+ CBAM (Channel & Spatial Attention)<br/>+ Multi-Head Self-Attention (MHSA)"]
    B2 --> F
    B3 --> F

    F --> C["Classification Head<br/>(GAP -> Dense 128 + Dropout -> Softmax 4 Kelas)"]
    F --> D["Lightweight U-Net Decoder<br/>(4-Stage Upsampling + Skip Connections -> Sigmoid 224x224x1)"]

    B1 -. "Skip 112x112 / 56x56 / 28x28" .-> D
```

### Rincian Parameter per Komponen (*Table 2 Style*)

| Komponen Multi-Task HayabusaNet | Jumlah Parameter | Proporsi (%) |
| :--- | :---: | :---: |
| Encoder Branch 1 (`3×3`) | `185.371` | `17,79%` |
| Encoder Branch 2 (`5×5`) | `196.683` | `18,88%` |
| Encoder Branch 3 (`7×7`) | `213.651` | `20,50%` |
| Hybrid Attention (`CBAM + MHSA`) | `281.474` | `27,01%` |
| Classification Head (`4` Kelas) | `67.588` | `6,49%` |
| Segmentation Decoder (`U-Net`) | `97.217` | `9,33%` |
| **TOTAL** | **`1.041.984`** (`1,042M` / `3,97 MB`) | **`100,00%`** |

**Konfigurasi Pelatihan:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`, `clipnorm = 1.0`), *Cosine/ReduceLR Schedule*, `80` *epochs* (*Best Epoch* `79`, `75,34` menit di **NVIDIA L4 GPU**), *Composite Loss* = `1.0 × CategoricalCrossentropy(label_smoothing=0.05)` + `0.5 × (BCE + Dice Loss)`.

---

## 📊 Hasil Evaluasi Utama (BRISC 2027)

### 1. Performa Klasifikasi per Kelas (`Test Set`, `n = 893`)

| Kelas | Precision | Recall | F1-Score | ROC-AUC | PR-AP | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `glioma` | `98,81%` | `98,42%` | `98,61%` | `0,9990` | `0,9978` | `253` |
| `meningioma` | `97,58%` | `98,54%` | `98,06%` | `0,9986` | `0,9963` | `205` |
| `no_tumor` | `99,29%` | `99,29%` | `99,29%` | **`1,0000`** | **`0,9999`** | `140` |
| `pituitary` | `99,66%` | `99,32%` | `99,49%` | **`0,9999`** | **`0,9999`** | `295` |
| **Macro Avg / Global** | **`98,83%`** | **`98,89%`** | **`98,86%`** | **`0,9994`** | **`0,9985`** | **`893`** |

- **Akurasi Global:** **`98,88%`** (`883 / 893` benar; hanya `10` kesalahan total).
- **Akurasi per Sudut Pandang MRI:** `coronal = 99,29%` (`279/281`), `sagittal = 98,93%` (`278/281`), `axial = 98,49%` (`326/331`).
- **Metrik Segmentasi:** **Tumor Dice = `0,8100`** (`95% CI: [0,7939, 0,8251]`), **Tumor IoU = `0,7250`** (`95% CI: [0,7070, 0,7419]`), **No-Tumor FP Mask = `0,0 px`** (dari `50.176 px`).

### 2. Perbandingan Akhir terhadap 3 Paper Referensi (*Table 16 Style*)

| Studi / Model | Dataset Uji | Tugas | Params (M) | FLOPs (G) | Acc (%) | Macro F1 (%) | ROC-AUC | Tumor Dice / IoU |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper 1 — HayabusaNet** *(Prayogo et al., 2026)* | Kaggle (In) / BRISC (Cross\*) | Klasifikasi | `1,319` | `0,810` | `98,86 / 97,80*` | `98,81 / 97,57*` | `0,9990` | — |
| **Paper 2 — ShuffleUNet-Lite** *(Afzal & Lee, 2027)* | Kaggle (`128²`) / Figshare | Klasifikasi *(tanpa mask)* | `1,975` | `0,096` | `98,97 / 97,33` | `98,90 / 97,00` | — | — |
| **Paper 3 — Mod. InceptionResNetV2** *(Akhbari, 2027)* | Kaggle (5-Fold CV) | Klasifikasi | `56,600` | — | `98,70` | `98,70` | — | — |
| **Ours (Checkpoint 1)** — Single-Task HayabusaNet | BRISC (In) / Kaggle (Zero-Shot\*) | Klasifikasi | `0,945` | `2,999` | `98,10 / 89,62*` | `97,87 / 89,52*` | `0,9967 / 0,9652*` | — |
| **Ours (Checkpoint 2) — Multi-Task HayabusaNet** | **BRISC (In) / Kaggle (Zero-Shot\*)** | **Klasifikasi + Segmentasi** | **`1,042`** | `3,480` | **`98,88 / 89,06*`** | **`98,86 / 88,95*`** | **`0,9994 / 0,9709*`** | **`0,8100 / 0,7250`** |

> **Catatan:** `*` menandakan evaluasi *cross-dataset zero-shot* (tanpa pelatihan/fine-tuning pada dataset uji). Latensi inferensi **Multi-Task HayabusaNet** pada GPU NVIDIA L4 (`batch=1`, `@tf.function`) adalah **`~5,8–5,9 ms/citra`** (`Single-Task: ~4,9 ms/citra`).

### 3. External Cross-Dataset *Zero-Shot* (Dataset Paper Kaggle, `n = 1.600`)

| Mode Preprocessing Input | Accuracy | Macro F1 | Macro ROC-AUC | False Negative (`Tumor → No-Tumor`) |
| :--- | :---: | :---: | :---: | :---: |
| **Clean Prep** *(Smart Crop + Square Pad + CLAHE)* | **`89,06%`** | **`88,95%`** | **`0,9709`** | **`24` kasus** *(turun `-56,4%` dari `55` di Single-Task)* |
| **Raw Resize** *(Tanpa Preprocessing Notebook 1)* | `55,50%` | `51,29%` | `0,8425` | — |

---

## 🔬 Uji Statistik & Audit Integritas Ilmiah (*Leakage* & *Overfitting*)

| Audit | Hasil Terukur | Kesimpulan |
| :--- | :--- | :--- |
| **Exact McNemar's Test** (`n = 893`) | `n01 = 12` diperbaiki vs `n10 = 5` regresi (`p = 0,1435`) | Arah perbaikan positif konsisten (`>2×` lebih banyak perbaikan; `p ≥ 0,05` alami karena *ceiling effect* `>98%`) |
| **95% Bootstrap CI** (`2.000` iterasi) | Acc `98,88% [98,10%, 99,55%]` · Dice `0,8100 [0,7939, 0,8251]` | Estimasi stabil dengan interval kepercayaan sempit |
| **Audit *Overfitting*** (Best Epoch `79`) | Acc `Train 99,90% / Val 98,87% / Test 98,88%` (**Gap `Val–Test = -0,01%`**) | Bebas *overfitting* — generalisasi `Val` ke `Test` sangat konsisten |
| **Kalibrasi *Confidence*** (`Test Set`) | Prediksi Benar (`883`): **`95,57%`** vs Salah (`10`): **`80,40%`** | Model tidak *overconfident* pada kasus sulit |
| **Data Leakage BRISC 2027** | **`0` *exact overlap* (`SHA-256`)** pada `Train ↔ Val` & `Train ↔ Test` | Tidak ada kebocoran citra identik; **Strict BRISC (`n = 779`, bebas `114` *near-dup* `dHash ≤ 2`) tetap `98,72%`** |
| **Cross-Dataset Leakage** (`BRISC ↔ Kaggle`) | Terdeteksi `84` *exact* & `215` (`13,44%`) *near-dup* | **Strict Zero-Shot Kaggle (`n = 1.385`, bebas `215` overlap) tetap kokoh di `87,73%` Acc / `88,34%` Macro F1** |

---

## 📁 Struktur Repositori

```text
Brain-Tumor-MRI-Classification/
├── Brain_Tumor_Detection.ipynb             # Notebook 1: EDA, pembersihan duplikat, Smart Crop + CLAHE, ekspor .npz/.json/.csv
├── Brain_Tumor_Detection_Modeling.ipynb    # Notebook 2: Multi-Task HayabusaNet, training cache-aware, XAI, uji statistik & audit
├── LICENSE                                 # Lisensi MIT
└── README.md                               # Dokumentasi proyek
```

---

## 🚀 Cara Menjalankan (Google Colab)

Proyek ini dirancang modular dan *reproducible* di **Google Colab (GPU NVIDIA L4 / A100)** dengan mekanisme ***config-fingerprinted caching*** di Google Drive:

1. **Jalankan Notebook 1 — Data Preparation:**
   Buka [`Brain_Tumor_Detection.ipynb`](Brain_Tumor_Detection.ipynb) di Colab untuk mengunduh **BRISC 2027**, menjalankan EDA, membersihkan 9 duplikat `Train`, menerapkan *Smart Crop + Square Pad + CLAHE*, lalu menyimpan bundel siap latih (`brisc2027_img224_cropTrue_claheTrue_seed42.npz`, `_meta.json`, dan `brisc2027_splits_seed42.csv`) ke Google Drive.
2. **Jalankan Notebook 2 — Modeling & Evaluasi:**
   Buka [`Brain_Tumor_Detection_Modeling.ipynb`](Brain_Tumor_Detection_Modeling.ipynb) di Colab (**Runtime → Change runtime type → L4 GPU**), lalu pilih **Runtime → Run all**.
   - Jika bobot terbaik (`hayabusanet_multitask_img224_cropTrue_claheTrue_seed42_best.keras`) dan *config fingerprint* sudah tersimpan di Google Drive, pelatihan dilewati otomatis (*cache hit*) dan seluruh evaluasi selesai dalam **~2–3 menit**.
   - Jika ada *hyperparameter* yang diubah, sistem otomatis melatih ulang dan memperbarui *cache*.

---

## ⚖️ Catatan Transparansi Ilmiah (*Limitations*)

- **Kompleksitas FLOPs (`3,480 GFLOPs`):** Lebih tinggi dibanding HayabusaNet Paper 1 (`0,810 GFLOPs`) dan ShuffleUNet-Lite (`0,096 GFLOPs`) karena komputasi konvolusi paralel `224×224` dan *decoder* segmentasi 4 tahap; namun eksekusi empiris di GPU L4 tetap *real-time* (`~5,8–5,9 ms/citra`).
- **Domain Shift Lintas-Dataset:** Perbandingan *zero-shot* Kaggle (`89,06%`, *Strict* `87,73%`) terhadap skor *in-domain* Kaggle Paper 1–3 (`98,70–98,97%`) tidak bersifat *apple-to-apple* karena perbedaan distribusi domain dan ketiadaan *fine-tuning* pada dataset Kaggle.
- **Ceiling Effect Uji Statistik:** Nilai `p = 0,1435` pada McNemar mencerminkan keterbatasan daya uji pada `n = 893` ketika kedua model sudah melampaui akurasi `98%`.

---

## 📚 Referensi

1. **BRISC 2027 Dataset:** *Brain Tumor MRI Classification & Segmentation Dataset* (`briscdataset/brisc2027`).
2. **Prayogo, R. D., et al. (2026):** *HayabusaNet: Lightweight Multi-Scale Convolutional Neural Network with Hybrid Attention (CBAM + MHSA) for Brain Tumor MRI Classification*.
3. **Afzal, M., & Lee, S. (2027):** *ShuffleUNet-Lite: Lightweight U-Net-Based Architecture for Brain Tumor MRI Classification*.
4. **Akhbari, M., & Nazmdeh, H. (2027):** *Modified InceptionResNetV2 for 4-Class Brain Tumor MRI Classification*.
5. **Nickparvar, M.:** *Brain Tumor MRI Dataset* (Kaggle — digunakan sebagai *External Cross-Dataset Zero-Shot Benchmark*).

---

## 📄 Lisensi & Penulis

Didistribusikan di bawah **MIT License** — lihat berkas [LICENSE](LICENSE) untuk detail lengkap.  
Dikembangkan oleh **Roihan Saputra** ([@RoihansLab](https://github.com/RoihansLab)).
