<div align="center">

<!-- Animated Waving Medical Header -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:070d19,50:0369a1,100:06b6d4&height=205&section=header&text=Multi-Task%20HayabusaNet&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=35&desc=Brain%20Tumor%20MRI%20Classification%20%2B%20Pixel-Wise%20Tumor%20Segmentation%20(BRISC%202027)&descAlignY=57&descSize=15" width="100%" alt="Header Banner" />

<!-- Animated Radiology Terminal Typewriter -->
<a href="https://github.com/RoihansLab/Brain-Tumor-MRI-Classification">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=17&duration=3000&pause=900&color=22D3EE&center=true&vCenter=true&width=820&height=42&lines=%5BMRI-SCAN%5D+Initializing+Multi-Task+HayabusaNet+(1.04M+Params+%7C+3.97+MB)...;%5BDIAGNOSIS%5D+4-Class+Brain+Tumor+MRI+Accuracy+%3A+98.88%25+(ROC-AUC+0.9994);%5BU-NET+SEG%5D+Tumor+Dice+0.8100+%7C+Healthy+Brain+False+Positive+%3A+0.0+px!;%5BCLINICAL%5D+Missed+Tumor+False+Negatives+Slashed+by+-87.5%25+(8+-%3E+1)!" alt="Typing SVG" />
</a>

<br/>

<!-- Shields Badges -->
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21%20%7C%20Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Dataset](https://img.shields.io/badge/Dataset-BRISC%202027-10b981?style=for-the-badge)](https://www.kaggle.com/datasets/briscdataset/brisc2027)
[![License](https://img.shields.io/badge/License-MIT-f59e0b?style=for-the-badge)](LICENSE)

[![Open Notebook 1 in Colab](https://img.shields.io/badge/Colab_1-Data_Prep_%26_Smart_Crop-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/RoihansLab/Brain-Tumor-MRI-Classification/blob/main/Brain_Tumor_Detection.ipynb)
[![Open Notebook 2 in Colab](https://img.shields.io/badge/Colab_2-Multi--Task_HayabusaNet-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/RoihansLab/Brain-Tumor-MRI-Classification/blob/main/Brain_Tumor_Detection_Modeling.ipynb)

<br/>

<!-- Custom Animated Skull & Brain Tumor MRI Laser Scanner HUD -->
<img src="assets/mri_skull_scanner.svg" width="100%" alt="Animated MRI Skull & Brain Tumor Scanner HUD" />

</div>

---

## <img src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f480/512.gif" width="28" align="center" /> Catatan "Dokter AI" — Kenapa Model Ini Dibuat?

> **Masalah di 3 Paper Referensi:**  
> Kebanyakan model MRI otak cuma bilang *"Ada tumor nih!"* sambil nunjuk samar-samar pakai senter *Grad-CAM* (atau pakai model raksasa `56,6 Juta` parameter yang beratnya minta ampun). Bahkan ada yang namanya **U-Net**, tapi dipakai klasifikasi doang tanpa ngegambar *mask* tumornya! 😭
>
> **Solusi Kita (`Multi-Task HayabusaNet`):**  
> Dibangun ***100% from scratch*** (tanpa pinjam *backbone* ImageNet!), model ini menggabungkan **3 mata konvolusi *multiscale* (`3×3`, `5×5`, `7×7`) + *Hybrid Attention* (`CBAM + MHSA`)** dengan **pisau bedah *Lightweight U-Net Decoder***. Hasilnya? Sekali *scan* (`~5,8 ms`), dia **menebak jenis tumornya (`98,88%`)** SEKALIGUS **melingkari batas piksel lesinya (`Dice 0,8100`)** — dan **0,0 piksel** salah gambar di otak orang sehat!

Arsitektur ini merupakan pengembangan dwi-tugas (*multi-task upgrade*) yang terinspirasi dan dibandingkan langsung terhadap 3 studi utama:
1. **HayabusaNet** *(Prayogo et al., 2026)* — *3-Branch Multiscale CNN + CBAM + Multi-Head Self-Attention*.
2. **ShuffleUNet-Lite** *(Afzal & Lee, 2027)* — arsitektur ringan berbasis U-Net *(hanya klasifikasi tanpa output mask)*.
3. **Modified InceptionResNetV2** *(Akhbari & Nazmdeh, 2027)* — *heavyweight transfer learning* (`56,60M` parameter).

---

## <img src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f92f/512.gif" width="28" align="center" /> Apa Saja yang Berhasil Melampaui Paper?

| Pemeriksaan Medis | Paper 1 *(HayabusaNet)* | Paper 2 *(ShuffleUNet-Lite)* | Paper 3 *(Mod. IncResNetV2)* | **Ours: Multi-Task HayabusaNet** | Vonis Klinis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Skill Klinis** | Klasifikasi saja | Klasifikasi saja | Klasifikasi saja | **Klasifikasi + Segmentasi Piksel** | 🩺 **Satu-satunya model Dwi-Tugas** |
| **Akurasi BRISC / In-Domain** | `97,80%*` / `98,86%` | `97,33%` / `98,97%` | `98,70%` | **`98,88%`** *(Strict: `98,72%`)* | 🔥 **`+1,08%` di BRISC & > Paper 1 & 3** |
| **Macro F1-Score** | `97,57%*` / `98,81%` | `97,00%` / `98,90%` | `98,70%` | **`98,86%`** | 🎯 **Seimbang di seluruh 4 kelas** |
| **Macro ROC-AUC** | `0,9990` | — | — | **`0,9994`** *(`no_tumor = 1,0000`)* | 📈 **Separabilitas nyaris sempurna** |
| **Presisi Mask Tumor (`Dice / IoU`)** | — | — | — | **`0,8100` / `0,7250`** | 🧠 **Kontur tumor terukur kuantitatif** |
| **Halusinasi di Otak Sehat (`FP`)** | — | — | — | **`0,0 px`** *(dari `50.176 px`)* | 🛡️ **Nol tumor palsu di `140` otak sehat** |
| **Berat Badan Model (`Params`)** | `1,319M` (`5,03 MB`) | `1,975M` | `56,600M` | **`1,042M` (`3,97 MB`)** | 🪶 **`-21%` vs P1 · `-47%` vs P2 · `54×` vs P3** |
| **XAI & Audit Forensik** | Grad-CAM saja | — | — | **Grad-CAM + Mask + McNemar + SHA256/dHash** | 🔬 **Bebas *leakage* & bebas *overfitting*** |

> `*` = Skor *cross-dataset* BRISC yang dilaporkan pada Paper 1.

---

## <img src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f916/512.gif" width="28" align="center" /> Anatomi Otak Buatan (`Multi-Task HayabusaNet`)

```mermaid
flowchart TD
    A["💀 Input MRI 224x224x3<br/>(Smart Brain Crop + Square Pad + Protected CLAHE)"] --> B1["🔬 Branch 1: Conv 3x3<br/>(Tekstur Mikro Lesi)"]
    A --> B2["🧬 Branch 2: Conv 5x5<br/>(Morfologi Menengah)"]
    A --> B3["🧠 Branch 3: Conv 7x7<br/>(Konteks Anatomi Global)"]

    B1 --> F["⚡ Multiscale Fusion (14x14)<br/>+ CBAM (Channel & Spatial) + Multi-Head Self-Attention"]
    B2 --> F
    B3 --> F

    F --> C["🏷️ Classification Head<br/>GAP -> Dense 128 -> Softmax 4 Kelas"]
    F --> D["🎯 Lightweight U-Net Decoder<br/>4-Stage Upsampling + Skip -> Sigmoid Mask 224x224x1"]

    B1 -. "Skip Connections (112² / 56² / 28²)" .-> D

    style A fill:#0f172a,stroke:#38bdf8,color:#f8fafc,stroke-width:2px
    style F fill:#1e1b4b,stroke:#c084fc,color:#f8fafc,stroke-width:2px
    style C fill:#064e3b,stroke:#34d399,color:#f8fafc,stroke-width:2px
    style D fill:#4c0519,stroke:#fb7185,color:#f8fafc,stroke-width:2px
```

<details>
<summary>🦴 <b>Klik untuk membedah Rincian Parameter per Organ Arsitektur (Table 2 — Total 1.041.984 Param)</b></summary>
<br/>

| Organ / Komponen Arsitektur | Jumlah Parameter | Porsi Otak (%) | Fungsi Medis |
| :--- | :---: | :---: | :--- |
| **Encoder Branch 1 (`3×3`)** | `185.371` | `17,79%` | Menangkap tepi halus lesi + pemasok *skip connections* |
| **Encoder Branch 2 (`5×5`)** | `196.683` | `18,88%` | Menangkap struktur jaringan tumor skala menengah |
| **Encoder Branch 3 (`7×7`)** | `213.651` | `20,50%` | Memetakan posisi tumor terhadap rongga tengkorak |
| **Hybrid Attention (`CBAM + MHSA`)** | `281.474` | `27,01%` | Menyaring saluran penting & relasi jarak jauh antar-lobus |
| **Classification Head (`4` Kelas)** | `67.588` | `6,49%` | Keputusan akhir `glioma` / `meningioma` / `no_tumor` / `pituitary` |
| **Segmentation Decoder (`U-Net`)** | `97.217` | **`9,33%`** | Menggambar peta *mask* piksel `224×224×1` dengan *overhead* super hemat! |
| **TOTAL** | **`1.041.984`** (`3,97 MB`) | **`100,00%`** | `AdamW` + `CCE (label_smoothing=0.05)` + `0.5 × (BCE + Dice Loss)` |

</details>

---

## <img src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f3c6/512.gif" width="28" align="center" /> Rapor Diagnosis Klinis (`BRISC 2027` & `Zero-Shot Kaggle`)

### 1. Rapor 4 Kelas pada `Test Set` Resmi BRISC 2027 (`n = 893`)

| Diagnosis Kelas | Precision | Recall | F1-Score | ROC-AUC | Visual F1 Bar | Sampel Uji |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| 🦠 **Glioma** | `98,81%` | `98,42%` | **`98,61%`** | `0,9990` | `███████████████████░` | `253` |
| 🧠 **Meningioma** | `97,58%` | `98,54%` | **`98,06%`** | `0,9986` | `███████████████████░` | `205` |
| 💚 **No Tumor (Sehat)** | `99,29%` | `99,29%` | **`99,29%`** | **`1,0000`** | `████████████████████` | `140` |
| 🔬 **Pituitary** | `99,66%` | `99,32%` | **`99,49%`** | **`0,9999`** | `████████████████████` | `295` |
| **RATA-RATA (MACRO)** | **`98,83%`** | **`98,89%`** | **`98,86%`** | **`0,9994`** | `████████████████████` **`98,88%` Acc** | **`893`** |

- **Tangguh di Semua Potongan Tengkorak:** `Coronal 99,29%` (`279/281`) · `Sagittal 98,93%` (`278/281`) · `Axial 98,49%` (`326/331`).
- **Efek Penyelamat Nyawa (*False Negative* Turun Tajam):** Kasus fatal `meningioma → no_tumor` (pasien tumor dibilang sehat!) turun dari **`8` kasus** (*Single-Task*) menjadi tinggal **`1` kasus (`-87,5%`)** setelah dibantu *decoder* segmentasi!

### 2. Ujian Lintas-Rumah Sakit (*Zero-Shot* ke Dataset Paper Kaggle — `1.600` Citra Tanpa Latih Ulang!)

| Perlakuan Citra Eksternal (`400 × 4` Kelas) | Accuracy | Macro F1 | Macro ROC-AUC | Pasien Tumor Terlewat (`Tumor → No-Tumor`) |
| :--- | :---: | :---: | :---: | :---: |
| ✨ **Clean Prep** *(Smart Crop + Square Pad + CLAHE)* | **`89,06%`** | **`88,95%`** | **`0,9709`** | **`24` kasus** *(turun `-56,4%` dari `55` di Single-Task!)* |
| 😵 **Raw Resize** *(Asal gepeng ke `224×224`)* | `55,50%` | `51,29%` | `0,8425` | Anjlok karena tengkorak gepeng & kontras beda domain |

<details>
<summary>🧪 <b>Klik untuk buka Hasil Forensik Anti-Curang (Data Leakage SHA-256 + dHash, Overfitting, & Uji Statistik)</b></summary>
<br/>

1. **Audit Kebocoran Data (*Data Leakage*):**
   - **`0` *Exact Overlap* (`SHA-256`)** antara `Train ↔ Val` maupun `Train ↔ Test` di BRISC 2027 (setelah 9 duplikat internal `Train` disapu bersih di Notebook 1).
   - **Strict Perceptual Test (`dHash Hamming ≤ 2`):** Bahkan setelah `114` irisan MRI yang mirip secara perseptual disisihkan, akurasi **Strict BRISC (`n = 779`)** tetap **`98,72%`** (cuma bergeser `-0,16%`!).
   - **Temuan Mengejutkan Lintas-Dataset (`BRISC ↔ Kaggle`):** Audit kami menemukan `84` citra identik dan `215` (`13,44%`) *near-duplicate* tersembunyi antara BRISC Train dan Kaggle Testing! Setelah seluruh `215` citra itu dibuang, **Strict Zero-Shot Kaggle (`n = 1.385`)** tetap kokoh di **`87,73%` Acc / `88,34%` Macro F1**.
2. **Audit *Overfitting* (Best Epoch `79/80`):**
   - *Accuracy*: `Train 99,90%` | `Val 98,87%` | `Test 98,88%` → **Gap `Val–Test = -0,01%`** (murni belajar, bukan menghafal!).
   - *Kalibrasi Confidence*: Rata-rata keyakinan saat prediksi benar (`n = 883`) **`95,57%`** vs saat salah (`n = 10`) **`80,40%`**.
3. **Uji Statistik Formal (*Menutup Gap Section 5.4 Paper 1*):**
   - **Exact McNemar's Test:** Multi-Task memperbaiki **`12` citra** salah milik Single-Task vs hanya `5` regresi (`p = 0,1435` akibat *ceiling effect* alami di atas `98%`).
   - **95% Bootstrap CI (`2.000` iterasi):** Accuracy `98,88% [98,10%, 99,55%]` · Macro F1 `98,86% [98,05%, 99,54%]` · Tumor Dice `0,8100 [0,7939, 0,8251]` · Tumor IoU `0,7250 [0,7070, 0,7419]`.

</details>

<details>
<summary>⚖️ <b>Klik untuk buka Catatan Kejujuran Ilmiah (Fair Limitations)</b></summary>
<br/>

- **FLOPs (`3,480 GFLOPs`):** Lebih tinggi dari HayabusaNet Paper 1 (`0,810 GFLOPs`) dan ShuffleUNet-Lite (`0,096 GFLOPs`) karena 3 cabang konvolusi paralel resolusi `224×224` + *decoder* segmentasi 4 tahap; namun di GPU NVIDIA L4 tetap ngebut **`~5,8–5,9 ms/citra`**.
- **Zero-Shot vs In-Domain Kaggle:** Skor *zero-shot* Kaggle (`89,06%`) tidak bisa disamakan langsung (*apple-to-orange*) dengan skor `~98,8%` pada Paper 1–3 yang memang dilatih memakai data Kaggle (*in-domain*).
- **Daya Uji McNemar:** Pada akurasi `>98%` dengan `n = 893`, selisih kasus berbeda (*discordant pairs*) sangat sedikit (`17` citra) sehingga `p = 0,1435` belum melewati ambang `0,05`.

</details>

---

## 🧰 Isi Tas Medis (Struktur Repo & Cara Menjalankan)

```text
Brain-Tumor-MRI-Classification/
├── assets/
│   └── mri_skull_scanner.svg               # Animasi SVG Tengkorak + MRI Laser Scanner + Live EKG
├── Brain_Tumor_Detection.ipynb             # Notebook 1: EDA, sapu duplikat, Smart Crop + Square Pad + CLAHE
├── Brain_Tumor_Detection_Modeling.ipynb    # Notebook 2: Multi-Task HayabusaNet, XAI Fig.12, Statistik & Audit
├── LICENSE                                 # Lisensi MIT
└── README.md                               # Rekam medis utama proyek ini
```

1. **Tahap Pre-Operasi (`Notebook 1`):** Jalankan [`Brain_Tumor_Detection.ipynb`](Brain_Tumor_Detection.ipynb) di Google Colab untuk memproses dataset **BRISC 2027** menjadi bundel bersih `.npz` di Google Drive.
2. **Tahap Operasi Utama (`Notebook 2`):** Buka [`Brain_Tumor_Detection_Modeling.ipynb`](Brain_Tumor_Detection_Modeling.ipynb) di Google Colab (**GPU L4 / A100**) lalu klik **Runtime → Run all**. Berkat ***Config-Fingerprinted Drive Caching***, kalau belum ada parameter yang diubah maka model langsung di-*load* dari *cache* dalam hitungan detik tanpa *training* ulang 75 menit!

---

## 📚 Referensi Ilmiah

1. **BRISC 2027:** *Brain Tumor MRI Classification & Segmentation Benchmark* (`briscdataset/brisc2027`).
2. **Prayogo, R. D., et al. (2026):** *HayabusaNet: Lightweight Multi-Scale CNN with Hybrid Attention (CBAM + MHSA) for Brain Tumor MRI Classification*.
3. **Afzal, M., & Lee, S. (2027):** *ShuffleUNet-Lite: Lightweight U-Net-Based Architecture for Brain Tumor MRI Classification*.
4. **Akhbari, M., & Nazmdeh, H. (2027):** *Modified InceptionResNetV2 for 4-Class Brain Tumor MRI Classification*.
5. **Nickparvar, M.:** *Brain Tumor MRI Dataset* (Kaggle — *External Zero-Shot Cross-Dataset Evaluation*).

---

<div align="center">

Dikembangkan dengan kopi, TensorFlow, dan semangat anti-*vibe-coding* oleh **Roihan Saputra** ([@RoihansLab](https://github.com/RoihansLab)) · **MIT License**

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:06b6d4,50:0369a1,100:070d19&height=115&section=footer" width="100%" alt="Footer Banner" />

</div>
