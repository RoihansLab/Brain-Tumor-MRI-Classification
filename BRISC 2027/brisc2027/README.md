# 🧠 BRISC 2: A Quantitative Descriptor Dataset for Brain Tumor Analysis Using Magnetic Resonance Imaging

### ⚠️⬇️ Please cite the original BRISC article below when using this dataset.

# 🧠 BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification

📄 **Published in:** *Scientific Data* (Nature Portfolio)  
**DOI:** [https://doi.org/10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y)

👉 **Related study:** An example application of the BRISC dataset to brain tumor segmentation and classification, with additional experiments that may serve as a reference for comparison:  
[Swin-HAFNet: A Hierarchical Multi-Task Transformer for Brain Tumor Segmentation and Classification](https://yasinrezvani.github.io/assets/pdf/Swin-HAFNet.%20A%20Hierarchical%20Multi-Task%20Transformer%20for%20Brain%20Tumor%20Segmentation%20and%20Classification.pdf)

---

## 📦 Dataset overview

BRISC 2 extends the BRISC MRI resource with curated, image-linked quantitative descriptors derived from contrast-enhanced T1-weighted MRI scans and tumor masks. It provides two-dimensional, pixel-based measurements for image-level analysis. The release also retains the classification and segmentation tasks in separate folders.

| Resource | Contents |
|---|---|
| Curated descriptor cohort | 4,550 image-mask pairs: 3,797 training and 753 test images |
| Descriptor families | 9 families represented by 18 algorithms |
| Full representation | 72 descriptor outputs |
| Compact representation | 18 predefined representative outputs |
| Text summaries | 4,550 summaries from each of two language models (9,100 in total) |

## 📁 Main files

The five files below are the primary BRISC 2 data products. The two CSV files contain the quantitative measurements; the JSON and JSONL files provide documentation and optional text representations.

| File | Description |
|---|---|
| `brisc2027_descriptors_full_72.csv` | Full descriptor table with 72 outputs and four metadata columns (`sample_id`, `split`, `tumor_label`, and `plane_label`). Each row represents one retained image. |
| `brisc2027_descriptors_compact_18.csv` | Compact table with 18 predefined representative measurements and the same four metadata columns. The representative measurements were predefined, not selected using test-set performance. |
| `brisc2027_descriptor_dictionary.json` | Machine-readable definitions and metadata for the 72 descriptor outputs, including their families, algorithms, units, calculation details, limitations, and missing-value rules. |
| `brisc2027_descriptor_summaries_gemma-e4b.jsonl` | 4,550 image-linked English descriptor summaries generated with Gemma E4B, one per retained image. |
| `brisc2027_descriptor_summaries_qwen-4b.jsonl` | 4,550 image-linked English descriptor summaries generated with Qwen 4B, one per retained image. |    

<br>   

Each text summary represents the same 18 predefined measurements included in the compact CSV. The summaries are alternative natural-language renderings of existing measurements, not additional measurements, independent annotations, or clinical reports. Use `sample_id` to link summary records to the corresponding descriptor rows.

## 🧠 Image tasks

The MRI images are organized into two task directories. Each task contains separate `train` and `test` splits:

```text
classification_task/
├── train/
└── test/

segmentation_task/
├── train/
└── test/
```

- **Classification:** MRI images organized for tumor-category classification.
- **Segmentation:** Tumor-positive MRI images and their corresponding segmentation masks.

The descriptor tables describe the curated segmentation cohort of 4,550 image-mask pairs. The classification and segmentation folders are provided as task-specific image resources; their contents should not be confused with the two descriptor CSV tables.

## 🔎 Using the descriptor files

- Use `brisc2027_descriptors_full_72.csv` for the complete quantitative representation or `brisc2027_descriptors_compact_18.csv` for the predefined compact representation.
- The four metadata fields identify each record and are not descriptor predictors. For a predictive experiment, select the intended measurement columns separately from the metadata and define the target according to the study design.
- Empty numeric cells indicate undefined or non-computable measurements; they do **not** mean zero. Fit imputation and other learned preprocessing using training data only.
- In the full table, `F02_A_sector_code` is categorical (UL=0, UR=1, DL=2, DR=3), not ordinal.
- The descriptors are two-dimensional and pixel-based. They do not represent physical tumor dimensions, 3D measurements, confirmed anatomical locations, or diagnostic conclusions.

## ⚠️ Scope and limitations

BRISC 2 is a derived descriptor resource, not a newly recruited clinical cohort or a new segmentation system. The curation establishes exact-image uniqueness under the reported audit criteria, but does not establish patient-level independence. The descriptors depend on the supplied images and masks; the accompanying technical checks and physician assessment do not establish diagnostic accuracy or clinical validity. The generated summaries provide text representations of selected numeric measurements and have not been clinically validated as radiology reports.
