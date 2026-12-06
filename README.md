# SmearScope: Red Blood Cell Morphology Classification & Malaria Peripheral Blood Smear 

[![Open RBC Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/synatkeamsk/rbc-morphology/blob/main/notebooks/colab_train.ipynb)
[![Open Malaria Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/synatkeamsk/rbc-morphology/blob/main/notebooks/colab_train_malaria.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Deploy-005CED.svg)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A hardware-agnostic, software-only computer vision framework for automated **Red Blood Cell (RBC) morphology classification** and **thin-smear Malaria screening** from peripheral blood smear (PBS) microscopy images.

> ⚠️ **Research Use Only:** SmearScope is built for laboratory validation and research testing. It is not cleared for standalone clinical diagnosis.

---

## 🎯 Clinical Motivation & System Capabilities

Manual peripheral blood smear microscopy is time-consuming and subject to inter-observer variability, while commercial slide scanners require dedicated proprietary hardware. **SmearScope** works with standard microscope cameras, public smear datasets, or smartphone eyepiece adapters:

* **Full-Smear Auto-Cropper (`app/cropper.py`):** Background-normalized RBC segmentation, central-pallor hole filling, distance-transform clump splitting, border-cell removal, and relative WBC filtering.
* **Cross-Microscope Stain & Phone Adaptation:** Two-point `LAB` stain normalization to match Chula-RBC-12 colors, plus a **Phone / Eyepiece Converter** that removes circular black eyepiece borders, flattens radial illumination hotspots, and rescales RBCs to Chula’s `~42 px` cell diameter.
* **12-Class RBC Morphology Classifier (`v05_leakage_free`):** `ConvNeXt-Nano` backbone trained with slide-level leakage-free splitting.
* **Dual-Head Malaria Screener (`malaria_v01`):** Parallel `ConvNeXt-Nano` model predicting *Plasmodium* species and parasite form stage simultaneously, computing estimated **% Parasitemia** and flagging suspects for rapid human review.
* **Multi-Field Case Mode & Lab UI (`app/streamlit_app.py`):** Upload one or multiple smear fields, inspect annotated overlays and per-class crop galleries, and export cell-level CSV reports using lightweight CPU **ONNX Runtime** inference.

---

## 🔬 Supported RBC Morphology Variants (12 Classes)

SmearScope classifies RBC patches into **12 morphological categories** based on the [Chula-RBC-12 Dataset](https://github.com/Chula-PIC-Lab/Chula-RBC-12-Dataset):

| Morphological Class | Sample | Clinical Description | Associated Conditions |
| :--- | :---: | :--- | :--- |
| **Normal (Discocyte)** | <img src="docs/assets/normal.png" width="70"/> | Biconcave disc with central pallor (~1/3 diameter) | Healthy baseline |
| **Schistocyte** | <img src="docs/assets/schistocyte.png" width="70"/> | Fragmented, jagged erythrocyte | Thrombotic Microangiopathy (TTP/HUS), DIC |
| **Teardrop (Dacrocyte)** | <img src="docs/assets/teardrop.png" width="70"/> | Tapered, pear- or drop-shaped cell | Primary Myelofibrosis, Marrow Infiltration |
| **Burr Cell (Echinocyte)** | <img src="docs/assets/burr_cell.png" width="70"/> | Crenated cell with short, uniform membrane projections | Uremia, Chronic Kidney Disease, Artifact |
| **Spherocyte** | <img src="docs/assets/spherocyte.png" width="70"/> | Dense, spherical cell lacking central pallor | Hereditary Spherocytosis, Autoimmune Hemolytic Anemia |
| **Target Cell** | <img src="docs/assets/target_cell.png" width="70"/> | "Bullseye" pattern with central hemoglobin distribution | Hemoglobinopathies (Thalassemia, HbC), Liver Disease |
| **Ovalocyte** | <img src="docs/assets/ovalocyte.png" width="70"/> | Egg-shaped / oval erythrocyte | Megaloblastic Anemia, Myelodysplasia |
| **Elliptocyte** | <img src="docs/assets/elliptocyte.png" width="70"/> | Elongated, rod-like erythrocyte | Hereditary Elliptocytosis, Severe Iron Deficiency |
| **Stomatocyte** | <img src="docs/assets/stomatocyte.png" width="70"/> | Slit-like, "mouth-shaped" central pallor | Hereditary Stomatocytosis, Alcoholism |
| **Microcyte** | <img src="docs/assets/microcyte.png" width="70"/> | Abnormally small red blood cell (< 6 µm) | Iron Deficiency Anemia, Thalassemia Minor |
| **Macrocyte** | <img src="docs/assets/macrocyte.png" width="70"/> | Abnormally large red blood cell (> 8 µm) | Vitamin B12 / Folate Deficiency, Liver Disease |
| **Hypochromia** | <img src="docs/assets/hypochromia.png" width="70"/> | Pale cell with central pallor > 1/3 diameter | Chronic Iron Deficiency Anemia |

---

## 🦟 Thin-Smear Malaria Screening (Dual-Head Model)

`malaria_v01` runs alongside the RBC morphology classifier on natural Giemsa-color cell crops (`~1.4×` cell diameter):

* **Species Head:** `falciparum`, `vivax`, `uninfected` *(taxonomy also reserves `ovale` and `malariae` when MP-IDB is enabled)*
* **Form Stage Head:** `ring`, `trophozoite`, `schizont`, `gametocyte`, `uninfected`
* **Training Sources:** [Broad BBBC041 (*P. vivax*)](https://bbbc.broadinstitute.org/BBBC041), [NIH / NLM Malaria Cell Images](https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip) (with smear-plasma background augmentation), and optional [MP-IDB](https://www.kaggle.com/datasets/andrealoddo/mpidb-malaria-parasite-image-database).

---

## 📊 Leakage-Free Validation Benchmarks

All splits use **`StratifiedGroupKFold`** grouped by `slide_id` / `patient_id` (**zero slide overlap** between training and validation).

### 1. RBC Morphology (`v05_leakage_free`)
* **Dataset Split:** 490 training slides (17,282 cells) | 131 unseen validation slides (4,640 cells)
* **Overall Accuracy:** **91.03%** | **Macro-F1:** **87.41%** | **Weighted-F1:** **90.89%**

<p align="center">
  <img src="model_training/v05_leakage_free/confusion_matrix_leakage_free.png" width="650"/>
</p>

### 2. Thin-Smear Malaria (`malaria_v01`, BBBC041 + NIH)
* **Species Validation Accuracy:** **97.41%** (`n = 2,819`; *P. falciparum* F1: 94.88%, *P. vivax* F1: 99.70%, Uninfected F1: 97.78%)
* **Form Stage Validation Accuracy:** **96.80%** (`n = 2,124`; Macro-F1: **86.24%**)

<p align="center">
  <img src="model_training/malaria_v01/confusion_matrix_malaria.png" width="750"/>
</p>

---

## 📁 Repository Structure

```text
rbc-morphology/
├── app/
│   ├── __init__.py
│   ├── cropper.py                    # RBC segmentation, LAB stain matching, phone converter
│   └── streamlit_app.py              # Multi-field lab web UI (RBC + Malaria + Combined)
├── src/
│   ├── __init__.py
│   ├── config.py                     # 12-class taxonomy, backbone & hyperparameters
│   ├── data.py                       # Stain-robust Albumentations & PyTorch DataLoader
│   ├── model.py                      # ConvNeXt-Nano SmearScopeClassifier
│   ├── prepare_chula_rbc.py          # Leakage-free slide-level Chula-RBC-12 preparation
│   ├── train.py                      # Mixed-precision RBC morphology training loop
│   ├── infer.py                      # PyTorch / ONNX inference & export helper
│   ├── prepare_malaria.py            # Leakage-free MP-IDB / BBBC041 / NIH preparation
│   ├── train_malaria.py              # Dual-head Species + Stage malaria training & ONNX export
│   └── generate_lab_poster.py        # Research poster generator
├── scripts/
│   └── export_self_contained_onnx.py # Bundles PyTorch checkpoint into single .onnx file
├── notebooks/
│   ├── colab_train.ipynb             # Colab GPU training for RBC morphology
│   └── colab_train_malaria.ipynb     # Colab GPU training for Malaria screening
├── model_training/
│   ├── v01_baseline/                 # Baseline iteration metrics
│   ├── v02_balanced/                 # Class-balanced iteration metrics
│   ├── v03_diff_lr/                  # Differential LR iteration metrics
│   ├── v04_crt/                      # Classifier Re-Training (cRT) metrics
│   ├── v05_leakage_free/             # Production RBC model (confusion matrix + local ONNX)
│   └── malaria_v01/                  # Production Malaria model (confusion matrix + local ONNX)
├── docs/assets/                      # Cell thumbnails & SmearScope_Laboratory_Poster (.png/.pdf)
├── data/                             # Local raw datasets, crops & splits (gitignored)
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart (Lab Deployment)

### 1. Install Environment
```bash
python3 -m venv ~/venvs/smearscope
source ~/venvs/smearscope/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Place Exported ONNX Models Locally
Model checkpoints (`*.pt`) and ONNX binaries (`*.onnx`) are excluded from Git. Place or export your models into:
* `model_training/v05_leakage_free/smearscope_deploy.onnx` *(export from `.pt` via `python scripts/export_self_contained_onnx.py`)*
* `model_training/malaria_v01/malaria_deploy.onnx` *(exported by `notebooks/colab_train_malaria.ipynb`)*

### 3. Launch the Streamlit Lab Tester
```bash
streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
```
Open **`http://localhost:8501`** in your browser and choose **RBC Morphology**, **Malaria Screening**, or **Combined Mode**.