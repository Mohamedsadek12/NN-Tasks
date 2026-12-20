# Neural Networks Project

This project trains and evaluates image-classification models on overhead scene imagery. It includes four standalone model scripts, a shared preprocessing module, the local dataset, saved model weights, and a notebook with earlier experimentation.

The models predict one of 11 scene classes: `river`, `dense_residential`, `farmland`, `medium_residential`, `sparse_residential`, `storage_tanks`, `forest`, `harbor`, `beach`, `parking_lot`, or `baseball_field`.

## Repository contents

| File or directory | Purpose |
| --- | --- |
| [`source/preprocessing.py`](./source/preprocessing.py) | Shared dataset paths, class mappings, train/validation split, normalization, image dataset, and data-loader helpers |
| [`source/CNN1.py`](./source/CNN1.py) | CNN1 training and inference |
| [`source/SceneNetCode.py`](./source/SceneNetCode.py) | SceneNet residual CNN training, inference, and submission generation |
| [`source/MSRFNetCode.py`](./source/MSRFNetCode.py) | MSRFNet v2 training and v3 model-soup/calibration workflows |
| [`source/Hybrid ViT v3.py`](<./source/Hybrid ViT v3.py>) | Hybrid Vision Transformer v3 training, inference, and optional five-fold training |
| [`Data/`](./Data/) | Training/test images and CSV metadata |
| [`Model_Weights/`](./Model_Weights/) | Model checkpoints and saved probability arrays |
| [`Models Diagrams/`](<./Models Diagrams/>) | Architecture and workflow illustrations grouped by model |
| [`requirements.txt`](./requirements.txt) | Python package dependencies |
| [`NN-Project.ipynb`](./NN-Project.ipynb) | Notebook-based experimentation |

## Repository hierarchy

```text
NeuralNetworksProject/
├── source/
│   ├── __init__.py
│   ├── CNN1.py
│   ├── SceneNetCode.py
│   ├── MSRFNetCode.py
│   ├── Hybrid ViT v3.py
│   └── preprocessing.py
├── requirements.txt
├── README.md
├── NN-Project.ipynb
├── Data/
│   ├── data/
│   ├── test/
│   ├── labels.csv
│   ├── test.csv
│   └── sample_submission.csv
├── Model_Weights/
│   ├── CNN1/
│   ├── SceneNet/
│   ├── ViT/
│   └── msrfnet versions/
│       ├── v1/
│       ├── v2/
│       └── v3/
└── Models Diagrams/
    ├── CNN1 Illustrations/
    ├── Hybrid ViT v3 (without finetuning) Illustration/
    ├── MSRFNet Illustration/
    └── SceneNet Illustration/
```

The four model scripts are standalone entry points under `source/`. They import the shared preprocessing module and use the local data and checkpoint folders. `NN-Project.ipynb` contains notebook experimentation. Dataset images, checkpoint files, and diagrams are kept in their respective folders rather than mixed with model source files.

## Illustrations

Model diagrams are collected in [`Models Diagrams/`](<./Models Diagrams/>) and separated by architecture:

- [`CNN1 Illustrations/`](<./Models Diagrams/CNN1 Illustrations/>) shows the full CNN1 architecture and details of its convolution blocks, pooling, flattening, and classification head.
- [`Hybrid ViT v3 (without finetuning) Illustration/`](<./Models Diagrams/Hybrid ViT v3 (without finetuning) Illustration/>) covers the ViT v3 architecture and its residual, patch-embedding, attention, encoder, and classification components.
- [`MSRFNet Illustration/`](<./Models Diagrams/MSRFNet Illustration/>) includes the overall architecture, stem, residual stages, multiscale neck, classifier, and v2/v3 training and inference workflows. It also contains an [interactive architecture and defense-study explorer](<./Models Diagrams/MSRFNet Illustration/msrfnet_architecture_defense_explorer (1).html>).
- [`SceneNet Illustration/`](<./Models Diagrams/SceneNet Illustration/>) illustrates the SceneNet architecture, stem, residual blocks, classifier head, and training/TTA pipeline.

Most architecture diagrams are SVG files; the illustration folders also contain PNG previews.

## Dataset layout

The scripts expect the data to be laid out as follows:

```text
Data/
├── data/                 # Labeled training images
├── test/                 # Test images
├── labels.csv            # image_id,label
├── test.csv              # image_id
└── sample_submission.csv # Example submission format
```

Image filenames are formed from `image_id` with a `.jpg` suffix when the ID does not already include one. The shared preprocessing module checks that the folders and CSV files exist before loading the dataset.

By default, the labeled data is split into training and validation sets using a stratified 80/20 split with seed `42`. Images are resized to 256 × 256 and normalized with shared dataset statistics. Each model retains its own training-time augmentation; validation and test preprocessing is shared.

## Setup

Use a Python environment with compatible PyTorch and torchvision versions, then install the project dependencies:

```bash
python -m venv .venv
```

Activate the virtual environment and install requirements:

```bash
# Linux or macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The scripts select CUDA when it is available and otherwise run on CPU. For a CUDA-specific PyTorch setup, install a PyTorch/torchvision build compatible with the local CUDA environment.

## Running a model

Run a script from the repository root:

```bash
python source/CNN1.py
python source/SceneNetCode.py
python source/MSRFNetCode.py
python "source/Hybrid ViT v3.py"
```

Dataset paths are resolved relative to the repository, so the scripts do not depend on Kaggle paths or the current working directory. `source/preprocessing.py` is imported by all four model scripts and should remain alongside them in `source/`.

### Default behavior and checkpoints

The scripts default to inference using the corresponding local checkpoint. Training and cross-validation are controlled by Boolean flags near the bottom of each script.

| Script | Default checkpoint | Default outputs |
| --- | --- | --- |
| `source/CNN1.py` | `Model_Weights/CNN1/cnn1_best.pth` | Validation and test probability arrays in `Model_Weights/CNN1/` |
| `source/SceneNetCode.py` | `Model_Weights/SceneNet/scenenet_best.pth` | Validation/test probability arrays in `Model_Weights/SceneNet/` and `submission_scenenet.csv` in the repository root |
| `source/MSRFNetCode.py` | `Model_Weights/msrfnet versions/v3/msrfnet_v2_soup_256.pth` | Calibrated probability arrays under the v3 weights folder and `submission_msrfnet_calibrated.csv` in the repository root |
| `source/Hybrid ViT v3.py` | `Model_Weights/ViT/vit_v3_hybrid_best.pth` | Validation and test probability arrays in `Model_Weights/ViT/` |

If a required checkpoint is missing, the script reports its expected path. Inference processes the full validation and test sets and may take some time, particularly on CPU.

To train a model, edit its training flag in the corresponding script. For example, `RUN_TRAINING_CNN1` in `source/CNN1.py`, `RUN_TRAINING_SCENENET` in `source/SceneNetCode.py`, and `RUN_VIT_V3_TRAINING` in `source/Hybrid ViT v3.py`. MSRFNet has separate flags for base training, evaluation, the model-soup training pipeline, and calibrated inference. The Hybrid ViT five-fold workflow is controlled separately by `RUN_VIT_V3_5FOLD`.

## Shared preprocessing API

`source/preprocessing.py` is the single source of truth for:

- Project-relative dataset paths and required-file checks
- Class names and label/index mappings
- Reading `labels.csv` and `test.csv`
- The reproducible stratified train/validation split
- Image loading, resizing, normalization, and validation/test transforms
- Standard and model-configurable data-loader creation

Model scripts import these shared definitions and provide their own training augmentations and model-specific workflows.
