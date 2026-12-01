# ImageNet Generative Learning — Autoencoder Milestone 1

This repository contains the **Milestone 1 convolutional autoencoder** work for learning compact representations of a 10-class ImageNet subset. The autoencoder is trained to reconstruct its input image. It is **not a classifier**: class labels are used to build balanced dataset splits and label result visualizations, but the autoencoder training loss does not use labels.

This README is the main starting point for understanding the project: it explains the dataset, model, experiments, commands, outputs, and the purpose of the repository folders.

> **Current scope:** the documented experiment is the plain convolutional autoencoder in `src/models/autoencoder.py`, trained through `src/training/`. Other configuration and classifier files are part of the wider project scaffold and are not required to reproduce the four autoencoder runs described here.

## Contents

- [1. What the project does](#1-what-the-project-does)
- [2. Dataset](#2-dataset)
- [3. Model architecture](#3-model-architecture)
- [4. Experiments and recorded results](#4-experiments-and-recorded-results)
- [5. Repository map](#5-repository-map)
- [6. Setup](#6-setup)
- [7. Build the dataset](#7-build-the-dataset)
- [8. Train the four experiments](#8-train-the-four-experiments)
- [9. Inspect and visualize the trained model](#9-inspect-and-visualize-the-trained-model)
- [10. Tests](#10-tests)
- [11. Checkpoints, reproducibility, and storage](#11-checkpoints-reproducibility-and-storage)
- [12. Troubleshooting](#12-troubleshooting)

## 1. What the project does

The goal is to train an autoencoder that maps a 64 × 64 RGB image into a smaller latent vector and then reconstructs the image from that vector.

The workflow is:

1. Obtain the ten selected ImageNet classes.
2. Convert every accepted image to RGB and resize/crop it to 64 × 64.
3. Create fixed TRAIN, VAL, and TEST partitions.
4. Train four autoencoder configurations on TRAIN.
5. Compare them using reconstruction mean squared error (MSE) on VAL.
6. Select the run with the lowest VAL reconstruction error.
7. Inspect its latent representation using traversals, interpolations, and a t-SNE plot.

The training code deliberately does not evaluate on TEST. Model selection is based on VAL only.

## 2. Dataset

### Classes

The order below is the project-local label order (0–9), defined in `configs/dataset.yaml`.

| Label | Class |
|---:|---|
| 0 | Acorn squash |
| 1 | Stone wall |
| 2 | Pop bottle / soda bottle |
| 3 | Eft |
| 4 | Forklift |
| 5 | Clog / geta / patten / sabot |
| 6 | Greater Swiss Mountain dog |
| 7 | Miniature pinscher |
| 8 | Slug |
| 9 | King snake / kingsnake |

The Hugging Face repository IDs for these classes are listed in the same configuration file. Each class contributes 1,300 source training images and 50 source validation images used as the project TEST examples, subject to the dataset builder's provenance confirmation.

### Recorded split sizes

The committed `results/tables/dataset_manifest.csv` records the following counts:

| Split | Per class | Total |
|---|---:|---:|
| TRAIN | 1,170 | 11,700 |
| VAL | 130 | 1,300 |
| TEST | 50 | 500 |
| Source training pool | 1,300 | 13,000 |

TRAIN and VAL are created by a deterministic, stratified 90/10 split of the 1,300-image training pool per class. The split seed is `473`. TEST is kept separate.

### Preprocessing

`src/data/preprocess.py` applies the following deterministic steps:

1. Open the image with Pillow.
2. Convert it to RGB (including grayscale, palette, CMYK, and RGBA inputs).
3. Resize the shorter side to 64 pixels using the BOX resampling filter, preserving aspect ratio.
4. Take a centered 64 × 64 crop.
5. Store the result as `uint8` RGB pixels.

Unreadable images are rejected and their reasons are recorded by the dataset builder. The autoencoder loader later converts images from NHWC `uint8` to NCHW `float32` tensors and scales pixel values to `[0, 1]`.

### Dataset files

- `data/processed/imagenet10_64_rgb.npz` — combined processed image arrays and split labels/indices. This file is generated locally and is not included in the repository snapshot.
- `data/indices/` — split/index artifacts. The repository currently includes `hf_validation_rows.csv`.
- `results/tables/dataset_manifest.csv` — per-class and per-split counts.
- `results/tables/dataset_report.json` — preprocessing conversion/rejection report.

## 3. Model architecture

The model is implemented in `src/models/autoencoder.py`.

### Encoder

Input shape: `(batch, 3, 64, 64)`.

Three stride-2 convolutional layers reduce the spatial resolution:

| Stage | Channels | Spatial size |
|---|---:|---:|
| Input | 3 | 64 × 64 |
| Convolution 1 + ReLU | 32 | 32 × 32 |
| Convolution 2 + ReLU | 64 | 16 × 16 |
| Convolution 3 + ReLU | 128 | 8 × 8 |

The resulting `128 × 8 × 8 = 8,192` values are flattened and passed through a fully connected layer to produce the latent vector. The latent layer has no activation function.

### Decoder

The decoder performs the reverse operation:

1. A fully connected layer expands the latent vector to 8,192 values.
2. The values are reshaped to `(128, 8, 8)`.
3. Three transposed convolution layers upsample the feature maps to 16 × 16, 32 × 32, and 64 × 64.
4. ReLU activations are used between layers.
5. A final sigmoid constrains reconstructed pixel values to `[0, 1]`.

### Loss function

The model is trained with mean squared reconstruction error:

`MSE = mean((reconstructed_image - original_image)²)`

The mean is calculated over all pixels and RGB channels. Since images are scaled to `[0, 1]`, the reported `val_mse_per_pixel` values are directly comparable across the four experiments.

This is a **plain autoencoder**, not a variational autoencoder: it produces one latent vector per image, does not sample from a distribution, and has no KL-divergence term.

## 4. Experiments and recorded results

The four experiments are defined in `src/training/run_ae_runs.py`. All use the same seed (`473`), 50 epochs, batch size 128, Adam optimizer, and learning rate `0.001`. Each experiment changes only one setting relative to the default.

### Experiment definitions

| Run name | Latent dimension | Denoising | Change |
|---|---:|---|---|
| `ae_z64` | 64 | Off | Default configuration |
| `ae_z16` | 16 | Off | Smaller latent vector |
| `ae_z256` | 256 | Off | Larger latent vector |
| `ae_z64_denoise` | 64 | On | Gaussian input noise, standard deviation 0.1 |

For the denoising experiment, noise is added to the input image only. The target remains the original clean image. All validation measurements use clean images, including for the denoising model.

### Results in this repository snapshot

The values below come from `results/ae/tables/table_1_2_autoencoder.csv` and the run JSON files.

| Run | VAL MSE / pixel ↓ | Train time (s) | Peak GPU memory (MB) | Parameters |
|---|---:|---:|---:|---:|
| `ae_z64` | 0.016778 | 191.1 | 741.2 | 1,243,203 |
| `ae_z16` | 0.026311 | 185.1 | 730.9 | 456,723 |
| `ae_z256` | **0.009810** | 217.8 | 776.0 | 4,389,123 |
| `ae_z64_denoise` | 0.016940 | 196.0 | 746.4 | 1,243,203 |

<sub>Training times and GPU memory are the recorded values from the run records; the logged GPU was an NVIDIA Quadro P1000. Runtime will vary with hardware and software environment.</sub>

**Selected run: `ae_z256`.** It has the lowest validation reconstruction MSE among these four runs. The selection record is stored in `results/ae/selection.json`. The selection was made using VAL only; the record explicitly states that TEST was not used.

### Where to find the results

| Result | Location | What it tells you |
|---|---|---|
| Comparison table | `results/ae/tables/table_1_2_autoencoder.csv` | Metrics for all four runs and selected run |
| Selection record | `results/ae/selection.json` | Chosen run and VAL-only selection criterion |
| Per-run history | `results/ae/runs/ae_*.json` | Configuration, status, hardware, time, memory, metrics, epoch history |
| Training curves | `results/ae/figures/ae_training_curves*.png` | TRAIN and VAL reconstruction error over epochs |
| Validation reconstructions | `results/ae/figures/ae_val_reconstructions_*.png` | Original and reconstructed validation examples |
| Latent traversals | `results/ae/figures/ae_traversal_*.png` | Effect of changing one latent coordinate |
| Latent interpolations | `results/ae/figures/ae_interpolation_ae_z256.png` | Decoded transitions between images |
| Traversal statistics | `results/ae/tables/traversal_numbers_ae_z256.csv` | Latent coordinates selected for traversal and their statistics |
| t-SNE plot | `results/ae/latent_analysis/tsne_latent_space_labeled.png` | 2D visualization of validation latent vectors, colored by class |
| t-SNE coordinates | `results/ae/latent_analysis/tsne_coordinates.csv` | 2D coordinates and corresponding class labels |

The repository also contains general reconstruction examples under `results/figures/` and a reconstruction-MSE CSV under `results/tables/`.

## 5. Repository map

```text
.
├── configs/
│   ├── autoencoder.yaml       # Main autoencoder experiment configuration
│   ├── dataset.yaml           # Classes, data sources, preprocessing, and splits
│   ├── classification.yaml    # Wider-project classifier settings
│   └── generation.yaml        # Wider-project generation settings
│
├── data/
│   └── indices/               # Small dataset index artifacts
│
├── docs/
│   ├── README.md              # Additional/legacy project handoff notes
│   └── predictions.md         # Pre-study prediction template for wider studies
│
├── results/
│   ├── ae/
│   │   ├── figures/           # Autoencoder curves, reconstructions, traversals
│   │   ├── latent_analysis/   # t-SNE coordinates and plots
│   │   ├── runs/              # One JSON record per autoencoder run
│   │   ├── tables/
│   │   │   └── curves/        # Per-epoch CSV histories
│   │   ├── selection.json     # VAL-based selected run
│   │   └── ...                # Comparison tables and traversal data
│   ├── figures/               # General reconstruction figures
│   ├── runs/                  # Reserved for wider-project run records
│   ├── tables/                # Dataset manifest/report and reconstruction metrics
│   ├── predictions.md         # Required autoencoder pre-study prediction
│   └── checkpoints.csv        # Index for externally stored model checkpoints
│
├── src/
│   ├── analysis/              # Model inspection, latent analysis, report generation
│   ├── data/                  # Dataset builders, preprocessing, split and loader code
│   ├── evaluation/             # Evaluation package scaffold
│   ├── models/                # Autoencoder, classifier, and metric implementations
│   ├── training/              # Single-run and four-run training workflows
│   ├── utils/                 # Checkpoints, run records, prediction and TEST guards
│   └── visualization/         # Plotting helper package
│
├── tests/                     # Unit and regression tests
├── requirements.txt           # Python dependencies
├── pytest.ini                 # Pytest configuration
├── LICENSE
└── README.md                  # Main project documentation (this file)
```

### Important source files

| File | Responsibility |
|---|---|
| `src/models/autoencoder.py` | Encoder, decoder, complete autoencoder, noise helper, parameter count, reconstruction error |
| `src/data/preprocess.py` | Deterministic image conversion and 64 × 64 preprocessing |
| `src/data/build_hf_subset.py` | Builds the dataset from the configured Hugging Face class repositories |
| `src/data/build_subset.py` | Alternative builder for locally stored official ImageNet folders |
| `src/data/splits.py` | Deterministic train/validation and label-subset split helpers |
| `src/data/dataset.py` | Loads the NPZ file and converts image arrays to PyTorch tensors |
| `src/training/train_autoencoder.py` | Trains or resumes one autoencoder run |
| `src/training/run_ae_runs.py` | Runs the four planned experiments and generates the comparison table/figures |
| `src/analysis/autoencoder_inspect.py` | Creates latent traversals and interpolations for the selected model |
| `src/analysis/latent_space.py` | Extracts validation latent vectors and generates a t-SNE visualization |
| `src/utils/checkpoint.py` | Saves/restores model, optimizer, step, and random-number-generator states |
| `src/utils/run_record.py` | Records run configuration, status, hardware, elapsed time, and metrics |
| `src/utils/predictions.py` | Checks that pre-study predictions are filled before formal training |
| `src/utils/test_gate.py` | Utility that prevents repeated TEST evaluation of the same model ID |

## 6. Setup

Use Python 3.10 or newer. A CUDA-capable NVIDIA GPU is recommended for faster training, but the training code can select CPU when CUDA is unavailable. Training speed and memory use will differ by machine.

### Clone the repository

```bash
git clone --branch autoencoder-milestone1 https://github.com/Dawy007/ImageNet-Generative-Learning.git
cd ImageNet-Generative-Learning
```

### Create a virtual environment and install dependencies

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements include PyTorch, torchvision, NumPy, Pillow, Matplotlib, scikit-learn, PyYAML, Hugging Face `datasets`, and pytest, among other utilities.

## 7. Build the dataset

The configured processed dataset path is:

```text
data/processed/imagenet10_64_rgb.npz
```

This generated dataset is not included in the repository snapshot. Build it before training.

### Option A — Hugging Face class repositories

The configured source is `huggingface` in `configs/dataset.yaml`. Before using the repositories' `validation` splits as project TEST, inspect and verify their dataset cards and confirm that they correspond to the official ILSVRC-2012 validation images. The script intentionally requires an explicit confirmation flag.

After verifying that provenance, run:

```bash
python -m src.data.build_hf_subset \
  --config configs/dataset.yaml \
  --confirm-validation-is-official-test
```

If the Hub requires authentication, log in with the Hugging Face CLI first:

```bash
hf auth login
```

Do not put access tokens in source files or commit them.

### Option B — Local official ImageNet folders

`src/data/build_subset.py` supports a local ImageNet directory structure. It expects:

- Training images arranged as `<train-dir>/<WNID>/*.JPEG`.
- The flat official validation image directory.
- The official validation ground-truth file and `meta.mat`, or a validation WNID list.

See the module's command-line help for the exact path arguments:

```bash
python -m src.data.build_subset --help
```

### Verify the generated data

After the builder finishes, check that these files exist:

```text
data/processed/imagenet10_64_rgb.npz
results/tables/dataset_manifest.csv
results/tables/dataset_report.json
data/indices/
```

The manifest should show 1,170 TRAIN, 130 VAL, and 50 TEST images per class for the recorded experiment setup.

## 8. Train the four experiments

### Before training

The trainer checks `results/predictions.md` for a completed **Autoencoder settings** section. The prediction is a pre-study record and should not be rewritten after seeing the results. The repository snapshot already contains the team's prediction entry.

### Run the full experiment sequence

From the repository root, with the virtual environment active and the processed NPZ in place:

```bash
python -m src.training.run_ae_runs \
  --config configs/autoencoder.yaml \
  --data data/processed/imagenet10_64_rgb.npz
```

The runner trains the four runs in order, writes their run records and curves, selects the best run using validation MSE, and generates the comparison table and figures.

For a quick smoke test only, use a smaller epoch count:

```bash
python -m src.training.run_ae_runs --epochs 2
```

A short run is useful for checking the environment and data pipeline, but its results must not be mixed with the 50-epoch experiment results.

### Train one run separately

The single-run entry point is:

```bash
python -m src.training.train_autoencoder \
  --config configs/autoencoder.yaml \
  --data data/processed/imagenet10_64_rgb.npz
```

Examples of supported overrides:

```bash
# Latent dimension 16
python -m src.training.train_autoencoder --run-name ae_z16 --latent-dim 16

# Latent dimension 256
python -m src.training.train_autoencoder --run-name ae_z256 --latent-dim 256

# Denoising autoencoder (default latent dimension 64)
python -m src.training.train_autoencoder --run-name ae_z64_denoise --denoising true
```

Keep run names consistent with their configurations. The code refuses to reuse an existing run name with a different run identity.

### Rebuild tables and figures without retraining

If all four run records are already present and marked `finished`:

```bash
python -m src.training.run_ae_runs --report-only
```

## 9. Inspect and visualize the trained model

Run these after the four experiments have completed and `results/ae/selection.json` has been generated.

### Latent traversal and interpolation

```bash
python -m src.analysis.autoencoder_inspect
```

By default, this loads the selected run from `results/ae/selection.json`. It encodes validation images, changes selected latent coordinates one at a time, and decodes the modified vectors. It also interpolates between latent vectors from selected image-class pairs.

Generated files are saved under:

```text
results/ae/figures/
results/ae/tables/
```

Useful options include `--run`, `--numbers`, `--classes`, `--span`, `--steps`, `--unit`, and `--pairs`. See:

```bash
python -m src.analysis.autoencoder_inspect --help
```

### t-SNE latent-space visualization

The current `src/analysis/latent_space.py` script is configured for the 256-dimensional selected model and its checkpoint. It expects:

```text
results/ae/checkpoints/ae_z256_last.pt
```

Run it from the project root:

```bash
python -m src.analysis.latent_space
```

It extracts validation latent vectors and saves the t-SNE coordinates and plots in:

```text
results/ae/latent_analysis/
```

The t-SNE plot is a 2D visualization of the latent vectors. It is useful for inspecting structure, but it is not itself a quantitative classification score.

## 10. Tests

Run the repository test suite from the project root:

```bash
pytest
```

Or run a focused test file, for example:

```bash
pytest tests/test_autoencoder.py -q
pytest tests/test_data.py -q
```

The tests cover the model, data pipeline, inspection helpers, classifier components, and shared utilities. The wider repository contains classifier-related code, even though classifier experiments are outside the four-run autoencoder results summarized in this README.

## 11. Checkpoints, reproducibility, and storage

### Checkpoints

Training checkpoints are written to:

```text
results/ae/checkpoints/
```

The `.pt` checkpoint files are intentionally ignored by Git and are not included in this repository snapshot. The checkpoint utility saves model and optimizer states, training step, and random-number-generator states. Training can resume from the most recent checkpoint after an interruption.

The t-SNE and inspection scripts need the selected checkpoint to be present locally. If you are reproducing the committed figures, retrieve the corresponding checkpoint from the team's approved external storage or train the run again.

### Run records

Each JSON file in `results/ae/runs/` records the run configuration, seed, Git commit, GPU/CPU identifier, status, training time, peak GPU memory, metrics, and epoch history. These small records are committed so the experiment can be understood without storing model weights in Git.

### Reproducibility notes

- Dataset split seed: `473`.
- Autoencoder run seed: `473`.
- Input size: 64 × 64 RGB.
- Pixel range during training: `[0, 1]`.
- Optimizer: Adam.
- Learning rate: `0.001`.
- Batch size: `128`.
- Epoch budget: `50`.
- Selection metric: lowest reconstruction MSE per pixel on VAL.
- The Hugging Face configuration currently uses revision `main`; for strict long-term reproducibility, pin the source repositories to immutable revisions and record those revisions with the dataset artifact.
- The dataset builder's TEST provenance confirmation is an operator responsibility; the flag is not independent proof of provenance.

## 12. Troubleshooting

| Problem | What to check |
|---|---|
| `FileNotFoundError` for the NPZ | Build the dataset first or pass the correct path with `--data`. |
| Training refuses to start because predictions are pending | Fill the required fields in `results/predictions.md`; do not delete the pre-study check. |
| CUDA out-of-memory | Reduce batch size in `configs/autoencoder.yaml`, or run on CPU. If changing the experiment settings, record that it is a different run. |
| Missing checkpoint during inspection | Ensure the selected run's `.pt` file is in `results/ae/checkpoints/`; checkpoints are not committed to Git. |
| `--report-only` says a run is missing or unfinished | Complete all four runs and check `results/ae/runs/ae_*.json` statuses. |
| Hugging Face access/download error | Check network access, repository permissions, and `hf auth login` if authentication is required. |
| Unexpected dataset counts | Review `results/tables/dataset_manifest.csv` and `results/tables/dataset_report.json`, and verify the configured source datasets and split settings. |

---

## Quick start checklist

For a fresh machine:

1. Clone the `autoencoder-milestone1` branch.
2. Create and activate a Python virtual environment.
3. Install `requirements.txt`.
4. Verify the official TEST provenance if using the Hugging Face builder.
5. Build `data/processed/imagenet10_64_rgb.npz`.
6. Run `python -m src.training.run_ae_runs`.
7. Review `results/ae/tables/table_1_2_autoencoder.csv` and `results/ae/selection.json`.
8. Run the inspection and latent-space scripts after the selected checkpoint is available.

If you are new to the repository, start with `configs/autoencoder.yaml`, then read `src/models/autoencoder.py`, followed by `src/training/train_autoencoder.py` and `src/training/run_ae_runs.py`. These files explain the experiment from configuration through training and result selection.
