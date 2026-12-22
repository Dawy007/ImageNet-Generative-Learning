# ImageNet Representation Learning

This is the project guide and current handoff for the next person continuing
the ImageNet-10 VAE/GAN project. The source repository contains code,
configuration, small run records and result artifacts. ImageNet images,
processed arrays and trained weights must stay in approved external storage,
not Git.

## Current state

### Implemented

- Raw-folder and Hugging Face dataset builders, deterministic RGB
  preprocessing, fixed stratified TRAIN/VAL splits, a fixed 10%-label subset,
  and TEST indexing.
- A convolutional 64 x 64 RGB VAE with Gaussian, Laplace, and summed-MSE
  reconstruction losses, validation metrics, resumable checkpoints, run
  records and curves.
- Classifier models/training, a TEST-use gate and Milestone 1 table/figure
  generation code.
- A single Colab workflow at
  [`notebooks/train_vae_colab.ipynb`](../notebooks/train_vae_colab.ipynb) for
  environment setup, cloning, dataset building, training and analysis.

### Existing artifacts

The dataset manifest records 1,300 source training images per class, split
into 1,170 TRAIN and 130 VAL images, plus 50 TEST images per class: 11,700
TRAIN, 1,300 VAL and 500 TEST total. Five VAE run records/checkpoints are
present:

| Run | Configuration | Record status |
|---|---|---|
| `vae_baseline` | Gaussian, beta 1, 50 epochs | Finished |
| `vae_beta02` | Gaussian, beta 0.2, 50 epochs | Finished |
| `vae_beta05` | Gaussian, beta 0.5, 50-epoch budget | Still marked `running`; verify before relying on it |
| `vae_laplace_beta1` | Laplace, beta 1, 50 epochs | Finished |
| `vae_laplace_beta1_100ep` | Laplace, beta 1, 100 epochs | Finished |

The Laplace runs are extra experiments, not replacements for the planned
Gaussian comparison. The saved Gaussian baseline reports validation pixel
MSE about 0.0141, KL about 186, negative ELBO about 1052.7 and 128 active
latent units. The VAE was trained to reconstruct images, not predict their
class. Classifier code exists, but this repository snapshot has no classifier
run records/results.

## Required work remaining

1. **Verify TEST provenance.** The Hugging Face builder uses the ten
   repositories' `validation` splits as project TEST only after the operator
   confirms they are the official ILSVRC-2012 validation images. Verify every
   dataset card/source; the notebook's confirmation is not proof. Otherwise
   use the raw-folder builder with official validation labels and devkit
   metadata. Never use TEST for model selection.
2. **Reconcile the beta setting.** The saved Gaussian baseline is beta 1,
   while `configs/vae.yaml` currently says beta 0.2. Confirm settings before
   starting/restarting a run; don't overwrite or mislabel old results.
3. **Finish the planned six-run Gaussian VAE study:** beta-1 baseline,
   latent sizes 32 and 256, beta 0.25 and 4, and beta-1 with KL warm-up. Existing
   beta-0.2/0.5 and Laplace runs are not exact substitutes. Use a shared
   budget and change one factor at a time.
4. **Complete pre-study predictions** in [`predictions.md`](predictions.md)
   and commit them before starting formal studies. Training scripts enforce
   this for VAE and label-efficiency runs.
5. **Run classifier and label-efficiency comparisons**, generate/review
   Milestone 1 tables and figures, and perform the permitted final TEST
   evaluation only after selection on VAL.
6. Fill the checkpoint index at `results/checkpoints.csv` with external
   storage locations and SHA-256 hashes for weights used in reported results.
7. Complete Milestone 2: classifier/optimizer comparisons, VAE and VAE-GAN
   generation, FID/KID and synthetic-data experiments. The code for step 3 (new images)
   is ready to run with the VAE; see [`MILESTONE2_STEP3.md`](MILESTONE2_STEP3.md).

## Quick file map

| Path | Purpose |
|---|---|
| `configs/dataset.yaml` | Class order, data sources, preprocessing and split configuration. |
| `configs/vae.yaml` | VAE architecture, objective, budget and paths. |
| `configs/classification.yaml` | Classifier comparisons, step budget and label-efficiency seeds. |
| `configs/generation.yaml` | Milestone 2 generation settings. |
| `docs/MILESTONE2_STEP3.md` | How to run Milestone 2 step 3, and the choices behind it. |
| `src/data/` | Dataset download/build, preprocessing, split indices and NPZ loader. |
| `src/models/` | VAE, metrics and classifier architectures. |
| `src/training/` | VAE and classifier training workflows. |
| `src/utils/` | Checkpoints, run records, prediction checks and TEST gate. |
| `src/analysis/milestone1.py` | Milestone 1 result tables and figures. |
| `notebooks/train_vae_colab.ipynb` | Single Colab entry point for setup through training and analysis. |
| `docs/CODE_GUIDE.md` | Detailed source-file and function guide. |
| `docs/predictions.md` | Required pre-study hypotheses and rationale template. |
| `results/runs/` | Small JSON experiment records. |
| `results/tables/`, `results/figures/` | Generated CSV tables and plots. |
| `checkpoints/` | Local checkpoint copies; ignored by Git. Keep weights in cloud storage. |

## Download/build data and train on Windows

The commands below use PowerShell. Use Python 3.10+ and enough free space for
the Hugging Face cache and processed NPZ; a CUDA GPU is recommended for
training. First sign in to GitHub in a way that permits access to the private
repository (for example `gh auth login`), then clone:

```powershell
gh auth login
git clone https://github.com/Dawy007/ImageNet-Generative-Learning.git
Set-Location ImageNet-Generative-Learning
```

Create and activate a virtual environment, then install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If a configured Hub dataset requires authentication, run `hf auth login` and
provide an authorized Hugging Face token when prompted. Never paste tokens
into commands or commit them.

### Build the fixed dataset splits from Hugging Face

The builder creates 90% TRAIN and 10% VAL from up to 1,300 training images
per class, selects the fixed 10%-label subset from TRAIN, and uses 50 images
per class from the Hub `validation` split as project TEST. **Before running,
verify that all ten source validation splits are the official ILSVRC-2012
validation images.** The flag only records your confirmation; it does not
verify provenance.

```powershell
$DatasetRoot = Join-Path $env:USERPROFILE "imagenet10-data"
New-Item -ItemType Directory -Force -Path $DatasetRoot | Out-Null
python -m src.data.build_hf_subset `
  --confirm-validation-is-official-test `
  --out "$DatasetRoot\imagenet10_64_rgb.npz" `
  --splits-dir "data\indices" `
  --report "results\tables\dataset_report.json" `
  --manifest "results\tables\dataset_manifest.csv"
```

The large NPZ is written outside the repository. The fixed index files,
manifest and report are small metadata artifacts. Keep the downloaded Hub
cache and NPZ out of Git. To use raw ILSVRC folders instead, see the raw
builder command below.

### Configure and run training on Windows

Before training, edit `configs/vae.yaml` and `configs/classification.yaml`
with a text editor:

- In both files set `data_file` to the full NPZ path printed by
  `$DatasetRoot`, for example `C:/Users/NAME/imagenet10-data/imagenet10_64_rgb.npz`.
- Set **both** `output.run_record_dir` values to `results/runs` and **both**
  `output.checkpoint_dir` values to `checkpoints`. The classifier looks for
  the selected VAE in these shared locations.
- Set classifier `output.test_eval_file` to `results/test_evals.json`.
- For the planned Gaussian baseline, pass `--beta 1` as below. The checked-in
  `configs/vae.yaml` currently says beta 0.2, whereas the existing saved
  baseline was beta 1; keep each run's actual config truthful.

Fill in the VAE prediction fields in `docs/predictions.md` before formal
training. Commit/push the prediction before running:

```powershell
git add docs/predictions.md
git commit -m "Record VAE study prediction"
git push
```

Run the planned VAE baseline and five comparisons. Run separately, and keep
the common epoch budget unchanged:

```powershell
python -m src.training.train_vae --config configs/vae.yaml --beta 1 --run-name vae_baseline
python -m src.training.train_vae --config configs/vae.yaml --latent-dim 32 --beta 1 --run-name vae_z32_b1_wu0
python -m src.training.train_vae --config configs/vae.yaml --latent-dim 256 --beta 1 --run-name vae_z256_b1_wu0
python -m src.training.train_vae --config configs/vae.yaml --beta 0.25 --run-name vae_z128_b025_wu0
python -m src.training.train_vae --config configs/vae.yaml --beta 4 --run-name vae_z128_b4_wu0
python -m src.training.train_vae --config configs/vae.yaml --beta 1 --kl-warmup true --run-name vae_z128_b1_wu1
```

Then fill the Label efficiency prediction in `docs/predictions.md`, commit
it, and run classifiers and analysis:

```powershell
git add docs/predictions.md
git commit -m "Record label-efficiency prediction"
git push

python -m src.training.train_classifiers --config configs/classification.yaml --data "$DatasetRoot\imagenet10_64_rgb.npz" --phase all
python -m src.analysis.milestone1 --data "$DatasetRoot\imagenet10_64_rgb.npz" --output results
```

Training resumes from a matching checkpoint. Do not reuse a run name if it
would mix a different configuration with existing records/checkpoints. The
classifier workflow uses the TEST gate; do not use TEST metrics to choose
settings.

## Download/build data and train on Linux

From a terminal, authenticate to GitHub if needed, clone the repository, and
install dependencies into a virtual environment:

```bash
gh auth login
git clone https://github.com/Dawy007/ImageNet-Generative-Learning.git
cd ImageNet-Generative-Learning
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If a configured Hub dataset requires authentication, use `hf auth login`.
Set a storage directory outside the clone for the array, and verify all ten
Hub TEST-source validation splits before using the confirmation flag:

```bash
export DATASET_ROOT="$HOME/imagenet10-data"
mkdir -p "$DATASET_ROOT"
python -m src.data.build_hf_subset \
  --confirm-validation-is-official-test \
  --out "$DATASET_ROOT/imagenet10_64_rgb.npz" \
  --splits-dir data/indices \
  --report results/tables/dataset_report.json \
  --manifest results/tables/dataset_manifest.csv
```

Edit `configs/vae.yaml` and `configs/classification.yaml` before training:
set `data_file` to the full `$DATASET_ROOT/imagenet10_64_rgb.npz` path, both
run-record directories to `results/runs`, both checkpoint directories to
`checkpoints`, and classifier `test_eval_file` to
`results/test_evals.json`. The classifier and VAE must share run/checkpoint
directories. In the VAE config, the baseline beta is explicitly overridden
to 1 by the command below; the config's current beta is 0.2.

Fill in and commit the required VAE prediction before training:

```bash
git add docs/predictions.md
git commit -m "Record VAE study prediction"
git push
```

Run the six Gaussian VAE settings:

```bash
python -m src.training.train_vae --config configs/vae.yaml --beta 1 --run-name vae_baseline
python -m src.training.train_vae --config configs/vae.yaml --latent-dim 32 --beta 1 --run-name vae_z32_b1_wu0
python -m src.training.train_vae --config configs/vae.yaml --latent-dim 256 --beta 1 --run-name vae_z256_b1_wu0
python -m src.training.train_vae --config configs/vae.yaml --beta 0.25 --run-name vae_z128_b025_wu0
python -m src.training.train_vae --config configs/vae.yaml --beta 4 --run-name vae_z128_b4_wu0
python -m src.training.train_vae --config configs/vae.yaml --beta 1 --kl-warmup true --run-name vae_z128_b1_wu1
```

For a local Cartesian sweep of four latent dimensions, four beta values, and
Gaussian, Laplace, and summed-MSE reconstruction objectives (48 runs total),
use the grid runner instead of launching each command manually. It asks for
confirmation before starting, uses the same seed and training budget from the
config for every run, saves separate checkpoints/records, and writes a CSV
comparison when all runs finish:

```bash
python -m src.training.run_vae_grid \
  --config configs/vae.yaml \
  --data "$DATASET_ROOT/imagenet10_64_rgb.npz" \
  --runs-dir results/local_vae/runs \
  --checkpoints-dir results/local_vae/checkpoints
```

The defaults are latent sizes `32,64,128,256` and betas `0.25,0.5,1,4`;
override them with `--latent-dims` and `--betas` if needed. The output table is
`results/local_vae/runs/grid_comparison.csv`. To continue an interrupted sweep,
run the same command with the same settings. Use a new `--run-prefix` if
changing the training budget or other run settings. Compare `val_mse_per_pixel`
across objectives as the common reconstruction metric; reconstruction and
beta=1 objective values use method-specific scales. The MSE option sums
squared pixel errors (rather than averaging them); it is not a true
probabilistic likelihood, so interpret its objective value accordingly. The
VAE training script also requires the VAE prediction fields in
`docs/predictions.md` to be completed before it will start.

Then complete and commit the label-efficiency prediction and run the
classifier comparison and analysis:

```bash
git add docs/predictions.md
git commit -m "Record label-efficiency prediction"
git push

python -m src.training.train_classifiers \
  --config configs/classification.yaml \
  --data "$DATASET_ROOT/imagenet10_64_rgb.npz" \
  --phase all
python -m src.analysis.milestone1 \
  --data "$DATASET_ROOT/imagenet10_64_rgb.npz" \
  --output results
```

Check `git status` before committing results. Never add the NPZ or checkpoint
files to Git.

### Raw official ILSVRC folder alternative (Windows or Linux)

Use this route if the Hugging Face validation provenance is not confirmed.
It requires authorized ILSVRC data with `train/<WNID>/`, `val/`,
`ILSVRC2012_validation_ground_truth.txt`, and devkit `meta.mat`. Supply
absolute paths; the class WNIDs must already be configured in
`configs/dataset.yaml`.

Windows PowerShell:

```powershell
$DatasetRoot = Join-Path $env:USERPROFILE "imagenet10-data"
python -m src.data.build_subset `
  --config configs/dataset.yaml `
  --train-dir "D:\ILSVRC\Data\CLS-LOC\train" `
  --val-dir "D:\ILSVRC\Data\CLS-LOC\val" `
  --val-gt "D:\ILSVRC\devkit\data\ILSVRC2012_validation_ground_truth.txt" `
  --meta "D:\ILSVRC\devkit\data\meta.mat" `
  --out "$DatasetRoot\imagenet10_64_rgb.npz" `
  --splits-dir "data\indices" `
  --report "results\tables\dataset_report.json" `
  --manifest "results\tables\dataset_manifest.csv"
```

Linux:

```bash
DATASET_ROOT="$HOME/imagenet10-data"
python -m src.data.build_subset \
  --config configs/dataset.yaml \
  --train-dir "/data/ILSVRC/Data/CLS-LOC/train" \
  --val-dir "/data/ILSVRC/Data/CLS-LOC/val" \
  --val-gt "/data/ILSVRC/devkit/data/ILSVRC2012_validation_ground_truth.txt" \
  --meta "/data/ILSVRC/devkit/data/meta.mat" \
  --out "$DATASET_ROOT/imagenet10_64_rgb.npz" \
  --splits-dir data/indices \
  --report results/tables/dataset_report.json \
  --manifest results/tables/dataset_manifest.csv
```

### Google Colab

The one-file entry point is
[`notebooks/train_vae_colab.ipynb`](../notebooks/train_vae_colab.ipynb).
Open it in Colab, select a GPU runtime, and add `GITHUB_TOKEN` in Colab
Secrets if the repository is private. Add `HF_TOKEN` only if the Hub asks for
authentication. Run the cells from top to bottom; the notebook mounts Drive,
clones/updates the repository, installs `requirements.txt`, builds and
validates the dataset, copies it to the VM, trains, analyses and syncs results.
Its explicit confirmation gate requires the user to verify all ten TEST
source splits first. Complete `docs/predictions.md` before training.

The corresponding Colab shell commands, if running cells manually after
cloning/changing into the repository and mounting Drive, are:

```bash
%pip install -q -r requirements.txt
python -m src.data.build_hf_subset \
  --confirm-validation-is-official-test \
  --out /content/drive/MyDrive/imagenet-representation-learning/data/imagenet10_64_rgb.npz \
  --splits-dir /content/drive/MyDrive/imagenet-representation-learning/data/indices \
  --report /content/drive/MyDrive/imagenet-representation-learning/results/tables/dataset_report.json \
  --manifest /content/drive/MyDrive/imagenet-representation-learning/results/tables/dataset_manifest.csv
```

In Colab, do **not** run the above build command until dataset provenance has
been verified. The notebook also configures temporary runtime YAML files so
datasets are read from `/content/data/` and checkpoints/run records persist in
Drive. Prefer its training cells over raw commands. The equivalent training
commands are:

```bash
python -m src.training.train_vae --config /content/vae_colab.yaml --beta 1 --run-name vae_baseline
python -m src.training.train_vae --config /content/vae_colab.yaml --latent-dim 32 --beta 1 --run-name vae_z32_b1_wu0
python -m src.training.train_vae --config /content/vae_colab.yaml --latent-dim 256 --beta 1 --run-name vae_z256_b1_wu0
python -m src.training.train_vae --config /content/vae_colab.yaml --beta 0.25 --run-name vae_z128_b025_wu0
python -m src.training.train_vae --config /content/vae_colab.yaml --beta 4 --run-name vae_z128_b4_wu0
python -m src.training.train_vae --config /content/vae_colab.yaml --beta 1 --kl-warmup true --run-name vae_z128_b1_wu1

python -m src.training.train_classifiers \
  --config /content/classification_colab.yaml \
  --data /content/data/imagenet10_64_rgb.npz \
  --phase all
python -m src.analysis.milestone1 \
  --data /content/data/imagenet10_64_rgb.npz \
  --vae-config /content/vae_colab.yaml \
  --classifier-config /content/classification_colab.yaml \
  --output results
```

Checkpoints and run records should persist under
`/content/drive/MyDrive/imagenet-representation-learning/`. Colab's
`/content/` is temporary. Keep the NPZ and weights in Drive, not Git.

## Data and evaluation protocol

- Preserve the ten assignment-card classes and their order in
  `configs/dataset.yaml`.
- Use up to 1,300 images per class for the training pool, deterministically
  stratified into 90% TRAIN and 10% VAL. Save and reuse the indices.
- Use the class-specific 50-image-per-class official validation subset as
  project TEST only if its provenance is established. Use VAL for selection,
  never TEST.
- Keep original images, processed NPZ files and checkpoints outside the Git
  repository. Share them only through authorized storage.
- Record each run's commit, configuration, seed, hardware, duration, metrics
  and checkpoint hash/location. Keep failures in the run history as well.

## Documentation layout

All Markdown files are kept in `docs/`. This file is the project overview,
operational guide and handoff; `CODE_GUIDE.md` covers implementation details;
`predictions.md` is an operational template read by training code. This avoids
duplicating the same status and setup instructions across multiple reports.
