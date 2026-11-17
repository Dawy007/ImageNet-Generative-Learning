# CSE473 Computational Intelligence

## Learning ImageNet Representations with VAEs and GANs

This repository is the five-person team project scaffold for Fall 2026. It is for source code, configuration, documentation, tables, and figures. It does not contain ImageNet images, trained weights, or an implementation of any model yet.

The assignment card determines the team's ten ImageNet-1k classes. Add their names, WordNet IDs, and assigned label numbers to `configs/dataset.yaml` only after receiving that card. **Those values are intentionally pending.**

## Repository layout

```text
configs/                 Dataset, VAE, classifier, and generation settings
src/data/                Dataset extraction, preprocessing, and split-index code
src/models/              VAE, classifier, and VAE-GAN definitions
src/training/            Training loops, checkpointing, and resume logic
src/evaluation/          Metrics and checkpoint evaluation
src/visualization/       Plots, latent-space views, and sample grids
tests/                   Lightweight project and future code checks
notebooks/               Colab-oriented exploration and environment checks
results/runs/            One JSON record per run, including failures
results/tables/          CSV result tables
results/figures/         Required result figures
report/                  Milestone reports (PDF)
```

`results/predictions.md` is for the team's pre-study predictions. `results/checkpoints.csv` is the index of model weights kept in cloud storage; the weights themselves do not belong in this repository.

## Dataset and evaluation protocol

- **Classes:** use the ten ImageNet-1k (ILSVRC-2012) classes on the team's assignment card. Record each class name, WordNet ID, and assigned label number in `configs/dataset.yaml`. Do not substitute classes from another source.
- **Source and access:** obtain ILSVRC-2012 from ImageNet, its Kaggle mirror, or the Hugging Face `ILSVRC/imagenet-1k` dataset. Accept and follow the ImageNet terms of access (non-commercial research and education). Never redistribute source images.
- **Class-specific Hugging Face links:** the following links were provided for the team's ten classes. Check each dataset card and follow the original ImageNet terms before downloading or using its images; a Hugging Face link by itself does not change those terms.
  - [Acorn squash](https://huggingface.co/datasets/mlnomad/imnet1k_acorn_squash)
  - [Stone wall](https://huggingface.co/datasets/mlnomad/imnet1k_stone_wall)
  - [Pop bottle / soda bottle](https://huggingface.co/datasets/mlnomad/imnet1k_pop_bottle_soda_bottle)
  - [Eft](https://huggingface.co/datasets/mlnomad/imnet1k_eft)
  - [Forklift](https://huggingface.co/datasets/mlnomad/imnet1k_forklift)
  - [Clog / geta / patten / sabot](https://huggingface.co/datasets/mlnomad/imnet1k_clog_geta_patten_sabot)
  - [Greater Swiss Mountain dog](https://huggingface.co/datasets/mlnomad/imnet1k_Greater_Swiss_Mountain_dog)
  - [Miniature pinscher](https://huggingface.co/datasets/mlnomad/imnet1k_miniature_pinscher)
  - [Slug](https://huggingface.co/datasets/mlnomad/imnet1k_slug)
  - [King snake / kingsnake](https://huggingface.co/datasets/mlnomad/imnet1k_king_snake_kingsnake)
  Confirm that the downloaded splits match this project protocol; TEST must still use the official ILSVRC-2012 validation images and labels described below.
- **Subset:** keep only the assigned classes and produce deterministic 64 x 64 RGB images. Document the resize/crop and interpolation choices. Convert grayscale and CMYK images to RGB, and record any rejected or converted files. The eventual subset-building script must reproduce the same output from the raw data.
- **Storage and loading:** keep downloaded source images outside the Git repository. Build the small subset where the source data is available, store the processed subset as a single array file in Google Drive, copy it to the Colab VM for each session, and load it into memory. Avoid thousands of individual reads from Drive.
- **TRAIN and VAL:** use up to 1,300 available training images per class. Make one fixed-seed, class-stratified 10% VAL split from those images; the remainder is TRAIN. Save split membership as index files and keep those same splits for both milestones.
- **TEST:** use the 50 official ILSVRC-2012 validation images per class (500 total for the team's classes) and the official validation ground-truth labels. Save their indices. Use TEST only for the final evaluation of each selected model; do not use TEST results, or anything generated from TEST, to choose settings or make project decisions.
- Fit preprocessing statistics and models on TRAIN. Use VAL for choices, early stopping, and comparisons. Keep VAL labels available as specified by the assignment.

## Project milestones

### Milestone 1: VAE and classification

1. Build and document the reproducible 64 x 64 subset and fixed TRAIN/VAL/TEST indices.
2. Implement a convolutional VAE from scratch. Its encoder produces latent means and log-variances; use reparameterized sampling and decode to 64 x 64 RGB. State the reconstruction likelihood and loss scaling. Compare the required latent sizes, beta values (including beta = 1), and KL warm-up settings using a common epoch budget. Record VAL reconstruction error, KL, negative ELBO at beta = 1, active latent units, training time, and peak GPU memory. Select the VAE by a stated VAL criterion.
3. Analyse VAL latent means with a 2D t-SNE or UMAP projection, latent traversals, and cross-class interpolations.
4. Compare a frozen-encoder linear probe, a one-hidden-layer MLP probe, a fine-tuned VAE encoder, a same-architecture supervised baseline, and an ImageNet-1k-pretrained reference. Treat the pretrained model's VAL result as optimistic because its pretraining included these images; compare it with other models on TEST only.
5. Repeat the linear probe, fine-tuned encoder, and supervised baseline with the same saved, class-stratified 10% TRAIN-label subset and three seeds. Report mean and standard deviation.

For image classifiers, use the same augmentation, early-stopping rule, and maximum number of training steps. Limit model hyperparameter trials to eight, report every trial, and reuse selected settings at 10% labels. Report top-1 accuracy, macro-F1, parameters, training and inference time, and peak GPU memory.

### Milestone 2: classifiers, generation, and VAE-GAN

Keep the Milestone 1 splits and selected models unless a documented change is made and reused consistently. Compare a residual CNN, an efficient CNN, and a vision transformer from random initialization. Study SGD with Nesterov momentum, RMSprop, Adam, AdamW, and NAdam on the best architecture. Implement one optimizer update rule and compare it with the library implementation on a small problem.

Use the selected VAE decoder for unconditional and class-conditional generation. Compare a VAE-GAN whose discriminator is trained from scratch. Evaluate generated-image quality with the same FID/KID implementation against TRAIN, use 10,000 generated images per model for these metrics, report classifier agreement for class-conditional samples, and compare the VAE and VAE-GAN representations. Test generated images at ratios 0, 0.25, 0.5, and 1 per real labelled image, at both 10% and 100% labels, for the selected classifier and fine-tuned VAE encoder. An honest negative result is acceptable.

The assignment's required tables, figures, interpretations, cost measurements, failed-run records, and report sections are part of the deliverables. Keep result tables as CSV files under `results/tables/` and figures under `results/figures/`; generate report tables from run records rather than hand-entering values.

## Reproducible runs and checkpoints

- Put settings in `configs/`, set and record seeds, and record the code commit used by each run.
- Every run, including failed or abandoned runs, writes one small JSON file under `results/runs/`. Include the member who ran it, commit hash, full configuration, seed, GPU/hardware, total training time across resumed sessions, peak GPU memory, and final metrics. Resuming updates the same run record.
- Save checkpoints regularly to Google Drive so a Colab disconnect does not lose progress. A resumable checkpoint must include model weights, optimizer state, learning-rate-scheduler state, epoch, and step count. Training scripts must resume from the latest checkpoint.
- Keep every model weight used in a result table in cloud storage. List its storage location and SHA-256 hash in `results/checkpoints.csv`. Provide one evaluation script that can evaluate a listed checkpoint on VAL or TEST.
- Record all tables and figures with enough run IDs/configuration detail to reproduce them. Before each main study (VAE settings, label efficiency, advanced classifiers, optimizer study, VAE vs. VAE-GAN, and generated-image augmentation), add the prediction, reason, and author to `results/predictions.md` and commit it.
- Do not decide from TEST. Evaluate a selected final model on TEST once and record the result.

## Data privacy and GitHub

Keep the GitHub repository **private until marks are published** and add the other four team members and teaching team as collaborators. Never commit or redistribute ImageNet images, raw or processed data arrays, or model checkpoints. Store large data and weights in cloud storage, and share links where appropriate. `.gitignore` excludes common data, archive, cache, log, and checkpoint files; check `git status` before every commit.

## Five-person contribution and history

Every member must work from their own GitHub account, use a consistent commit name and email, and contribute steadily each week. Give the teaching team the repository link, each member's GitHub username, and every name/email used for commits (including a GitHub no-reply email). Write descriptive commit messages and keep authorship visible: do not force-push, use merge commits (disable squash and rebase merging), and do not delete branches before they are merged. Tag the submitted commits `m1-final` and `m2-final`.

Each milestone report must include the requested contribution table derived from Git history (commits, active days, added/removed code lines for the specified source/config file types, other-file counts, and main files), weekly commit chart, the command or script used, and a short statement of each member's work. Marks are individual and the repository history is reviewed as evidence of contribution.

## Local setup

Python 3.10 or newer is a reasonable starting point; use the Python version available in the selected Colab runtime and record it in run records. Create an environment and install the listed packages:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The scaffold does not implement a dataset builder or model yet. Do not start training until the assignment card is recorded, the subset and split indices are ready, and the team has agreed on the experimental defaults.

## Connect this repository to Colab

After the private GitHub repository has been created and this scaffold pushed:

1. Sign in to the GitHub account that can access the private repository. In Google Colab, open **File → Open notebook → GitHub**, authorize GitHub access if prompted, find `imagenet-representation-learning`, and open or create a notebook. Colab can load notebooks stored in GitHub; if the private repository does not appear, check GitHub authorization and repository access.
2. In Colab choose **Runtime → Change runtime type → T4 GPU** (if offered). In a cell, verify the runtime before installing anything:

   ```python
   import torch
   print(torch.__version__)
   print(torch.cuda.is_available())
   if torch.cuda.is_available():
       print(torch.cuda.get_device_name(0))
   ```

3. Clone the private repository into the session. Use the Colab terminal or a notebook cell. For a private repository, authenticate using Colab's GitHub integration or a credential method approved by your team; never put a personal access token in a notebook, source file, or Git history. Do not enable saved credentials in a shared notebook.
4. For a private repository, create a fine-grained GitHub personal access token restricted to this repository with **Contents: read and write**, then add it to Colab's Secrets panel (key icon) as `GITHUB_TOKEN`. Do not paste it into a code cell. In a Colab cell, use a temporary Git askpass helper so the token is not embedded in the clone URL or saved as the repository remote:

   ```python
   import os
   import pathlib
   import subprocess
   from google.colab import userdata

   owner = "YOUR_GITHUB_USERNAME_OR_ORG"
   repo = "imagenet-representation-learning"
   os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN")
   askpass = pathlib.Path("/tmp/github-askpass.sh")
   askpass.write_text(
       '#!/bin/sh\n'
       'case "$1" in\n'
       '  *sername*) printf "%s" "x-access-token" ;;\n'
       '  *assword*) printf "%s" "$GITHUB_TOKEN" ;;\n'
       '  *) exit 1 ;;\n'
       'esac\n',
       encoding="utf-8",
   )
   askpass.chmod(0o700)
   os.environ["GIT_ASKPASS"] = str(askpass)
   os.environ["GIT_TERMINAL_PROMPT"] = "0"
   subprocess.run(
       ["git", "clone", f"https://github.com/{owner}/{repo}.git"],
       check=True,
   )
   ```

   Each member should use their own token and set the repository's Git author name/email to the identity they report to the teaching team before committing. Keep the token out of notebook outputs and never print it.
5. Keep the downloaded class images on your laptop outside the repository, for example `~/datasets/imagenet10/raw/` (Windows: `C:\Users\YOUR_NAME\datasets\imagenet10\raw\`). Point `source.raw_root` in your local `configs/dataset.yaml` at that folder when building the subset there, but do not commit a machine-specific path. Do not put image files under Git-tracked source folders.
6. Mount Google Drive in the notebook and create a durable project folder such as `MyDrive/imagenet-representation-learning/` with `data/raw/`, `data/processed/`, `checkpoints/`, and `runs/` subfolders. If you want to prepare the subset in Colab, put the downloaded class files in `data/raw/`; keep the processed array (for example, `data/processed/imagenet10_64_rgb.npy`), checkpoints, and run artifacts in Drive. Keep split-index files in the repository's `data/indices/` folder as documented there; you can also copy them to Drive as a backup. Grant access only when Colab displays the Drive authorization prompt. Keep image arrays and checkpoints out of GitHub.
7. Clone the repository in Colab under `/content/imagenet-representation-learning/`. For preprocessing in Colab, copy the needed raw files from Drive to a temporary runtime folder under `/content/data/raw/` first; for training, copy the processed array to `/content/data/processed/imagenet10_64_rgb.npy` and load it from there. Write checkpoints and run outputs back to Drive regularly. The `/content/` runtime is temporary and may be cleared when Colab disconnects; do not use it as the only copy of data or results. Avoid thousands of individual reads from Drive.
8. Make and review code changes in the private repository, commit them using your own account and consistent author identity, and push them to GitHub. Keep notebooks in `notebooks/` if they are project deliverables; avoid committing outputs that contain ImageNet images or private data.

Google's Colab FAQ describes loading notebooks from GitHub and notes that free runtimes may terminate without warning. The official Colab I/O notebook documents mounting Drive. These are separate roles: GitHub stores project code; Drive stores data and resumable outputs; Colab provides temporary compute.

## Before the first experiment

- Receive the assignment card and fill the ten class entries in `configs/dataset.yaml`.
- Agree on the preprocessing method, seed, split-index format, VAE defaults, classifier step budget, augmentation, and validation/early-stopping rules; update the configs and document the rationale.
- Create the subset builder and verify that a second run reproduces the same processed images and split indices.
- Create the run-record/checkpoint/evaluation flow before launching long training runs.
- Add the required pre-study prediction and its author to `results/predictions.md` before the study begins.
