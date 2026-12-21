# Milestone 2, step 3: new images from the decoder

Step 3 makes images from codes that come from no photograph. Nothing is trained: a
distribution is fitted to the TRAIN codes, sampled and decoded.

## Run it

You need three files that are not in Git:

| File | Default location |
|---|---|
| Dataset | `data/processed/imagenet10_64_rgb.npz` |
| Selected autoencoder `ae_z256_last.pt` | `results/ae/checkpoints/` |
| Judging classifier `supervised_encoder_best.pt` | `checkpoints/` |

```bash
python -m pip install -r requirements.txt
python -m src.analysis.generate_images --config configs/generation.yaml \
  --data data/processed/imagenet10_64_rgb.npz \
  --ae-checkpoints-dir results/ae/checkpoints \
  --classifier-checkpoint checkpoints/supervised_encoder_best.pt
```

A GPU is recommended, because FID passes all 11,700 TRAIN images through InceptionV3.
The first run downloads the InceptionV3 weights (about 96 MB). `--skip-fid` and
`--skip-agreement` leave out one measure when a file is not available yet.

The run stops if the classifier's SHA-256 differs from the recorded one, or if the
autoencoder's VAL error differs from its Milestone 1 record.

## Slides to code

| Slide | Requirement | Where |
|---|---|---|
| 22 | N(0, I) samples miss the codes | `generation_latent_mismatch.png` |
| 23 | Encode TRAIN once, fit a Gaussian, show 64 samples next to N(0, I) | `generation_normal_vs_fitted.png` |
| 24 | z = mean + L eps, with the covariance = L L^T | `src/models/latent_gaussian.py` |
| 25 | One Gaussian per class, samples of every class | `generation_class_samples_<run>.png` |
| 26 | TRAIN only; shrinkage for a large latent space | `configs/generation.yaml`, `generation_latent_gaussians.csv` |
| 27 | FID with 5,000 images, classifier agreement, copy check | `src/evaluation/generation.py`, `table_2_3_generation.csv`, `generation_by_class.csv`, `generation_copy_check.png` |

Figures are in `results/figures/`, tables in `results/tables/` and the run record is
`results/runs/generation_ae_z256.json`.

## Choices to state in the report

- **Covariance.** The selected autoencoder has 256 latent numbers. All 11,700 TRAIN codes
  are enough for a full covariance. One class has only about 1,170 codes, and the slides
  call a full covariance reliable up to a latent size of about 128, so the class Gaussians
  use Ledoit-Wolf shrinkage. The shrinkage of every class is written to the table.
- **One Gaussian per class, not a mixture.** A mixture would divide the 1,170 codes of a
  class among several covariances, which makes each estimate less reliable.
- **FID.** `torch-fidelity`, 5,000 generated images against all TRAIN images. FID is
  estimated from a finite sample and is biased upwards; the bias grows as the sample gets
  smaller. Compare only values made with the same library, the same number of images and
  the same reference. Step 4 must therefore keep these settings.
- **Classifier agreement.** The judge learned from sharp photographs and makes mistakes on
  those too. Read the agreement next to `judge_accuracy_val_real` and
  `judge_accuracy_val_rebuilds` in the run record. The rebuild value shows how much is
  lost to the decoder's blur alone.
- **Copy check.** The distance is the pixel RMSE on the [0, 1] scale. The figure shows the
  most suspicious sample of every class, not a hand-picked one. A memorised image would be
  about as far from its source as a TRAIN image is from its own rebuild, so that distance
  is printed as the scale. The run record holds the same share for VAL rebuilds, which are
  certainly not copies.

## After steps 1, 2 and 4

- When steps 1 and 2 have produced the best classifier, change `classifier` in
  `configs/generation.yaml` (`builder`, `kwargs`, `checkpoint`, `sha256`) and run again.
- For step 4, save the new autoencoder as `<run_id>_last.pt` with a run record in the same
  format as Milestone 1, then set `autoencoder.run_id`. The Gaussians are refitted on the
  new codes, and Table 2.3 gets a second row. The class-sample figure has the run ID in its
  name; use another `figures_dir` to keep the other figures of both generators.
- For step 5, call `fit_class_gaussians` with the codes and labels of `label10` only.
