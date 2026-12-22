# Milestone 2, step 3: new images from the decoder

Step 3 makes images from codes that come from no photograph. Nothing is trained: a
distribution is fitted to the TRAIN codes, sampled and decoded.

The generator is the **VAE** `grid_gaussian_z256_b1`. Slide 3 allows this: the
requirements stay the same, the means mu serve as the latent codes, and the model of
step 4 becomes a VAE-GAN. The script also accepts the plain autoencoder `ae_z256`; see
`configs/generation.yaml`.

## Run it

You need three files that are not in Git:

| File | Default location |
|---|---|
| Dataset | `data/processed/imagenet10_64_rgb.npz` |
| Selected VAE `grid_gaussian_z256_b1_last.pt` | `results/local_vae/checkpoints/` |
| Judging classifier `supervised_encoder_best.pt` | `checkpoints/` |

```bash
python -m pip install -r requirements.txt
python -m src.analysis.generate_images --config configs/generation.yaml \
  --data data/processed/imagenet10_64_rgb.npz \
  --ae-checkpoints-dir results/local_vae/checkpoints \
  --classifier-checkpoint checkpoints/supervised_encoder_best.pt
```

A GPU is recommended, because FID passes all 11,700 TRAIN images through InceptionV3.
The first run downloads the InceptionV3 weights (about 96 MB). `--skip-fid` and
`--skip-agreement` leave out one measure when a file is not available yet.

The run stops if the classifier's SHA-256 differs from the recorded one, or if the
VAE's VAL error differs from its Milestone 1 record.

## Slides to code

| Slide | Requirement | Where |
|---|---|---|
| 22 | N(0, I) samples miss the codes | `generation_latent_mismatch_<run>.png` |
| 23 | Encode TRAIN once, fit a Gaussian, show 64 samples next to N(0, I) | `generation_normal_vs_fitted_<run>.png` |
| 24 | z = mean + L eps, with the covariance = L L^T | `src/models/latent_gaussian.py` |
| 25 | One Gaussian per class, samples of every class | `generation_class_samples_<run>.png` |
| 26 | TRAIN only; shrinkage for a large latent space | `configs/generation.yaml`, `generation_latent_gaussians_<run>.csv` |
| 27 | FID with 5,000 images, classifier agreement, copy check | `src/evaluation/generation.py`, `table_2_3_generation.csv`, `generation_by_class_<run>.csv`, `generation_copy_check_<run>.png` |

Figures are in `results/figures/`, tables in `results/tables/` and the run record is
`results/runs/generation_<run>.json`.

## Choices to state in the report

- **Which VAE.** `grid_gaussian_z256_b1` has the lowest VAL negative ELBO (944.1) of the
  Gaussian-likelihood runs. The Laplace and MSE runs use another objective scale, so they
  cannot be ranked against it. TEST was not used.
- **N(0, I) is not a bad choice for a VAE.** Slide 22 describes a plain autoencoder, whose
  codes lie anywhere. The KL term pulls the codes of a VAE towards N(0, I), so expect the
  two halves of the figure to differ less. The Gaussian is fitted to the means, which leave
  out the posterior noise, so its spread can be smaller than 1.
- **Reconstruction error.** Table 2.3 decodes the means. The Milestone 1 value of the VAE
  (0.0118) used sampled codes, so the two numbers differ slightly.

- **Covariance.** The selected VAE has 256 latent numbers. All 11,700 TRAIN codes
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
- For step 4 (VAE-GAN), save the new model as `<run_id>_last.pt` with a run record in the same
  format as Milestone 1, then set `autoencoder.run_id`. The Gaussians are refitted on the
  new codes, Table 2.3 gets a second row, and every figure has the run ID in its name.
- For step 5, call `fit_class_gaussians` with the codes and labels of `label10` only.
