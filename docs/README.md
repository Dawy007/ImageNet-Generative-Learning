# ImageNet-10: representation learning and image generation

A course project on ten ImageNet classes at 64 x 64 pixels. Milestone 1 learns compact
codes of the images. Milestone 2 trains classifiers and generates new images.

This README explains **Milestone 2, step 3: new images from the VAE decoder** in detail, and
then [step 4 (VAE-GAN)](#step-4-the-vae-gan) and
[step 5 (generated images as training data)](#step-5-generated-images-as-training-data).
The rest of the project is summarised at the end. The full report is
[`report/milestone2_report.pdf`](../report/milestone2_report.pdf).

- [Status](#status)
- [Step 3 in short](#step-3-in-short)
- [How it works](#how-it-works)
- [Run step 3](#run-step-3)
- [What you get](#what-you-get)
- [Results](#results)
- [Inside the latent space](#inside-the-latent-space)
- [How to read the results](#how-to-read-the-results)
- [Choices to defend in the report](#choices-to-defend-in-the-report)
- [Step 4: the VAE-GAN](#step-4-the-vae-gan)
- [Step 5: generated images as training data](#step-5-generated-images-as-training-data)
- [Milestone 2 tables, figures and report](#milestone-2-tables-figures-and-report)
- [The rest of the project](#the-rest-of-the-project)

## Status

| Part | State |
|---|---|
| Milestone 1: dataset, **plain autoencoder** (not variational), classifiers on its encoder | Done; `ae_z256` was selected, records in `results/ae/` and `results/runs/` |
| Bonus: the VAE, a separate model with a 48-run grid | Done; it is the generator of Milestone 2, records in `results/local_vae/` |
| Milestone 2, step 1: three classifiers | Done; ResNet64 is the best (VAL macro-F1 0.780) |
| Milestone 2, step 2: five optimisers | Done; SGD with Nesterov momentum, learning rate 0.03, was selected |
| **Milestone 2, step 3: new images** | **Done: run on the real dataset. See [the results](#results).** |
| **Milestone 2, step 4: discriminator (VAE-GAN)** | **Done: FID 115.6 against 200.8 for the VAE. See [step 4](#step-4-the-vae-gan).** |
| **Milestone 2, step 5: usefulness at 10 % of the labels** | **Done: at ratio 1 the generated images hurt on VAL. See [step 5](#step-5-generated-images-as-training-data).** |

## Step 3 in short

During its training the VAE rebuilt photographs: image, encoder, code, decoder, image. In step 3
there is no photograph. We make a **new code** ourselves and give it to the decoder, which
turns it into a **new image**. No network is trained.

The question is how to make codes that look like the codes of real images. The answer has
three parts:

1. Encode every TRAIN image and look at where the codes lie.
2. Describe that cloud of codes with a Gaussian: a mean and a covariance.
3. Draw new codes from the Gaussian and decode them.

With one Gaussian for each class, we can ask for an image of a chosen class.

## How it works

### 1. The VAE

We use the VAE run `grid_gaussian_z256_b1`: 256 latent numbers, beta 1, Gaussian
likelihood, 50 epochs. Its VAL error is 0.0118 per pixel.

A VAE encoder does not give one code but a small distribution, with a mean and a variance.
The slides say that **the means serve as the latent codes**, so we use the mean and ignore
the variance.

### 2. Fit the Gaussians

All 11,700 TRAIN images are encoded once, without augmentation. Then we fit:

| Gaussian | Codes | Covariance |
|---|---|---|
| One for all classes | 11,700 | Full |
| One for each of the ten classes | About 1,170 each | Ledoit-Wolf shrinkage |

VAL and TEST images are never used for fitting.

### 3. Draw new codes

The covariance is factorised as `L L^T` (Cholesky). A new code is then

```text
z = mean + L * eps        eps ~ N(0, I)
```

`eps` is random noise, `L` gives it the spread and tilt of the real codes, and the mean
moves it to the right place. Every new `eps` gives a new image. The random seed is fixed,
so a second run gives the same images.

### 4. Decode three sets of images

Each set has 5,000 images:

| Set | Where the codes come from | Purpose |
|---|---|---|
| `standard_normal` | N(0, I) | The simple choice, for comparison |
| `fitted_gaussian` | The Gaussian of all classes | New images of any class |
| `class_conditional` | The ten class Gaussians, 500 images each | New images of a requested class |

### 5. Measure them

- **FID** compares the generated images with all TRAIN images, using features of a
  pretrained InceptionV3 network. Lower is better.
- **Classifier agreement** is the share of class-conditional images that a classifier
  recognises as the requested class.
- **Copy check** finds the nearest TRAIN image of every class-conditional image, to show
  that the decoder does not just repeat its training data.

## Run step 3

### 1. Get the files that are not in Git

| File | Put it in |
|---|---|
| `imagenet10_64_rgb.npz` (the dataset) | `data/processed/` |
| `grid_gaussian_z256_b1_last.pt` (the VAE) | `results/local_vae/checkpoints/` |
| `resnet_best.pt` (the ResNet that judges the images) | `checkpoints/` |

If the dataset or the VAE weights are lost, see [how to make them again](#the-rest-of-the-project).

### 2. Install and run

```bash
git clone https://github.com/Dawy007/ImageNet-Generative-Learning.git
cd ImageNet-Generative-Learning
git checkout feat/m2-step3-generation
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python -m src.analysis.generate_images
```

The settings are in `configs/generation.yaml`. These options replace them for one run:

| Option | Meaning |
|---|---|
| `--data FILE` | Another place for the dataset |
| `--vae-checkpoints-dir FOLDER` | Another folder for the VAE weights |
| `--classifier-checkpoint FILE` | Another place for the classifier weights |
| `--device cuda` or `cpu` | The GPU is used by default when there is one |
| `--skip-fid` | Leave out FID, which is the slow part without a GPU |
| `--skip-agreement` | Leave out classifier agreement, if you do not have the classifier |

The first run downloads the InceptionV3 weights for FID (about 96 MB).

### If it stops with an error

| Message | Reason |
|---|---|
| `VAE checkpoint not found` or `Classifier checkpoint not found` | The file is not in the folder above. |
| `VAL MSE is ... but the record ... says ...` | The VAE weights or the dataset are not the ones of the recorded VAE run. |
| `SHA-256 differs` | The classifier file is not the recorded one. If you retrained it on purpose, change `classifier.sha256` in the config. |

## What you get

`<run>` is `grid_gaussian_z256_b1`.

| File | Content | Slide |
|---|---|---|
| `results/figures/generation_latent_mismatch_<run>.png` | Mean and spread of the real codes, compared with N(0, I) | 22 |
| `results/figures/generation_normal_vs_fitted_<run>.png` | 64 images from N(0, I) next to 64 from the fitted Gaussian (required figure 3) | 23 |
| `results/figures/generation_class_samples_<run>.png` | Eight images of every class (VAE half of required figure 4) | 25 |
| `results/figures/generation_copy_check_<run>.png` | The most suspicious image of every class and its nearest TRAIN image (required figure 6) | 27 |
| `results/tables/table_2_3_generation.csv` | Table 2.3: FID, agreement, VAL error, training time | 27, 39 |
| `results/tables/generation_by_class_<run>.csv` | Agreement and closest TRAIN distance of every class | 27 |
| `results/tables/generation_latent_gaussians_<run>.csv` | Covariance type, number of codes and shrinkage of every Gaussian | 26 |
| `results/runs/generation_<run>.json` | The run record with all settings, scores and SHA-256 hashes | 41 |

## Results

Run on 25 December 2026 with the VAE `grid_gaussian_z256_b1`, 5,000 images per set and seed
473. The full record is `results/runs/generation_grid_gaussian_z256_b1.json`.

| Codes drawn from | FID against TRAIN (lower is better) |
|---|---|
| N(0, I) | 205.7 |
| One Gaussian for all classes | 200.8 |
| One Gaussian per class | **198.7** |

| Classifier check (`resnet`, from Milestone 2 step 1) | Share correct |
|---|---|
| Real VAL images | 78.1 % |
| VAL images rebuilt by the VAE | 20.1 % |
| Class-conditional images (agreement) | 15.4 % |

- **Quality.** The images are very blurry: typical colours and layouts, but rarely a
  recognisable object. The fitted Gaussians improve FID only slightly over N(0, I).
- **Requested class.** Agreement is only a little above the 10 % of guessing. The ResNet is good
  on sharp photographs, but it was never trained on blurry ones: it answers "slug" for 82 % of
  the generated images and for 67 % of the rebuilt VAL images. So the 95.4 % of the slugs does
  not show that the slug images are better. Acorn squash (38.6 %) is the only other class above
  10 %; it is the answer for 9 % of all generated images.
- **Where the loss comes from.** Rebuilt real images already fall from 78.1 % to 20.1 %, so most
  of the loss comes from the VAE's blur, and only the last 5 points from drawing new codes.
- **Copy check.** No sign of copying. The median distance to the nearest TRAIN image is 0.164,
  and the smallest is 0.096. A TRAIN image and its own rebuild differ by 0.093 (median).
- **VAL error** from the mean codes: 0.0105 per pixel.

Eight real VAL images of every class, their VAE rebuilds and eight generated images:

![Real, rebuilt and generated images](../results/figures/generation_real_vs_rebuilt_vs_generated_grid_gaussian_z256_b1.png)

### One Gaussian or a mixture for each class?

We also tried several Gaussians per class. "Own" gives each one its own Ledoit-Wolf
covariance; "shared" gives them different means but one common covariance. Only the way new
codes are drawn changes. The mixtures are fitted to TRAIN codes.

| Gaussians per class | FID | Agreement | VAL log-likelihood of the codes |
|---|---|---|---|
| **1 (main run)** | 198.5 | 15.5 % | **-278.7** |
| 2, own | 198.3 | 15.1 % | -284.7 |
| 3, own | 198.0 | 15.1 % | -284.2 |
| 5, own | not measured | 14.9 % | -286.5 |
| 2, shared | not measured | 15.5 % | -280.6 |
| 3, shared | **197.9** | 15.4 % | -281.0 |
| 5, shared | 198.3 | 15.4 % | -281.6 |
| 10, shared | not measured | 15.3 % | -282.3 |

FID is the mean of three sampling seeds and agreement the mean of ten, so the first row differs
slightly from the tables above. No mixture gives a useful gain: the best FID is only 0.6 lower,
no mixture raises agreement by more than 0.1 points, and among these Ledoit-Wolf models one
Gaussian describes the VAL codes best. We therefore keep one Gaussian per class.

Every run is in `results/tables/generation_mixture_comparison.csv`. To repeat it (about 25
minutes on a small GPU):

```bash
python -m src.analysis.compare_mixtures --fid-methods 1-own 2-own 3-own 3-shared 5-shared
```

## Inside the latent space

These analyses explain the results above. They use the same VAE, seed and judge, train no
network and never use TEST. To repeat them:

```bash
python -m src.analysis.analyse_latent_space              # add --skip-fid for the short version
```

The numbers are in `results/tables/latent_*.csv`.

### Where the codes lie

Means over 1,000 codes of each kind:

| | Real TRAIN codes | Fitted Gaussian | N(0, I) |
|---|---|---|---|
| Distance to the mean code | 13.2 | 13.3 | 16.0 |
| Distance between two codes | 18.8 | 18.9 | 22.6 |
| Distance to the nearest (other) TRAIN code | 13.0 | 13.3 | 16.0 |
| Difference between two decoded images (RMSE) | 0.317 | 0.306 | 0.251 |

- N(0, I) lies **too far out**, but not in another world: the KL term keeps the codes of a VAE
  near N(0, I). That is why FID improves only from 205.7 to 200.8 with the fitted Gaussian.
- N(0, I) gives every latent number a spread of 1. The real spreads go from 0.12 to 1.70, so
  N(0, I) moves the important numbers too little, and its images differ less from each other.
- The fitted Gaussian gets the average distances right, but not their variety: real codes lie
  anywhere from about 4 to 21 from the mean, and fitted samples only from about 11 to 16. The
  real cloud is not exactly Gaussian.

![Real codes, fitted samples and plain noise](../results/figures/latent_code_cloud_grid_gaussian_z256_b1.png)

### Which covariance, and one Gaussian or a mixture

Every model is fitted to four fifths of the TRAIN codes of a class and tested on the rest (five
folds). The table shows the mean log-likelihood of the held-out codes; higher is better.

| Model of each class | All TRAIN labels | Labelled 10 % |
|---|---|---|
| One Gaussian, full covariance | **-252.0** | not usable |
| One Gaussian, Ledoit-Wolf (used in step 3) | -285.6 | -311.9 |
| One Gaussian, scaled Ledoit-Wolf | -253.1 | **-275.3** |
| One Gaussian, diagonal | -276.6 | -279.7 |
| Mixture of 2, diagonal | -269.6 | -279.5 |
| Mixture of 3, diagonal | -268.1 | -278.9 |
| Mixture of 2, own Ledoit-Wolf | -290.7 | not usable |
| Mixture of 3, own Ledoit-Wolf | -291.5 | not usable |
| Mixture of 2, shared Ledoit-Wolf | -287.3 | not usable |
| Mixture of 3, shared Ledoit-Wolf | -287.6 | not usable |

![Covariance estimates and shrinkage](../results/figures/latent_covariances_grid_gaussian_z256_b1.png)

- **Ledoit-Wolf is not the best description of our codes.** It pulls every latent number
  towards one common variance, but our numbers have very different spreads. The shrinkage is
  0.24 to 0.37 with all labels and 0.71 to 0.82 with 10 % of them.
- **Scaling fixes this.** "Scaled" divides every number by its own spread before the shrinkage.
  It is nearly as good as the full covariance with all labels, and the best with 10 %.
- **With 10 % of the labels** a class has 117 codes. That is too few for a full covariance of
  256 numbers, and some mixture components would get fewer than 20 codes.
- **Mixtures** help only the diagonal model. The best single Gaussian beats every mixture.

The images change much less than the likelihood (all labels, means of three sampling seeds):

| Covariance of each class | FID | Agreement |
|---|---|---|
| Full | **197.4** | **16.6 %** |
| Ledoit-Wolf (used in step 3) | 198.5 | 15.3 % |
| Scaled Ledoit-Wolf | 198.9 | 15.6 % |
| Diagonal | 201.8 | 13.8 % |

The full covariance is best in all three seeds, but only by about 1 FID point. We keep
Ledoit-Wolf in the main run, as the slides advise for 256 latent numbers. The diagonal is
clearly worse, so how the numbers move together does matter.

## How to read the results

- **N(0, I) against the fitted Gaussian.** Slide 22 shows N(0, I) failing for a *plain
  autoencoder*. A VAE is trained to keep its codes near N(0, I), so expect a smaller
  difference here. The spread of the means can also be below 1, because the means leave out
  the noise that the VAE adds.
- **FID.** The images are blurry, because the VAE decoder is blurry, and FID punishes blur.
  FID also has a bias: with fewer images it comes out higher. Only compare FIDs made with
  the same library, 5,000 images and the same TRAIN reference.
- **Classifier agreement.** The judge is not perfect: it reaches 78 % accuracy on real VAL
  images, and far less on blurry ones. So compare the agreement with `judge_accuracy_val_real` and
  `judge_accuracy_val_rebuilds` in the run record. The second value shows how much is lost
  through blur alone.
- **Copy check.** The distance is the pixel RMSE on a 0 to 1 scale. A copied image would
  be about as far from its source as a TRAIN image is from its own rebuild. The figure
  prints that distance, so a much larger value means a new image.
- **VAL error.** Table 2.3 rebuilds images from the mean codes. The VAE grid used sampled
  codes, so its value (0.0118) is slightly different.

## Choices to defend in the report

| Choice | Reason |
|---|---|
| VAE `grid_gaussian_z256_b1` | It has the lowest VAL negative ELBO (944.1) of the Gaussian-likelihood runs in `results/local_vae/runs/grid_comparison.csv`. Laplace and MSE runs use another scale and cannot be ranked against it. TEST was not used. |
| Full covariance for all classes together | 11,700 codes are many more than 256 latent numbers. |
| Ledoit-Wolf shrinkage for each class | About 1,170 codes are few for 256 latent numbers. The slides call a full covariance reliable only up to a latent size of about 128. We tested it: [the full covariance is slightly better here](#which-covariance-and-one-gaussian-or-a-mixture), by about 1 FID point. |
| One Gaussian per class, not a mixture | A mixture would split 1,170 codes over several covariances and make each one less reliable. We tested it: [no useful gain](#one-gaussian-or-a-mixture-for-each-class). |
| `torch-fidelity` for FID | One named library, as the slides ask. Step 4 must use the same one. |
| The step 1 ResNet as the judge | It has the best VAL accuracy (78.1 %) of the step 1 classifiers, all trained from scratch. The best step 2 run is the same network trained with SGD and Nesterov momentum, and is practically equal (VAL 78.3 %). |

The code is in `src/analysis/generate_images.py` (the whole workflow),
`src/models/latent_gaussian.py` (fitting and sampling), `src/evaluation/generation.py`
(the three measures) and `src/visualization/generation.py` (the figures). The tests are in
`tests/test_generation.py`.

## Step 4: the VAE-GAN

A discriminator learns to tell TRAIN images from decoder images, and the decoder learns to fool
it. This punishes the blur of the VAE. No pretrained network is used in any loss.

```text
discriminator       hinge loss on TRAIN images, rebuilds and new images
encoder, decoder    (reconstruction + beta KL) / 12,288 + 1 x adversarial + 1 x feature loss
```

The feature loss compares an image and its rebuild inside our own discriminator. The final model
has a residual encoder and decoder (256 latent numbers) and the discriminator of slide 32 with
spectral normalisation. The checkpoint with the lowest FID against TRAIN is kept.

| Generator | FID, fitted Gaussian | FID, one per class | FID, N(0, I) | Agreement | VAL error per pixel | Training |
|---|---|---|---|---|---|---|
| VAE | 200.8 | 198.7 | 205.7 | 15.4 % | **0.0105** | 1 min |
| Larger VAE, no discriminator (control) | 195.3 | 189.7 | 203.2 | 14.6 % | 0.0112 | 13 min |
| **VAE-GAN** | **115.6** | **104.7** | **123.7** | **38.5 %** | 0.0274 | 101 min |

- The images are much sharper, but the rebuilds are less exact.
- The control shows that the gain comes from the discriminator, not from the larger networks.
- Training times are for an RTX 4060 Laptop GPU with 8 GB.
- Eleven trials came before the final run. All records, failures included, are in
  `results/runs/vaegan_t*.json` and `results/tables/vaegan_trials.csv`. The first one, without
  any stabilisation, collapsed.

![New images of every class](../results/figures/m2_class_samples_vae_vs_vaegan.png)

```bash
python -m src.training.train_vaegan --config configs/vaegan/vaegan_final.yaml   # continues after a stop
python -m src.training.train_vaegan --config configs/vaegan/vae_control.yaml
python -m src.analysis.generate_images --config configs/generation_vaegan.yaml
python -m src.analysis.generate_images --config configs/generation_vae_control.yaml
python -m src.analysis.compare_generators --runs grid_gaussian_z256_b1 vae_control vaegan_final \
  --labels "VAE" "Larger VAE" "VAE-GAN"
```

`compare_generators` evaluates a linear probe on TEST once for each encoder. The TEST gate
refuses a second time, so keep `results/test_evals.json`.

| File | Content |
|---|---|
| `src/models/vaegan.py` | Networks, augmentation and loss terms |
| `src/training/train_vaegan.py` | Training, FID during training, stop and resume |
| `src/analysis/compare_generators.py` | FID and KID with 10,000 images, linear probe, rebuilds, interpolation |
| `src/analysis/check_discriminators.py` | How fast each discriminator learns on a frozen decoder |
| `tests/test_vaegan.py` | Tests |

## Step 5: generated images as training data

The best classifier (ResNet64 with the best setting of step 2) is trained at 10 % of the labels,
with and without generated images. The class Gaussians are fitted on the 117 labelled codes of
each class only, so the label budget stays at 10 %. Mean and standard deviation of three seeds:

| Generated images per real image | VAL macro-F1 | TEST macro-F1 | Against ratio 0 (VAL) |
|---|---|---|---|
| 0 | **52.9 ± 0.8 %** | 44.7 ± 2.3 % | |
| 0.25 (extra) | 52.6 ± 2.2 % | 45.3 ± 1.6 % | no real difference |
| 0.5 (extra) | 52.1 ± 0.9 % | 45.3 ± 1.3 % | no real difference |
| 1 | 50.2 ± 0.7 % | 43.6 ± 1.0 % | hurts |

- At ratio 1 the images hurt on VAL. On TEST the difference is within the spread.
- Only 39 % of these images show the requested class to the judge, so many act like wrong labels
  (`python -m src.analysis.check_step5_images`).
- The fine-tuned VAE encoder was also tried; its differences are small and change direction.

```bash
python -m src.training.run_usefulness_study     # 24 runs; finished runs are skipped
```

The settings are in `configs/usefulness.yaml`, the code in
`src/training/run_usefulness_study.py` and the tests in `tests/test_usefulness.py`.

## Milestone 2 tables, figures and report

```bash
python -m src.analysis.milestone2 --final vaegan_final --control vae_control \
  --trials vaegan_t1_plain vaegan_t2_stable vaegan_t3_strong_adv vaegan_t4_fitted_codes \
           vaegan_t5_residual vaegan_t6_r1 vaegan_t7_light_augment vaegan_t8_light_fitted \
           vaegan_t9_large_decoder vaegan_t10_colour_only vaegan_t11_balanced \
  --failed vaegan_t1_plain vaegan_t4_fitted_codes vaegan_t9_large_decoder
python -m src.visualization.architectures       # block diagrams
python -m src.analysis.project_figures           # figures of the autoencoder and the VAE grid
python -m src.analysis.autoencoder_generation    # extra: plain autoencoder against VAE as generators
python -m src.analysis.report_details --networks # more figures; the matrices need weights and dataset
python -m src.analysis.contributions            # contribution table and weekly chart
python report/build_report.py                   # PDF; needs `pip install weasyprint markdown`
```

The member table on the first page is read from `report/members.csv` (member, ID, contribution).
Fill in the empty cells there and build the report again. `autoencoder_generation` needs `results/ae/checkpoints/ae_z256_rerun_last.pt`, a second
training of `ae_z256` with the same settings. Its record is kept in `results/ae/reruns/`, because
`train_classifiers` chooses the autoencoder from all records in `results/ae/runs/`.

To reproduce one number, check a checkpoint of `results/checkpoints.csv`:

```bash
python -m src.evaluation.evaluate_checkpoint --id vaegan_final --split val
```

## The rest of the project

### Dataset

Ten classes, in the fixed order of `configs/dataset.yaml`: 11,700 TRAIN, 1,300 VAL and 500
TEST images. A fixed 10 % of the TRAIN labels is saved for the label-efficiency study.
Choose settings on VAL only. Every final model is evaluated on TEST once.

```bash
python -m src.data.build_hf_subset --confirm-validation-is-official-test
```

This writes `data/processed/imagenet10_64_rgb.npz`. Before you use the flag, check that the
validation splits of the ten Hugging Face repositories are the official ILSVRC-2012
validation images. The flag only records your confirmation. To build from the original
ImageNet folders instead, see `python -m src.data.build_subset --help`.

### VAE

`src/models/vae.py`, trained with `src/training/train_vae.py`. The grid had 48
runs: four latent sizes, four beta values and three reconstruction losses. The comparison is
in `results/local_vae/runs/grid_comparison.csv`. The planned run with KL warm-up has not
been done. The first five VAE runs are in `results/runs/`.

The Colab notebook `notebooks/train_vae_colab.ipynb` still builds the dataset and trains the
VAEs. It clones this repository. Skip
its sections 5c and 5d: they were written for the older classifiers on the VAE encoder.

To train the step 3 VAE again, first fill in and commit the "VAE settings" section of
`docs/predictions.md`, because the trainer refuses to start without it:

```bash
python -m src.training.run_vae_grid --config configs/vae.yaml \
  --data data/processed/imagenet10_64_rgb.npz \
  --latent-dims 256 --betas 1 --methods gaussian \
  --runs-dir results/local_vae/runs --checkpoints-dir results/local_vae/checkpoints \
  --comparison-csv results/local_vae/runs/retrained_comparison.csv
```

This also updates the run record, so step 3 accepts the new weights.

### Plain autoencoder and classifiers

The plain autoencoder (`src/models/autoencoder.py`, four runs in `results/ae/`) is not used
in step 3. The Milestone 1 classifiers are built on its encoder design, so its code must
stay. `ae_z256` was selected, with a VAL error of 0.0098.

| Classifier, 100 % of the labels | VAL macro-F1 | TEST macro-F1 |
|---|---|---|
| Linear probe | 0.367 | 0.317 |
| MLP probe | 0.433 | 0.380 |
| Fine-tuned encoder | 0.566 | 0.508 |
| Supervised encoder, from scratch | **0.592** | **0.529** |
| Pretrained ResNet-18, reference only | 0.971 | 0.943 |

The pretrained network saw ImageNet before, so only its TEST value is a fair reference.
The 10 % label results are in `results/tables/table_1_4_label_efficiency.csv`. The
predictions for these studies are in `results/predictions.md`.

### Tests

```bash
python -m pytest
```

### Rules for the repository

- Do not commit images, `.npz` files or weights. `.gitignore` blocks them.
- Write and commit a prediction before each study.
- Keep the record of every run, failed runs included.

`docs/CODE_GUIDE.md` describes the source files. Its Milestone 1 part still describes
classifiers on the VAE encoder.
