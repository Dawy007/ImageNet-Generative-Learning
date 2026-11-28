# Code guide

This guide is a map of the project: what each source file is responsible for,
what its main functions and classes do, which settings control its behavior,
and how data and artifacts move through the workflow. It covers the runnable
Python source under `src/`, the tests under `tests/`, the YAML configuration,
and the Colab notebook. The configuration and variable notes below describe
the current checked-in defaults; a command-line override or the Colab notebook
can change some values at runtime. Generated datasets, checkpoints, and
training results are outputs, not source code.

The Python function lists below describe the important callable API rather
than every import or temporary local variable. Names beginning with `_` are
module-private helpers, generally used only by the file that defines them.

## What the project includes

The repository contains five main parts:

1. **Data preparation** (`src/data/`) reads source images, converts them to a
   consistent format, assigns project-local class labels, builds the
   reproducible TRAIN/VAL/TEST splits, and stores them in an NPZ plus index
   files. There are separate builders for raw ILSVRC-style folders and
   class-specific Hugging Face repositories.
2. **Models and metrics** (`src/models/`) implements the convolutional VAE,
   its reconstruction/KL objective and validation metrics, and the
   classifier architectures used in the representation and label-efficiency
   comparisons.
3. **Training** (`src/training/`) provides command-line runners for individual
   VAE experiments and the classifier experiment suite. Both runners save
   records and checkpoints so runs can be compared and resumed.
4. **Utilities and analysis** (`src/utils/`, `src/analysis/`) support
   checkpoint recovery, reproducibility records, pre-study prediction checks,
   the one-time TEST-evaluation gate, trial tracking, and final tables/figures.
5. **Experiment setup and verification** (`configs/`, `notebooks/`, `tests/`)
   stores the experiment settings, the Colab/Drive execution sequence, and
   synthetic tests that exercise the important behavior without downloading
   ImageNet.

## Project flow

1. `configs/dataset.yaml` defines class order, image preprocessing, split sizes,
   source data, and dataset-report paths.
2. `src/data/build_subset.py` or `src/data/build_hf_subset.py` builds one
   reproducible NPZ dataset and saves the fixed split indices.
3. `src/training/train_vae.py` trains each VAE setting in `configs/vae.yaml`.
   It saves checkpoints and run records, and selects settings using VAL
   measurements.
4. `src/training/train_classifiers.py` chooses the best VAE by VAL negative
   ELBO, then runs the full-label and 10%-label classifier comparisons.
5. `src/analysis/milestone1.py` turns the saved data report, run records, and
   checkpoints into the Milestone 1 CSV tables and figures.
6. `notebooks/train_vae_colab.ipynb` provides the Colab/Drive sequence for
   running those steps. TEST is kept for final evaluation and not model
   selection.

The core image representation is a uint8 NHWC array with shape
`(N, 64, 64, 3)`. `src/data/dataset.py` changes it to float32 NCHW tensors in
`[0, 1]` for PyTorch. The VAE uses the complete TRAIN split and VAL for
selection; classifier probes use latent means from the selected VAE, while
image classifiers receive image tensors. TEST is reserved for final evaluation
and is guarded by `src/utils/test_gate.py`.

## Source files and functions

### Package initializers

`src/__init__.py`, `src/data/__init__.py`, `src/models/__init__.py`,
`src/training/__init__.py`, `src/analysis/__init__.py`,
`src/utils/__init__.py`, `src/evaluation/__init__.py`, and
`src/visualization/__init__.py` mark their directories as Python packages.
They do not define additional functions; the subpackage initializers contain
short module docstrings.

### `src/data/preprocess.py`

Provides deterministic conversion of source images to the model's 64 x 64 RGB
input format.

- `LoadInfo`: records the source image mode and whether RGB conversion was
  needed.
- `resize_short_side_center_crop(img, size)`: scales the short image edge to
  `size` using Pillow's box filter, then takes a centered square crop.
- `load_and_resize(path, size)`: opens and fully decodes a file, converts it to
  RGB, applies the resize/crop, and returns a uint8 NumPy array plus `LoadInfo`.
  Unreadable images raise so a dataset builder can record them as rejected.

### `src/data/splits.py`

Creates and checks the stable dataset indices.

- `make_train_val_split(y_trainval, val_frac, seed)`: creates class-stratified
  TRAIN and VAL indices, sorted and represented as int64 arrays.
- `make_label_subset(y_trainval, train_idx, frac, seed)`: selects a
  class-stratified subset from TRAIN for the label-efficiency study.
- `check_splits(y_trainval, train_idx, val_idx, y_test, n_classes,
  test_per_class)`: raises an assertion if TRAIN and VAL overlap, fail to cover
  the pool, or TEST has the wrong count per class.

### `src/data/dataset.py`

Defines the training input structure and converts stored arrays for PyTorch.

- `Data`: holds `x_trainval` / `y_trainval` (the combined train-and-validation
  image/label pool), `x_test` / `y_test` (held-out test data), and `train_idx`,
  `val_idx`, and `label10_idx` (indices into the train/validation pool). The
  arrays remain uint8 until converted for a model.
- `Data.split(name)`: returns images and labels for `train`, `val`, `label10`,
  or `test`.
- `load_npz(path)`: reads arrays from the dataset NPZ and constructs `Data`.
- `to_tensor(x_uint8, device)`: changes NHWC uint8 image arrays to NCHW
  float32 tensors in `[0, 1]` on the requested device.
- `batches(x, batch_size, shuffle, generator)`: yields tensor batches, using a
  supplied random generator when shuffling.
- `train_channel_stats(x_uint8_train)`: computes per-channel mean and standard
  deviation using TRAIN images only.

### `src/data/build_subset.py`

Builds the dataset from raw ILSVRC-style train and validation folders.

- `MAX_PER_CLASS`: default upper bound of 1,300 source training images loaded
  for each configured class.
- `IMG_EXTS`: recognized image suffixes (`.jpeg`, `.jpg`, `.png`); files are
  sorted so source traversal is deterministic.
- `sha256_of_arrays(**arrays)`: hashes sorted array names, shapes, dtypes, and
  contents to identify a processed dataset.
- `list_images(folder)`: returns supported image files in stable sorted order.
- `devkit_val_wnids(gt_txt, meta_mat)`: uses the official validation
  ground-truth IDs and devkit metadata to obtain a WordNet ID for each
  validation image.
- `build(classes, train_dir, val_dir, val_wnids, size, max_per_class)`: loads
  up to the configured per-class TRAIN limit, selects TEST images using the
  official validation labels, converts images, and returns arrays plus a
  conversion/rejection report.
- `main()`: parses paths and config, builds the arrays and fixed splits, saves
  the NPZ, index files, report, class-count manifest, and content hash.

### `src/data/build_hf_subset.py`

Builds the same NPZ format using the configured class-specific Hugging Face
datasets.

- The `huggingface` section in `configs/dataset.yaml` controls repository IDs,
  revision, split names, and per-class image limits. Class-list order is
  significant: it determines labels `0` through `9`.
- `normalized_name(value)`: normalizes capitalization and punctuation for
  comparing source class names with configured names.
- `source_label(split, expected_name)`: verifies a source split contains one
  label and that its decoded label name matches the expected class.
- `process_images(split, count, repo_id, split_name, local_label, report)`:
  loads the requested source rows, converts/resizes them, and records
  conversion or decoding problems.
- `main()`: requires explicit confirmation before using Hub validation splits
  as project TEST, checks class order and labels, downloads/processes each
  class, makes fixed splits, and writes the NPZ, indices, source-row list,
  report, and manifest.

### `src/models/vae.py`

Implements the convolutional variational autoencoder and its loss.

- `_down(c_in, c_out)`: creates a convolution, batch normalization, and
  LeakyReLU downsampling block.
- `_up(c_in, c_out)`: creates a transposed-convolution upsampling block with
  batch normalization and ReLU.
- `Encoder.__init__(latent_dim)`: creates convolutional layers and separate
  fully connected heads for latent mean and log variance.
- `Encoder.forward(x)`: maps images to `(mu, logvar)`.
- `Decoder.__init__(latent_dim)`: creates the dense projection and
  transposed-convolution layers that reconstruct images.
- `Decoder.forward(z)`: maps latent vectors to RGB images in `[0, 1]`.
- `VAE.__init__(latent_dim)`: joins the encoder and decoder.
- `VAE.encode(x)`: returns the encoder's posterior mean and log variance.
- `VAE.reparameterize(mu, logvar, eps)`: samples a latent value using
  `mu + exp(logvar / 2) * eps`, preserving gradients through the sample.
- `VAE.decode(z)`: reconstructs images from latent vectors.
- `VAE.forward(x)`: encodes, samples, decodes, and returns reconstruction,
  mean, and log variance.
- `kl_per_dim(mu, logvar)`: computes each latent dimension's KL divergence
  from a unit Gaussian.
- `vae_loss(x_hat, x, mu, logvar, beta, sigma2, reconstruction_likelihood, laplace_scale)`:
  sums Gaussian squared error, Laplace absolute error, or raw squared error
  (`mse`) over pixels and KL over latent dimensions for each image, then
  averages over the batch. Gaussian remains the default; the other objectives
  are selectable experiments.
- `beta_at_step(step, beta, warmup, warmup_steps)`: returns constant beta or
  the linear warm-up value at the given step.

### `src/models/metrics.py`

- `ACTIVE_THRESHOLD`: minimum variance of an encoder mean dimension over VAL
  examples for that dimension to count as an active latent unit (`0.01`).
- `evaluate_vae(model, x, sigma2, batch_size, seed, reconstruction_likelihood, laplace_scale)`:
  evaluates the VAE reproducibly and returns pixel MSE, the configured
  likelihood's reconstruction term and beta=1 negative ELBO, KL, active-unit
  count, and mean KL per dimension. It restores the model's previous mode.

### `src/models/classification.py`

Defines the model architectures and shared image augmentation used in the
classifier study.

- `LatentProbe.__init__(latent_dim, num_classes, hidden_dim)`: creates either
  a linear classifier or a one-hidden-layer MLP for VAE latent means.
- `LatentProbe.forward(features)`: produces class logits from latent features.
- `EncoderClassifier.__init__(latent_dim, num_classes, encoder_state)`: makes
  a VAE-shaped encoder and classification head; optionally initializes the
  encoder from a trained VAE.
- `EncoderClassifier.forward(images)`: classifies using the encoder's
  posterior mean.
- `PretrainedResNet18.__init__(num_classes)`: loads ImageNet-pretrained
  ResNet-18 weights, replaces its output layer with the project class count,
  and registers ImageNet normalization values.
- `PretrainedResNet18.forward(images)`: resizes inputs to 224 x 224, applies
  ImageNet normalization, and returns logits.
- `augment_images(images)`: performs the shared random horizontal flips and
  brightness/contrast/saturation jitter, then clips pixels to `[0, 1]`.

### `src/training/train_vae.py`

Runs one VAE configuration, resumes it when a matching checkpoint exists,
validates on VAL, and writes metrics and curves.

- `epoch_order(n, seed, epoch)`: returns a deterministic shuffle for one
  epoch, so a resumed run can recreate the same data order.
- `_flatten_config(cfg)`: extracts and validates the nested YAML options used
  by the trainer; rejects unsupported likelihoods and optimizers.
- `_resolve_step_budget(cfg, steps_per_epoch)`: converts the configured epoch
  budget to steps, or uses a step budget; rejects missing, non-positive, or
  conflicting budgets.
- `train(cfg, data, device, quiet, live_plot)`: seeds random generators, loads
  TRAIN/VAL, trains the VAE, evaluates VAL at configured intervals, checkpoints
  progress, updates the run record with metrics/history, and refreshes the
  live progress graph unless disabled or in quiet mode.
- `write_curves(cfg, history)`: writes the run's validation history to a CSV
  under `results/tables/curves/`; the trainer refreshes this file at validation
  intervals so partial runs retain their curve data.
- `_update_live_plot(history, run_name, state)`: plots TRAIN/VAL reconstruction
  and KL alongside validation pixel MSE, negative ELBO, and active-unit count.
  It shows a Matplotlib window when an interactive backend is available and
  updates `results/figures/<run-name>_live.png` otherwise.
- `main()`: parses command-line options, applies overrides to the YAML
  configuration, checks that the required VAE pre-study prediction is filled,
  and starts training. `--no-live-plot` disables the live graph window while
  preserving CSV history output.

### `src/training/run_vae_grid.py`

Runs a Cartesian product of reconstruction objectives, latent dimensions, and
beta values by invoking the normal VAE trainer once per unique combination.
The defaults are 3 methods (`gaussian`, `laplace`, `mse`), 4 latent dimensions
(`32,64,128,256`), and 4 beta values (`0.25,0.5,1,4`), for 48 sequential runs.
It asks for confirmation because the sweep can take a long time. Each run has
its own checkpoint and JSON record; rerunning the same grid resumes compatible
checkpoints and rejects records whose principal configuration no longer
matches. At completion it writes a CSV containing the validation pixel MSE,
reconstruction term, KL, beta=1 objective, active-unit count, and run time.

- `METHODS`: accepted reconstruction objectives.
- `_parse_latent_dims`, `_parse_betas`, `_parse_methods`: validate the
  comma-separated grid axes.
- `_beta_slug` and `_run_id`: create stable, filesystem-friendly run names.
- `_write_comparison`: combines finished run records into the comparison CSV.
- `main()`: loads the VAE config, applies local path overrides, confirms and
  runs every combination, and writes the comparison table.

### `src/training/train_classifiers.py`

Trains the required Milestone 1 classifiers and their repeated 10%-label
experiments.

- `select_vae_run(run_dir)`: selects a finished VAE run with the lowest VAL
  negative ELBO.
- `load_vae(vae_run, checkpoint_dir, device)`: loads that VAE's checkpoint and
  sets it to evaluation mode.
- `encode_means(model, images, batch_size)`: batches images through the VAE
  encoder and returns posterior means without computing gradients.
- `classification_metrics(logits, labels, classes)`: computes accuracy,
  macro-F1, and class predictions.
- `evaluate(model, images, labels, classes, features, batch_size)`: computes
  predictions, cross-entropy, accuracy, macro-F1, and inference timing. For
  probes, `features` contains latent vectors instead of images.
- `_make_model(kind, latent_dim, classes, vae_state)`: constructs the
  requested probe, fine-tuned encoder, supervised encoder, or pretrained
  ResNet-18.
- `_parameter_count(model)`: counts trainable and non-trainable model
  parameters.
- `_atomic_json(path, value)`: writes JSON through a temporary file before
  replacing the destination.
- `run_one(...)`: performs one classifier run: selects full or 10%-label
  training indices, creates or resumes the model, trains with shared
  augmentation and VAL macro-F1 stopping, saves last/best checkpoints, applies
  the one-time TEST gate, and writes the run metrics and predictions.
  Its nested `evaluate_test()` evaluates TEST once, saves true/predicted
  labels, and returns the metrics to the TEST gate.
- `run_experiments(config_path, data_path, phase)`: loads the data and
  selected VAE, precomputes latent means, builds the requested full-label
  and/or 10%-label job list, then calls `run_one` for each job.
- `main()`: parses phase/config/data arguments, requires the relevant
  pre-study predictions, and starts the experiments.

### `src/analysis/milestone1.py`

Reads dataset artifacts, run records, and checkpoints to build the Milestone 1
CSV tables and plots. It uses VAL for model selection and reads TEST
predictions already saved by the classifier workflow for the final confusion
matrix.

- `_read_yaml(path)`: reads one YAML config.
- `_write_csv(path, rows, columns)`: creates parent directories and writes
  dictionaries as a CSV, using supplied columns or the first row's keys.
- `_load_vae(run, checkpoint_dir, device)`: constructs and loads a VAE from a
  run record and checkpoint.
- `_save_grid(images, path, titles, nrows, ncols, figsize)`: saves a titled
  image grid as a PNG.
- `_dataset_artifacts(data, classes, output, manifest, report_path)`: copies
  the dataset class-count manifest, exports data-quality and split-hash
  tables, and makes a TRAIN example grid.
- `_vae_table_and_curves(runs_dir, output)`: checks that six finished VAE
  runs exist, selects the one with lowest VAL negative ELBO, writes the VAE
  comparison table, and plots reconstruction and KL training curves.
- `_classifier_tables_and_curves(runs_dir, output)`: writes full-label
  classifier metrics and 10%-label mean/standard-deviation tables, plots
  classifier histories, checks the required runs, and selects the best
  non-pretrained classifier by VAL macro-F1.
- `_checkpoint_sha256(path)`: computes a checkpoint SHA-256 digest in chunks.
- `_checkpoint_index(vae_runs, classifier_runs, vae_checkpoint_dir,
  classifier_checkpoint_dir, output)`: writes each model's cloud location and
  checkpoint hash to `checkpoints.csv`.
- `_vae_analysis(data, classes, selected_run, checkpoint_dir, output, device)`:
  uses VAL data and the selected VAE to save original/reconstruction grids,
  a t-SNE or UMAP latent projection, latent traversals, class interpolations,
  and per-dimension active-unit values.
- `_confusion_matrix(best, classes, output, runs_dir)`: loads the selected
  classifier's previously saved TEST predictions, writes confusion CSVs, and
  plots the TEST confusion matrix.
- `build_artifacts(data_path, dataset_config, vae_config, classifier_config,
  output_dir)`: orchestrates all table, figure, hash, and model-selection
  outputs.
- `main()`: parses input/config/output paths and calls `build_artifacts`.

### `src/utils/checkpoint.py`

- `save_checkpoint(path, model, optimizer, step, extra, scheduler, epoch)`:
  saves model/optimizer/scheduler state, epoch and step, random-number
  generator states, and extra run data. It writes to a temporary path and
  atomically replaces the checkpoint.
- `load_checkpoint(path, model, optimizer, scheduler, map_location)`: restores
  supplied model/optimizer/scheduler state and random generators; returns the
  step and extra data.

### `src/utils/run_record.py`

Tracks reproducibility and cumulative run status in JSON.

- `git_commit()`: returns the current Git commit hash, or `"unknown"` if not
  available.
- `git_user()`: returns the configured Git author name, or `"unknown"`.
- `gpu_name()`: returns the active GPU name or `"cpu"`; returns `"unknown"` if
  PyTorch/device inspection fails.
- `RunRecord.__init__(...)`: creates a run record or reopens an existing one
  while preserving its prior metrics and accumulated time.
- `RunRecord.add_time(seconds)`: adds elapsed wall-clock time to the record.
- `RunRecord.update_metrics(metrics)`: merges metrics into the record.
- `RunRecord.set_peak_mem(mb)`: stores the maximum observed memory use.
- `RunRecord.finish(status)`: adds final elapsed time and writes the final
  status.
- `RunRecord.save()`: persists the JSON record using a temporary file.
- `load_all_runs(runs_dir)`: reads all JSON run records in sorted filename
  order.

### `src/utils/test_gate.py`

- `TestAlreadyUsed`: exception raised when a model ID is already recorded as
  evaluated on TEST.
- `sha256_file(path, chunk)`: computes a file's SHA-256 digest incrementally.
- `evaluate_test_once(model_id, ckpt_path, fn, log_path)`: refuses to evaluate
  an already-seen model ID, hashes its checkpoint, runs the supplied evaluation
  callback once, and writes metrics and hash to the TEST log.

### `src/utils/predictions.py`

- `require_filled_predictions(path, sections)`: checks the requested
  pre-study sections for required non-empty, non-`PENDING` values and raises a
  helpful error if the prediction record is incomplete.

### `src/utils/ledger.py`

- `MAX_TRIALS`: default maximum number of distinct trials per model (`8`);
  re-registering an existing trial ID is treated as a resume, not a new trial.
- `TrialLimitExceeded`: exception raised when a model exceeds its allowed
  number of distinct trials.
- `register_trial(model, trial_id, config, path, max_trials)`: records a
  distinct model/config trial, treats re-registering the same ID as a resume,
  and prevents registering trial nine by default.
- `trials_used(model, path)`: returns the number of registered trials for a
  model.

### Evaluation and visualization packages

`src/evaluation/__init__.py` and `src/visualization/__init__.py` are package
initializers. The current Milestone 1 result-generation implementation is in
`src/analysis/milestone1.py`; these package folders do not currently define
additional runnable evaluator or plotting functions.

## Test files

Tests use small synthetic data; they do not require downloading ImageNet.

### `tests/conftest.py`

- `_save(path, mode, size, seed)`: creates a deterministic synthetic image in
  the requested mode.
- `fake_imagenet(tmp_path)`: pytest fixture that builds small train/validation
  folders including RGB, grayscale, CMYK, RGBA, non-square, small, other-class,
  and corrupt-image cases.

### `tests/test_data.py`

- `test_preprocess_shape_dtype_and_modes`: checks output size, channel count,
  dtype, and conversion of non-RGB images.
- `test_preprocess_is_deterministic`: checks identical output for repeated
  preprocessing.
- `test_preprocess_rejects_corrupt`: checks unreadable files raise.
- `test_builder_counts_rejections_and_conversions`: checks the builder reports
  conversions and corrupt files and produces the expected class arrays.
- `test_builder_reproduces_identical_hash`: checks repeated builds produce
  identical hashes.
- `test_builder_label_count_mismatch_fails`: checks mismatched validation
  labels and files fail.
- `test_splits_disjoint_stratified_and_deterministic`: checks fixed-seed
  stratified TRAIN/VAL indices are disjoint, complete, and repeatable.
- `test_label_subset_is_stratified_subset_of_train_and_fixed`: checks the
  label-efficient subset is fixed, class-balanced, and drawn only from TRAIN.
- `test_check_splits_catches_leak_and_bad_test`: checks split validation
  detects overlap and incorrect per-class TEST counts.

### `tests/test_vae.py`

- `test_shapes_and_output_range`: checks encoder/decoder/VAE tensor shapes and
  that reconstructed pixels are in `[0, 1]`.
- `test_kl_matches_torch_distributions`: compares the manual KL formula with
  PyTorch's distribution implementation.
- `test_reparameterisation_passes_gradient_to_mu_and_logvar`: checks gradients
  flow through the stochastic latent sampling formula.
- `test_loss_sums_over_pixels_not_averages`: protects the intended loss
  scaling.
- `test_beta_warmup_schedule`: checks constant-beta and warm-up cases.
- `test_active_units_counts_only_informative_dimensions`: checks active latent
  unit counting on a fake encoder with known varying dimensions.
  Its local `Fake.encode(x)` returns known posterior means/log variances, and
  `Fake.decode(z)` returns a shape-correct dummy reconstruction for the metric
  test.
- `test_evaluate_is_repeatable_and_restores_train_mode`: checks deterministic
  evaluation and restoration of the model's previous mode.
- `_tiny_data(n, seed)`: creates a small in-memory `Data` object for trainer
  tests.
- `_cfg(tmp_path, steps, name)`: creates a minimal trainer config pointing
  checkpoints and run records at the test's temporary directory.
- `test_vae_can_overfit_a_small_batch`: sanity-checks that optimization can
  substantially reduce loss on a fixed synthetic batch.
- `test_training_resume_is_exact`: compares uninterrupted training with a
  checkpointed/resumed run and checks cumulative run metadata.

### `tests/test_utils.py`

- `test_ledger_refuses_ninth_trial_but_allows_reregistering`: checks trial
  limits and resume behavior.
- `test_test_gate_allows_one_evaluation_per_model`: checks that the gate
  permits one evaluation and blocks a second.
- `test_run_record_resume_accumulates_time_and_sessions`: checks resumed run
  records preserve metrics and accumulate sessions/time.
- `test_checkpoint_roundtrip_restores_everything`: checks checkpoint
  round-tripping restores model parameters, optimizer state, and random
  generator state.

### `tests/test_scaffold.py`

- `test_starter_configs_parse_and_have_required_sections`: checks the
  project YAML files parse and contain expected top-level keys.
- `test_dataset_config_keeps_assignment_classes_pending`: ensures the
  assignment-specific ImageNet classes are not silently fabricated.
- `test_required_project_directories_exist`: checks expected project
  directories exist.

## Configuration and project-support files

The YAML files are the main experiment controls. Paths are interpreted relative
to the working directory unless an absolute path is given. The Colab notebook
creates temporary YAML copies so it can point large data/checkpoint outputs at
Drive without modifying the repository's tracked defaults.

### `configs/dataset.yaml`

Controls source data, label mapping, preprocessing, splits, and dataset output.

- `assignment_card_status`: records the status of the team's class assignment
  information; it is descriptive metadata.
- `class_count`: expected number of classes.
- `classes`: ordered list of class `name`, ImageNet `wordnet_id`, and
  `assigned_label`. The list order is the project's integer label mapping.
- `source.kind` and `source.raw_root`: identify the source mode and default
  root for the raw-folder builder. `raw_root` is not used by the Hugging Face
  builder.
- `huggingface.revision`, `train_split`, and `validation_split`: choose the
  Hub revision and source split names. Pin `revision` for final reproducibility.
- `huggingface.train_limit_per_class` and `test_examples_per_class`: cap the
  number of source rows used per class.
- `huggingface.classes`: ordered `{name, repo_id}` entries that map each
  project class to a Hub dataset.
- `preprocessing.output_height` / `output_width`, `color_mode`,
  `grayscale_conversion`, `cmyk_conversion`, `resize_crop_method`,
  `interpolation`, and `reject_policy`: document the intended image transform
  and how unusual or unreadable files are handled. The current implementation
  produces 64x64 RGB images, using a deterministic short-side resize followed
  by a center crop.
- `splits.seed`, `validation_fraction`, and `validation_stratified`: define the
  reproducible TRAIN/VAL split. `test_source` and
  `official_test_images_per_class` describe the held-out test source and
  expected class balance. `index_directory` and `index_format` specify where
  fixed split indices are stored.
- `artifacts.processed_array`, `manifest`, and `dataset_report`: name the
  combined NPZ, per-class count manifest, and detailed processing report.

### `configs/vae.yaml`

Controls the default VAE training run.

- `run_name`: identifier used in the run record and checkpoint filename.
- `seed`: random seed for model initialization, data order, and evaluation.
- `data_config` / `data_file`: dataset configuration reference and processed
  NPZ path.
- `model.input_channels`, `image_size`, and `latent_dim`: input shape and size
  of the VAE's latent representation.
- `objective.reconstruction_likelihood`: `gaussian` by default; `laplace` is
  and `mse` are also implemented. `sigma2` is the Gaussian observation
  variance, `beta` weights the KL term, `kl_warmup` toggles its schedule, and
  `kl_warmup_steps` is the warm-up duration. `laplace_scale` is used when the
  Laplace objective is selected.
- `training.epochs` or `training.max_steps`: sets the total training budget;
  choose one rather than both. `batch_size`, `optimizer`,
  `learning_rate`, and `device` control optimization and compute placement.
  `validation_every_steps` and `checkpoint_every_steps` set evaluation and
  save intervals.
- `output.run_record_dir` / `checkpoint_dir`: store JSON run records and
  resumable checkpoints. The Colab notebook rewrites these to Drive paths.

### `configs/classification.yaml`

Controls the classifier and representation comparisons.

- `seed`, `data_config`, and `data_file`: base random seed and dataset paths.
- `num_classes`, `input_channels`, and `image_size`: classifier output count
  and input dimensions.
- `vae_selection_metric`: criterion for selecting the VAE used by probes and
  encoder classifiers (`val_neg_elbo_min`).
- `training.max_steps`, `batch_size`, `optimizer`, `learning_rate`, and
  `weight_decay`: optimization budget and optimizer parameters.
  `validation_every_steps` and `early_stopping_patience` determine how often
  VAL is checked and how many checks without improved macro-F1 are tolerated.
  `augmentation` selects the shared image augmentation; `num_workers`,
  `checkpoint_every_steps`, and `device` control data loading, checkpoint
  frequency, and compute.
- `label_efficiency.fraction`: proportion of TRAIN labels used for reduced-data
  runs. `subset_seed` and `subset_index_file` fix and persist that subset;
  `repeat_seeds` are independent training repetitions on the same subset.
- `output.run_record_dir`, `checkpoint_dir`, and `test_eval_file`: locations
  for run JSON, model checkpoints, and the one-time TEST evaluation log.

### `configs/generation.yaml`

This is a Milestone 2 planning template, not a current generation-training
implementation.

- `seed`: reproducibility seed.
- `vae_checkpoint_id`: selected Milestone 1 VAE checkpoint; currently
  `PENDING`.
- `class_conditional_method`: intended class-conditioning approach; currently
  `PENDING`.
- `quality_metrics.implementation`: the FID/KID implementation to use
  consistently; currently `PENDING`. `reference_split`,
  `generated_images_per_model`, and `fid_kid_seed` define the reference,
  sample count, and metric sampling seed.
- `synthetic_training.ratios_per_real_labeled_image` and `label_fractions` set
  planned synthetic-to-real ratios and label fractions.
  `repeat_seeds` controls repeated runs.
- `output.run_record_dir` and `checkpoint_dir` specify planned output paths.

### Colab notebook variables

`notebooks/train_vae_colab.ipynb` is the runnable orchestration layer rather
than another model implementation.

- `GITHUB_OWNER` and `REPO_NAME` choose the GitHub project to clone or update.
  `GITHUB_TOKEN` is read from Colab Secrets through `userdata`; it should not
  be written into notebook source or printed.
- `DRIVE_PROJECT` is the persistent project directory. `DRIVE_DATA`,
  `DRIVE_CKPT`, `DRIVE_RUNS`, `DRIVE_INDICES`, and `DRIVE_TABLES` split data,
  checkpoints, records, split metadata, and dataset reports into Drive
  subfolders.
- `HF_CACHE` and `HF_HOME` point Hugging Face's download cache at the Colab
  VM. `USE_HF_TOKEN` controls whether the optional `HF_TOKEN` secret is read.
- `NPZ_PATH` is the persistent processed dataset; `LOCAL_NPZ` is its temporary
  copy on the Colab VM for faster training reads.
- `vae_config` and `classifier_config` are in-memory copies of the repository
  YAML. The notebook redirects their data, checkpoint, and run-record paths
  before writing `/content/vae_colab.yaml` and
  `/content/classification_colab.yaml`.

### Other project-support files

- `requirements.txt`: Python packages needed for data processing, models,
  plotting, testing, and Hugging Face downloads.
- `.gitignore`: excludes environments, downloaded/processed datasets,
  checkpoints, caches, and local logs from Git.
- `pytest.ini`: configures pytest test discovery/options.
- `.mailmap`: Git author-name/email normalization metadata for contribution
  reporting.
- `docs/predictions.md`: template for hypotheses and selection criteria
  recorded before formal studies.
- `docs/README.md`: project overview, handoff status, protocol, and local/Colab
  setup.
- `docs/CODE_GUIDE.md`: this guide to source files, functions, and settings.
- `notebooks/train_vae_colab.ipynb`: interactive Colab workflow for mounting
  Drive, obtaining the repo/data, training, analysis, and staging result files.
- `tests/`: synthetic unit and integration checks described below.
- `results/runs/`, `results/tables/`, `results/figures/`, and `report/`:
  output locations for run JSON, generated CSV/PNG artifacts, and reports.
  They are not Python modules.

## Running the workflow

From the repository root, after filling in the assignment classes and
pre-study predictions and preparing the dataset:

```bash
python -m src.training.train_vae --config configs/vae.yaml
python -m src.training.train_classifiers \
  --config configs/classification.yaml \
  --data /content/data/imagenet10_64_rgb.npz \
  --phase all
python -m src.analysis.milestone1 \
  --data /content/data/imagenet10_64_rgb.npz \
  --output results
```

For project status and the complete Colab-specific sequence, see
`docs/README.md` and `notebooks/train_vae_colab.ipynb`. The training scripts
require the dependencies in `requirements.txt`; the local test suite also
requires PyTorch.
