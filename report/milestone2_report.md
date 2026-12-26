<div class="cover" markdown="1">
<p>Ain Shams University · Faculty of Engineering · Mechatronics Engineering Department<br>CSE473: Computational Intelligence · Fall 2026</p>
<div class="t">Learning ImageNet Representations: Autoencoder, VAE and VAE-GAN</div>
<div class="s">Milestone 2 report with the VAE bonus task<br>and the results of Milestone 1</div>
{{table team}}
<p>Repository: github.com/Dawy007/ImageNet-Generative-Learning</p>
</div>

<h1 class="new toc-title">Contents</h1>

[TOC]

# 1. Summary {.new}

Milestone 2 has two questions. Which classifier and optimiser work best on our ten ImageNet classes at 64 × 64 pixels? And can we build a good generator of new images, and are these images useful as training data? The model of Milestone 1 is a plain autoencoder, which is made for rebuilding images and not for creating them. For the bonus task we therefore added a **VAE** as a separate model, and in step 4 a discriminator turns it into a **VAE-GAN**. No pretrained network is used in any loss.

| Part | Main result |
|---|---|
| Milestone 1: plain autoencoder | A code of 256 numbers rebuilds VAL images with an error of **0.0098** per pixel. Its encoder reaches a macro-F1 of 56.6 % on VAL after fine-tuning; the same network from random weights reaches 59.2 % |
| Bonus: VAE | 48 runs; 256 numbers and β = 1 are best. With random codes the VAE makes image-like pictures (FID 205.7) where the plain autoencoder makes noise (307.4). Its rebuilds are slightly worse (0.0105) |
| 1. Three classifiers from scratch | The residual network is best: VAL macro-F1 **78.0 %**, TEST 76.0 %. EfficientNet is 1.3 points behind on VAL with a third of the weights; the vision transformer reaches 60.8 % |
| 2. Five optimisers | SGD with Nesterov momentum at 0.03 is selected: VAL macro-F1 76.6 ± 1.6 % over three seeds. The lead over AdamW is smaller than this spread. Our own AdamW equals the library version |
| 3. New images from the VAE | FID 200.8 with a Gaussian fitted to the codes and 205.7 with N(0, I). The images are blurry, and 15.4 % are recognised as the requested class |
| 4. VAE-GAN | FID **115.6** (104.7 with one Gaussian per class); **38.5 %** are recognised. The pixel error rises from 0.0105 to 0.0274. No copies of TRAIN images were found |
| 5. Generated images as training data | At 10 % of the labels they **hurt**: VAL macro-F1 falls from 52.9 ± 0.8 % to 50.2 ± 0.7 %. On TEST the drop (44.7 to 43.6 %) is within the spread |

**Three conclusions**

1. **The discriminator makes the difference, not the size of the network.** A control run with the same larger encoder and decoder but without a discriminator has an FID of 195.3, almost that of the small VAE.
2. **Stable training is a question of balance.** The first trial without stabilisation collapsed; four trials failed the opposite way, with a discriminator that only guessed. Spectral normalisation, augmentation, two discriminator steps and different learning rates gave one stable run. All eleven trials are reported.
3. **Better-looking images are not automatically useful images.** Only 39 % of the generated training images show the requested class to our best classifier, so many act like wrong labels.

Both predictions for steps 4 and 5, written before the runs, were right on VAL. The main limitations are that the final VAE-GAN was trained with one seed, and that its images show convincing textures but rarely a complete object.

# 2. Data and splits {.new}

The dataset has the ten ImageNet-1k classes of our assignment card. Both milestones and all models use the same images and the same splits.

<p class="tcap">Table 1.1. Images per class and split</p>
{{table dataset}}

{{figure dataset_examples.png | 88% | One image of every class after preprocessing (64 × 64 pixels).}}

- **Source.** ILSVRC-2012, read from ten class-specific Hugging Face copies (`mlnomad/imnet1k_*`), at most 1,300 training images per class. `src/data/build_hf_subset.py` rebuilds the array file.
- **Preprocessing.** The shorter side is resized to 64 pixels with a box filter, then the centre 64 × 64 is cropped. Grayscale files are converted to RGB. `results/tables/table_1_1_data_quality.csv` lists every converted file; no image was rejected.
- **Splits.** VAL is a stratified 10 % of the training images (seed 473): 11,700 TRAIN and 1,300 VAL images. TEST is the 500 official validation images of the ten classes.
- **The labelled 10 %.** 117 images per class, drawn once in Milestone 1 and saved in `data/indices/label10_idx.npy`. Step 5 uses this same file.

**Why these choices.** A box filter averages all source pixels that fall into one target pixel, so strong shrinking does not create jagged edges. The centre crop keeps the shape of the object but can cut off its ends, which matters for long animals such as the king snake. The split is stratified, so every class has exactly the same number of images in every split, and accuracy and macro-F1 can be compared directly. Of all files, 126 were grayscale (121 from the training source and 5 from the official validation source) and were converted to RGB; 48 of them show a stone wall.

**What makes the dataset hard.** At 64 × 64 pixels, text and fine texture disappear. The two dog classes have the same colours. Eft, slug and king snake are all long, low animals on natural ground. Clogs and pop bottles are often photographed with people or in shops, so the object can be a small part of the image. With 1,170 training images per class the dataset is also small for networks with millions of weights.

<p class="tcap">How the parts of the project depend on each other</p>

| Part | Starts from | Gives to the next part |
|---|---|---|
| Milestone 1: plain autoencoder | TRAIN images without labels | an encoder for the Milestone 1 classifiers |
| Milestone 1: classifiers | the encoder and the labels | the baseline that Milestone 2 has to beat |
| Bonus: VAE | TRAIN images without labels | the decoder of step 3 and the starting design of step 4 |
| Step 1: three classifiers | labels, random weights | the best network (ResNet64), also the judge of generated images |
| Step 2: five optimisers | ResNet64 | the best optimiser setting |
| Step 3: new images | the VAE | the method of drawing codes for one class |
| Step 4: VAE-GAN | the VAE and a new discriminator | the best generator |
| Step 5: generated training data | generator, ResNet64, optimiser setting | the answer whether the images are useful |

# 3. Milestone 1: the plain autoencoder {.new}

The model of Milestone 1 is a **plain autoencoder, not a variational one**. It learns to squeeze an image into a short code and to rebuild the image from it, without any labels. Its encoder is then used for classification.

## 3.1 Model and loss

{{figure m1_autoencoder_block_diagram.png | 100% | The selected autoencoder. The encoder has 2,190,656 weights and the decoder 2,198,467. All start from random values.}}

<p class="tcap">Sizes inside the selected autoencoder</p>

| Part | Operation | Output size | Weights |
|---|---|---|---|
| Input | RGB image in [0, 1] | 64 × 64 × 3 | – |
| Encoder 1 | convolution 3 × 3, stride 2, ReLU | 32 × 32 × 32 | 896 |
| Encoder 2 | convolution 3 × 3, stride 2, ReLU | 16 × 16 × 64 | 18,496 |
| Encoder 3 | convolution 3 × 3, stride 2, ReLU | 8 × 8 × 128 | 73,856 |
| Code | flatten, linear, no activation | 256 | 2,097,408 |
| Decoder 1 | linear, ReLU | 8 × 8 × 128 | 2,105,344 |
| Decoder 2 | transposed convolution 3 × 3, ReLU | 16 × 16 × 64 | 73,792 |
| Decoder 3 | transposed convolution 3 × 3, ReLU | 32 × 32 × 32 | 18,464 |
| Decoder 4 | transposed convolution 3 × 3, sigmoid | 64 × 64 × 3 | 867 |

A stride of 2 halves the width and height, so no pooling layer is needed. The channels double at the same time, because the network must describe more complex patterns at fewer positions. The code has no activation function: its numbers may be negative and of any size. The final sigmoid keeps every colour value between 0 and 1. More than 95 % of the weights are in the two linear layers around the code, which is why the number of weights depends mainly on the size of the code.

An image has 64 × 64 × 3 = 12,288 numbers and the code of the selected model has 256, which is 48 times fewer. Every image gets **one fixed code** *z* = E(*x*). There is no mean and variance, no random sampling and no KL term. The only loss is the mean squared error of the rebuild:

<p class="eq">L(AE) = mean (x − D(E(x)))²</p>

All four runs use Adam, learning rate 0.001, batch size 128, 50 epochs (4,600 steps) and seed 473. Each run changes one setting of the default. In the denoising run, Gaussian noise (standard deviation 0.1) is added to the input, and the target stays the clean image.

**Why the mean squared error.** It treats the rebuild as the image plus Gaussian noise of equal strength in every pixel, and it is simple to compare between runs. Its weakness is that it judges every pixel alone. An edge that is moved by one pixel costs more than no edge at all, so the network learns to blur uncertain edges. This weakness is the reason for the discriminator in Milestone 2.

**Why no labels.** The target is the image itself. Labels are used only afterwards, to colour the map of the codes and to train the classifiers.

## 3.2 The four runs

> **Prediction (written before the runs).** 16 numbers give the highest error and 256 the lowest, but the gain of 256 over 64 is small. Denoising gives a slightly higher error on clean images. The training time is about the same for all runs.

<p class="tcap">Table 1.2. Autoencoder settings. The run with the lowest VAL error was chosen; TEST was not used. GPU: Quadro P1000</p>
{{table autoencoder}}

{{figure m1_autoencoder_runs.png | 100% | The four autoencoder runs on VAL.}}

The order was predicted correctly, but **the gain from 64 to 256 numbers is not small**: the error falls by 42 %, from 0.0168 to 0.0098. The size of the code is by far the most important setting. Denoising changes almost nothing (0.0169 against 0.0168). All curves are flat after about 25 epochs, so longer training would not help. The training times differ by less than 20 %. The selected run is `ae_z256`.

{{figure m1_autoencoder_train_val.png | 100% | TRAIN and VAL error of every run. For the denoising run, the TRAIN error is measured on noisy inputs and the VAL error on clean ones.}}

A gap between TRAIN and VAL opens in every run after about 10 to 20 epochs and is largest in relation to the error for 256 numbers (0.0076 against 0.0098 at the end). The larger model starts to learn details of the TRAIN images. The lowest VAL error of this run, 0.0095, was reached at epoch 33, so the last 17 epochs cost 3 %. All four runs keep their last checkpoint, which gives every run the same budget.

{{figure ../ae/figures/ae_val_reconstructions_ae_z256.png | 100% | One VAL image of every class and its rebuild by the selected autoencoder.}}

The rebuilds keep the colours, the position and the rough shape of the object. Text, fur and stone edges are lost: the squared error is smallest for an average of all sharp images that fit the code, and an average is blurry.

{{figure ../ae/figures/ae_val_reconstructions_ae_z16.png | 100% | The same images rebuilt from only 16 numbers.}}

{{figure ../ae/figures/ae_val_reconstructions_ae_z64.png | 100% | Rebuilt from 64 numbers.}}

{{figure ../ae/figures/ae_val_reconstructions_ae_z64_denoise.png | 100% | Rebuilt from 64 numbers by the denoising autoencoder, clean input.}}

The three figures show what the numbers in Table 1.2 mean. With 16 numbers only the main colours and a rough light-dark layout remain, and most objects cannot be named. With 64 numbers the silhouette appears. With 256 numbers the parts of the object can be separated, for example the wheel of the forklift and the face of the dog. The denoising model cannot be told apart from the normal one by eye.

## 3.3 What is in the codes

{{figure m1_latent_map_by_class.png | 100% | t-SNE map [19] of the 1,300 VAL codes of the autoencoder, one panel per class (blue) over all other images (grey). The percentage is the share of the ten nearest neighbours on the map that have the same class; a random map gives 10 %.}}

**The classes overlap almost completely.** The share of neighbours of the same class is only 11 % (pop bottle) to 20 % (acorn squash). Images lie close to each other when their colours and brightness are similar, because this is what the pixel error rewards. The strongest overlaps between two classes are eft with acorn squash (14 %), eft with slug (13 %) and stone wall with forklift (12 to 14 %). A likely reason is the background and the main colour: orange and brown on leaves or soil for the first two pairs, grey outdoor scenes for the third.

<p class="tcap">Neighbours on the map: share (%) of the ten nearest neighbours of each class (rows) that belong to every class (columns). 10 % is a random map</p>
{{table neighbours}}

{{figure ../ae/figures/ae_traversal_ae_z256_acorn_squash.png | 88% | Traversal. One latent number is changed from −3 to +3 and all others stay fixed. The six numbers with the largest spread over VAL are shown.}}

In these images a single number changes brightness, contrast or colour patches over a large area, and not one clear part of the object. The meaning is spread over many numbers. The spread is also very uneven: the standard deviation of the strongest number over VAL is 4.0, so a step of 3 is small for it.

{{figure ../ae/figures/ae_traversal_ae_z256_miniature_pinscher.png | 88% | The same traversal for a miniature pinscher.}}

The same six numbers were changed for a second image. Number 77 adds a dark, spotted texture to the squash and strong contrast to the dog, so the effect of a number also depends on the rest of the code. In other words, the numbers of a plain autoencoder have no separate meaning. Nothing in its loss asks for one.

{{figure ../ae/figures/ae_interpolation_ae_z256.png | 100% | Interpolation between two VAL images of different classes. The second and fourth row show a simple cross-fade of the pixels for comparison.}}

The interpolation looks almost the same as the cross-fade of the two photographs. The path between two codes does not pass through images that look real, which is a first sign that the space between the codes has no meaning for this model.

## 3.4 Classifiers on the encoder

Four models were compared with the same rules: AdamW, batch size 128, at most 5,000 steps, a VAL check every 250 steps, and a stop after 10 checks without a better VAL macro-F1. The probes work on standardised codes; the mean and spread come from TRAIN only. The two networks that see images use random horizontal flips and colour changes. Each model had six hyperparameter trials, all with all labels, and the chosen setting was used again with 10 % of the labels.

 The *linear probe* and the *MLP probe* train a small network on the frozen codes. The *fine-tuned encoder* continues to train the encoder with the labels. The *supervised baseline* has the same network but starts from random weights. A ResNet-18 trained on all of ImageNet is a reference only.

<p class="tcap">Table 1.3. Classifiers of Milestone 1, all TRAIN labels. GPU: RTX 2050 for the first three, Tesla T4 for the last two</p>
{{table m1_classifiers}}

{{figure m1_classifiers.png | 100% | Macro-F1 of the Milestone 1 classifiers. Left: all labels. Right: 10 % of the labels against all labels.}}

The codes contain some class information: the linear probe reaches 36.7 % on VAL, where guessing gives 10 %. A small MLP on the same codes is better (43.3 %), so part of the information is not linear. Fine-tuning helps much more (56.6 %). However, **training the same network from random weights is still better (59.2 %)**. Learning to rebuild pixels did not give the encoder a useful start for this task.

<p class="tcap">All 24 hyperparameter trials of Milestone 1</p>
{{table m1_trials}}

The results depend little on the settings: within one model the trials differ by at most 2.6 points of macro-F1. The large differences are between the models. The chosen setting was trained again for the final result, so the final value can differ slightly from the value of the trial.

{{figure classifier_training_curves.png | 78% | Training curves of the fine-tuned encoder, the supervised baseline and the pretrained reference.}}

Both networks that see the images overfit: the training loss keeps falling, while the VAL loss rises after about 1,000 to 2,000 steps. The fine-tuned encoder reaches its best VAL macro-F1 earlier (step 750) than the baseline (step 2,000), which is the only visible advantage of the pretraining. Early stopping keeps the best checkpoint in both cases.

<p class="tcap">Table 1.4. 10 % of the labels, three seeds (mean ± standard deviation), next to all labels</p>
{{table label_efficiency}}

> **Prediction (written before the runs).** With 10 % of the labels the fine-tuned encoder beats the supervised baseline, because it has already seen all TRAIN images.

**The prediction was not confirmed.** On VAL the fine-tuned encoder has 38.0 ± 0.2 % and the baseline 39.2 ± 1.4 %. The difference of 1.1 points is smaller than the spread of the seeds, so there is no real difference. TEST gives the same picture (31.2 against 31.7 %).

{{figure m1_confusion_matrix.png | 62% | TEST confusion matrix of the supervised baseline, the best Milestone 1 classifier without pretraining. Each class has 50 images.}}

The most confused pair is the two dogs: 16 of 50 Greater Swiss Mountain dogs are called miniature pinscher, and 11 are confused the other way round. Both are black with tan marks, and at 64 × 64 pixels their size cannot be seen. The next pair is eft and slug (13 images), two long, low animals on the ground. Forklift is the easiest class (41 of 50).

<p class="tcap">Supervised baseline on TEST, class by class</p>
{{table m1_per_class}}

Recall is the share of images of a class that are found, and precision is the share of answers with this class that are right. Forklift is best in both, thanks to its straight lines and strong colours. King snake has the lowest recall. Slug has a low precision: only 22 of its 60 "slug" answers are right, and most of the wrong ones are eft, king snake and acorn squash. With 50 images per class one image is 2 points, so small differences between classes should not be read as real.

{{figure most_confused_pair_examples.png | 88% | TEST images of the most confused pair.}}

## 3.5 What Milestone 1 taught us

1. **A good rebuild does not mean good features.** The run with the lowest pixel error still gives codes in which the classes overlap almost completely.
2. **Pretraining on the same images did not help**, neither with all labels nor with 10 %. The pixel error rewards background and colour, but the classifier needs shape.
3. **The model cannot create images.** It has no rule for where codes of real images lie. Section 4 shows this with numbers.

Points 1 and 2 led to stronger classifiers in Milestone 2, and point 3 to the VAE.

# 4. From the autoencoder to the VAE (bonus) {.new}

Milestone 2 needs a decoder that can make *new* images. This is where the plain autoencoder and the VAE differ, so we built a VAE as a second, separate model for the bonus task. All generators of Milestone 2 start from it. The Milestone 1 classifiers of Section 3.4 do not use it.

## 4.1 What changes

| | Plain autoencoder (Milestone 1) | VAE (bonus) |
|---|---|---|
| Code of an image | one fixed point *z* | a small cloud: mean *μ* and variance *σ²* for each of the 256 numbers |
| During training | *z* goes straight to the decoder | *z* = *μ* + *σ* · *ε* with *ε* ~ N(0, I) (reparameterisation) |
| Loss | pixel error | pixel error + *β* · KL distance to N(0, I) |
| Code space | free: any place, any scale | pulled towards N(0, I) and filled without large gaps |
| Convolutions | 3 per side, 3 × 3 | 4 per side, 4 × 4, with batch normalisation |
| Weights | 4,389,123 | 4,531,779 |
| Used for | rebuilding images, classification | rebuilding and generating images |

The loss of the VAE is the negative evidence lower bound (ELBO) when *β* = 1:

<p class="eq">L(VAE) = ‖x − x̂‖² / (2σ²) + β · ½ Σ (μ² + σ<sub>z</sub>² − log σ<sub>z</sub>² − 1)</p>

The first term is the negative log-likelihood of a Gaussian with σ² = 0.1 without its constant, summed over the 12,288 colour values. Both terms are sums per image, so they are on the same scale. The random step forces neighbouring codes to give similar images, and the KL term keeps all clouds near the origin.

**Where the loss comes from.** We want the decoder to give a high probability to every TRAIN image, log p(*x*). This cannot be calculated directly, because it needs an average over all possible codes. The encoder q(*z*|*x*) helps by proposing likely codes, which gives a lower bound:

<p class="eq">log p(x) ≥ E<sub>z ~ q(z|x)</sub> [ log p(x|z) ] − KL( q(z|x) ‖ N(0, I) )</p>

The first part asks for a good rebuild and the second for codes that look like N(0, I). Training makes the right side as large as possible; its negative is our loss.

**Why the reparameterisation is needed.** A random draw has no gradient. Writing the draw as *z* = *μ* + *σ* · *ε* moves the randomness into *ε*, which does not depend on the network, so the gradient can pass through *μ* and *σ*.

**Why the KL term fills the space.** Without the random step the network could give every image its own distant point, as the plain autoencoder does. With it, one image covers a small cloud, and overlapping clouds must decode to similar images. If the KL term is too strong, all clouds become N(0, I) and the code carries no information. This is called posterior collapse.

## 4.2 Choosing the VAE

The grid has 48 runs: four code sizes, four values of *β* and three reconstruction losses (Gaussian with σ² = 0.1, Laplace, and the plain squared error, which equals a Gaussian with σ² = 0.5). Each run has 50 epochs. The negative ELBO can only be compared between runs with the same reconstruction loss, so the VAE was chosen among the 16 Gaussian runs.

<p class="tcap">VAE settings: the 16 runs with the Gaussian loss, measured on VAL with sampled codes. GPU: RTX 4060 Laptop. All 48 runs are in results/local_vae/runs/grid_comparison.csv</p>
{{table vae_grid}}

{{figure vae_grid.png | 100% | The same 16 runs. The chosen VAE has the lowest negative ELBO.}}

- **Code size.** As for the plain autoencoder, more numbers give a lower error, at every β.
- **β.** A larger β makes the KL term smaller, and the codes come closer to N(0, I). With 256 numbers the price is a higher pixel error, from 0.0100 at β = 0.25 to 0.0165 at β = 4. The negative ELBO balances both and is lowest at **256 numbers and β = 1 (944.1)**. This is the chosen VAE.
- **Posterior collapse.** All latent numbers stay active in all 16 runs. Collapse appears only when the KL term is strong compared with the pixel error: with the plain squared error and β = 4, only 217 of 256 numbers are still active.

{{figure vae_kl_per_number.png | 78% | How much information every latent number carries, for three values of β (256 numbers, Gaussian loss).}}

The KL of a single number shows how much it is used. With β = 1, 23 of the 256 numbers have a KL below 0.05 and are nearly unused; with β = 4 there are 144. They still count as active, because the usual rule (variance of the mean above 0.01) is not strict. The model therefore reacts to a larger β by using fewer numbers well and not by using all numbers a little less.

{{figure vae_grid_all_losses.png | 100% | All 48 runs. Top: pixel error. Bottom: share of active latent numbers.}}

The three losses agree on the main result: a larger code lowers the error, and this advantage disappears at β = 4. The squared error gives the pixels five times less weight than the Gaussian loss with σ² = 0.1. The same β is therefore a much stronger pull for it, and it is the only loss with clear collapse. This shows that β has no meaning without the scale of the reconstruction loss. The 32 other runs are listed in Appendix C.

{{figure vae_training_curves.png | 100% | Training curves of the chosen VAE. The first two plots show the two parts of the loss, the third their sum on VAL.}}

The model first learns to rebuild and pays for it with more KL. After about 3,000 steps the VAL values hardly improve.

The gap between TRAIN and VAL stays small in both terms (668 against 725 for the reconstruction at the end). The VAE overfits less than the plain autoencoder, because the random step gives it a slightly different code in every epoch.

## 4.3 Autoencoder against VAE

Can the plain autoencoder also make new images? Both models went through the same steps as in Section 5.3: 5,000 codes from N(0, I) or from Gaussians fitted to the TRAIN codes were decoded and compared with TRAIN. The weights of `ae_z256` were not available any more, so it was trained again with the same settings and seed. The repeated run has a VAL error of 0.0099, against 0.0098 in the original record. This comparison is an extra and has one seed.

<p class="tcap">Plain autoencoder (repeated run) against VAE. Lower FID is better. The VAE is rebuilt from its mean codes</p>
{{table ae_vs_vae}}

{{figure ae_vs_vae_new_images.png | 100% | New images from both decoders. They are the first samples of the fixed seed and were not selected.}}

**With random codes from N(0, I) the plain autoencoder draws only noise (FID 307.4), while the VAE draws blurry but image-like pictures (205.7).** The figure below shows why. The codes of the autoencoder are free, so they do not have the centre and the scale of N(0, I): their means go up to 4.4 away from zero and their standard deviations up to 4.2. A code from N(0, I) then lies where the decoder has never seen an image. The KL term of the VAE keeps every mean within 0.13 of zero and most standard deviations a little below 1.

{{figure ae_vs_vae_code_spread.png | 72% | Spread of the 256 latent numbers over TRAIN.}}

A Gaussian fitted to the codes repairs a large part of the problem: the FID of the autoencoder falls by 79 points to 228.3, while the VAE gains only 5 points. The VAE is still better by 28 points, probably because one Gaussian does not describe the free codes of the autoencoder well.

{{figure ae_vs_vae_rebuilds.png | 100% | The same VAL images rebuilt by both models.}}

**For rebuilding, the plain autoencoder is slightly better:** 0.0099 against 0.0105. This is the price of the KL term. One result goes against the VAE: the ResNet recognises the requested class in 24.8 % of the autoencoder images and in 15.4 % of the VAE images. The autoencoder images have stronger colours and contrasts, which may help the judge, but both values are low and the judge is not reliable on blurry images. In short, the autoencoder is the better compressor and the VAE the better generator by FID. Both are blurry, and this is what the discriminator of step 4 changes.

# 5. Milestone 2: methods {.new}

## 5.1 Step 1: three classifiers

Three networks from three families were trained from random weights on all TRAIN labels: a residual network, an efficient network and a vision transformer. Each had four hyperparameter trials (slide 14). All three share the rules of Milestone 1: random horizontal flips and colour changes, batch size 128, at most 5,000 steps, a VAL check every 250 steps, and a stop after 10 checks without a better VAL macro-F1. The checkpoint with the best VAL macro-F1 is kept. The optimiser is AdamW.

**Residual network (ResNet64).** It has a first convolution and four stages with 32, 64, 128 and 256 channels, each with two blocks. A block calculates *y* = F(*x*) + *x*: it learns only the change to its input. The direct path keeps the gradient strong in the early layers, so 18 layers can be trained without problems. The image keeps its full size in the first stage, because a 64 × 64 image has no pixels to waste.

**Efficient network (EfficientNet64).** A normal 3 × 3 convolution mixes positions and channels at the same time, which needs many weights. An MBConv block separates the two: a 1 × 1 convolution widens the channels, a depthwise 3 × 3 convolution filters each channel alone, and a second 1 × 1 convolution narrows them again. The skip connection joins the narrow ends.

**Vision transformer (ViT64).** The image is cut into 64 patches of 8 × 8 pixels. Each patch becomes a token of 192 numbers, and a learned position is added. Six layers with six attention heads follow. Attention compares every token with all others:

<p class="eq">Attention(Q, K, V) = softmax( Q Kᵀ / √d ) V</p>

The answer is read from an extra class token. The network can connect distant parts of the image in the first layer, but it must learn from data that neighbouring patches belong together.

## 5.2 Step 2: five optimisers

The best network of step 1 was trained again with SGD with Nesterov momentum, RMSprop, Adam, NAdam and AdamW, at three learning rates each. The rates of one optimiser are about a factor of three apart, around its usual value. Everything else is fixed: network, augmentation, batch size, constant learning rate and step budget. The other settings are the PyTorch defaults, except momentum 0.9 for SGD and a weight decay of 0.0001 for all five. The best single setting was repeated with two more seeds.

The AdamW update rule was also written by hand (`src/training/custom_adamw.py`). With gradient *g*, step *t* and learning rate *η*:

<p class="eq">m ← β₁m + (1 − β₁)g,  v ← β₂v + (1 − β₂)g²,  w ← w − ηλw − η · m̂ / (√v̂ + ε),  m̂ = m / (1 − β₁ᵗ),  v̂ = v / (1 − β₂ᵗ)</p>

The weight decay λ acts on the weight itself and does not pass through the averages *m* and *v*. That is the difference between AdamW and Adam.

<p class="tcap">What the five optimisers do differently</p>

| Optimiser | Idea | Extra memory per weight |
|---|---|---|
| SGD with Nesterov momentum | One learning rate for all weights. A running sum of past gradients gives speed, and the gradient is taken a step ahead | 1 number |
| RMSprop | Divides each gradient by the running size of its own past gradients, so every weight gets its own step size | 1 number |
| Adam | RMSprop plus a running mean of the gradient and a correction for the first steps | 2 numbers |
| NAdam | Adam with the look-ahead of Nesterov | 2 numbers |
| AdamW | Adam with the weight decay taken out of the averages | 2 numbers |

*Steps to 90 %* is the first VAL check at which a run reaches 90 % of its own best accuracy. *F1 range over lr* is the difference between the best and the worst learning rate of one optimiser; a small value means that the optimiser is easy to tune.

## 5.3 Step 3: new images from the VAE decoder

The VAE is the one chosen in Section 4.2, `grid_gaussian_z256_b1`: 256 latent numbers, β = 1, Gaussian likelihood. It has the lowest VAL negative ELBO (944.1) of the runs with this likelihood. As slide 3 asks, the mean of the encoder is used as the code of an image.

1. All TRAIN images are encoded once, without augmentation.
2. One Gaussian with a full covariance is fitted to all 11,700 codes. One Gaussian per class is fitted to about 1,170 codes, with Ledoit-Wolf shrinkage, because slide 26 calls a full covariance reliable only up to about 128 latent numbers.
3. The covariance is factorised as Σ = L Lᵀ, and a new code is z = μ + L ε with ε ~ N(0, I). The decoder turns it into an image.

One Gaussian per class was chosen over a mixture: on VAL codes and on the FID, no mixture of 2 to 10 Gaussians was better by a useful amount (`results/tables/generation_mixture_comparison.csv`).

**Which covariance.** A full covariance of 256 numbers has 32,896 free values. With 1,170 codes it can still be estimated, but with the 117 codes of the 10 % budget it is singular and cannot be used. Ledoit-Wolf shrinkage mixes the measured covariance with a multiple of the identity matrix, and the amount is calculated from the data. The *scaled* version first divides every latent number by its own standard deviation, so that shrinking does not make the narrow numbers too wide. Section 8.3 compares the choices on codes that were not used for the fit.

## 5.4 Step 4: the VAE-GAN

The decoder of a VAE is trained to reduce the pixel error. When several sharp images are possible, their blurry average has the smallest error, so the VAE produces blur. The discriminator is a second network that learns to tell TRAIN images from decoder images, and the decoder is trained to fool it. Blur is easy to recognise, so it is punished.

{{figure m2_vaegan_overview.png | 100% | The VAE-GAN. The discriminator judges two kinds of decoder images: rebuilds of TRAIN images and new images. In the final run the codes of the new images come from N(0, I); the Gaussian fitted to the codes was tested in trials 4 and 8. After training, the encoder and the decoder are kept and the discriminator is not used any more.}}

One training step has two turns on the same batch of images.

**Turn 1, the discriminator D.** It is trained with the hinge loss. *x* is a TRAIN image, *x̂* its rebuild and *x̃* a new image; all pass through the same kind of random augmentation first.

<p class="eq">L(D) = mean max(0, 1 − D(x)) + ½ mean max(0, 1 + D(x̂)) + ½ mean max(0, 1 + D(x̃))</p>

**Turn 2, the encoder and the decoder.** The weights of D are frozen, but the gradient passes through it.

<p class="eq">L = [ ‖x − x̂‖² / (2σ²) + β · KL ] / 12,288 + λ<sub>adv</sub> · L<sub>adv</sub> + λ<sub>feat</sub> · L<sub>feat</sub></p>

<p class="tcap">Every loss term and its weight in the final run</p>

| Term | Meaning | Weight |
|---|---|---|
| ‖x − x̂‖² / (2σ²) | Reconstruction: the negative log-likelihood of a Gaussian with σ² = 0.1, summed over the pixels, as in Section 4.1 | 1 / 12,288 |
| KL | Distance of the code distribution from N(0, I), summed over the 256 latent numbers | β / 12,288 with β = 1 |
| L<sub>adv</sub> = −½ mean D(x̂) − ½ mean D(x̃) | Adversarial loss: D should call the images real | λ<sub>adv</sub> = 1 |
| L<sub>feat</sub> | Mean absolute difference between the features of *x* and *x̂* in the four layers of D (learned similarity, [2]) | λ<sub>feat</sub> = 1 |

The division by 12,288 (the colour values of one image) only changes the units: the bracket is exactly the loss of our VAE. **No pretrained network is used in any loss.** The features in L<sub>feat</sub> come from our own discriminator, which starts from random weights and never sees a label. InceptionV3 is used only to measure FID and KID.

**What keeps the training stable**

- *Spectral normalisation* [6] of every discriminator layer limits how fast its output can change.
- *Augmentation for the discriminator* [7]: real and generated images are shifted by up to 8 pixels and slightly recoloured before D sees them, so D cannot memorise the 11,700 TRAIN images.
- *Balance of the two sides* [8, 9]: D has a four times higher learning rate (0.0004 against 0.0001) and two steps for each decoder step.
- *Averaged weights*: the encoder and decoder that we evaluate are a running average (decay 0.9995) of the trained weights.
- *Fading learning rate*: both rates fall in a straight line to 5 % during the second half.

**Changes to the VAE.** The slides allow changes when they are stated and justified. The final VAE-GAN uses a deeper residual encoder and decoder with the same 256 latent numbers. The reason is a measurement: in trial 7, with the networks of the original VAE, even the *rebuilds* of TRAIN images had an FID of 109, so the small decoder itself limited the quality. To separate the effect of the discriminator from the effect of the larger networks, we also trained the same larger VAE **without** a discriminator (the control run). The original VAE stays the first row of Table 2.3.

**How the final checkpoint is chosen.** Every 2,500 steps the FID against TRAIN is measured with 5,000 new images from the Gaussian fitted to the TRAIN codes. The checkpoint with the lowest FID is kept. VAL is used only to measure the reconstruction error, and TEST is not loaded at all.

## 5.5 Measures for generated images

- **FID** [8] compares the mean and covariance of InceptionV3 features of the generated images and of all 11,700 TRAIN images. Lower is better. All values use the library `torch-fidelity` with 5,000 generated images. FID is **biased upwards when there are few images**: the covariance has 2,048 × 2,048 values, its estimate from a small sample is noisy, and the noise adds to the distance even if both sets come from the same source. So only values with the same number of images can be compared. For scale, our 1,300 *real* VAL images have an FID of 24.3 against TRAIN.
- **KID** [10] measures a similar distance without this bias. It is reported as an extra, together with FID on 10,000 images, because the project brief asks for them.
- **Classifier agreement** is the share of class-conditional images that a classifier assigns to the requested class. The judge is the ResNet of step 1, the same as in step 3. It is practically equal to the best network of step 2 (VAL accuracy 78.1 % against 78.3 %), whose weights were not available on the machine that ran step 4.
- **Copy check.** For every generated image the nearest TRAIN image (pixel RMSE) is found. A very small distance means a copy.

## 5.6 Step 5: generated images as training data

The best classifier with its best optimiser setting (ResNet64, SGD with Nesterov momentum, learning rate 0.03) is trained at 10 % of the labels. Ratio 0 uses only the 1,170 labelled images. Ratio 1 adds one generated image per real image, 117 per class. Each ratio has three seeds, which gives the six runs of slide 36.

The label budget stays at 10 %. The VAE-GAN never saw a label. The class Gaussians, which need labels, are fitted on the 117 labelled codes of each class only. For so few codes a scaled Ledoit-Wolf covariance is used, which described held-out codes best in step 3. The generated images are drawn once and are the same for all seeds. The step budget is the same for every ratio.

As extras from the project brief, ratios 0.25 and 0.5 and the fine-tuned encoder of the VAE were also run at 10 % of the labels.

# 6. Network architectures

All networks in this section take 64 × 64 × 3 images in [0, 1] and start from random weights. The only pretrained network in the comparison tables is the ResNet-18 reference of Milestone 1.

{{figure m2_resnet_block_diagram.png | 88% | Residual network (ResNet64), 2,797,610 weights. The input of each block is added to its output, so the gradient has a direct path to the early layers.}}

{{figure m2_efficientnet_block_diagram.png | 88% | Efficient network (EfficientNet64), 938,714 weights. Each block widens the channels, filters every channel alone (depthwise) and narrows them again, which needs few weights.}}

{{figure m2_vit_block_diagram.png | 88% | Vision transformer (ViT64), 2,277,706 weights. The image becomes 64 patches of 8 × 8 pixels plus a class token; in every layer each token looks at all others.}}

{{figure m2_vae_m1_block_diagram.png | 100% | The VAE of Section 4. It is used as trained in step 3, and with a discriminator in trials 1 to 4, 7 and 8 of step 4; its encoder is fine-tuned in the extra runs of step 5.}}

{{figure m2_residual_encoder.png | 100% | Encoder of the final VAE-GAN.}}

{{figure m2_residual_decoder.png | 100% | Decoder of the final VAE-GAN. The code z enters at the start and again in every block, where it sets the scale and shift of the batch normalisation.}}

{{figure m2_residual_blocks.png | 92% | The blocks of the residual networks. The discriminator block belongs to trials 5 and 6 only.}}

{{figure m2_discriminator_slide.png | 100% | Discriminator of slide 32, used in the final VAE-GAN with spectral normalisation. The hinge loss uses the logit directly; the sigmoid is applied only to report P(real).}}

# 7. Protocol

- **Splits.** Networks are trained on TRAIN. Every choice of a classifier, an optimiser, a learning rate or a checkpoint uses VAL. For generators, the choice uses FID against TRAIN, as the slides ask. TEST is used once per final model. A gate in the code (`src/utils/test_gate.py`) writes each TEST result with the SHA-256 of the checkpoint to a file and refuses a second evaluation of the same model.
- **Predictions first.** The predictions for the classifiers, the optimisers, the discriminator and the generated training data were written in `results/predictions.md` before the runs. The step 5 script refuses to start without its prediction. No prediction was written for the VAE grid and for step 3.
- **Seeds.** The base seed is 473. Repeated runs use 473, 474 and 475. Results are given as mean ± sample standard deviation. A difference counts as real only if it is larger than the larger of the two standard deviations.
- **One FID library.** All FID and KID values come from `torch-fidelity`, with the same TRAIN reference.
- **Run records.** Every run, also a failed one, has a JSON file with its settings, seed, GPU, time, memory and curves. `results/checkpoints.csv` lists every checkpoint with its SHA-256. Weights and images are not in Git.
- **Hardware.** Autoencoder runs of Milestone 1: NVIDIA Quadro P1000. VAE grid: RTX 4060 Laptop. Steps 1 and 2: NVIDIA RTX 2050. Steps 4 and 5: NVIDIA RTX 4060 Laptop, 8 GB. Every table with times names the GPU.
- **Precision.** The optimiser study and step 5 use mixed precision (float16) when a GPU is present.

**How to reproduce Milestone 1 and the VAE**

```
python -m src.training.run_ae_runs --config configs/autoencoder.yaml
python -m src.analysis.autoencoder_inspect
python -m src.training.run_vae_grid --config configs/vae.yaml
python -m src.analysis.autoencoder_generation
python -m src.analysis.project_figures
```

**How to reproduce steps 3 to 5** (from the repository root, after the dataset has been built)

```
python -m src.training.train_vaegan --config configs/vaegan/vaegan_final.yaml
python -m src.training.train_vaegan --config configs/vaegan/vae_control.yaml
python -m src.analysis.generate_images --config configs/generation_vaegan.yaml
python -m src.analysis.compare_generators --runs grid_gaussian_z256_b1 vae_control vaegan_final
python -m src.training.run_usefulness_study
python -m src.evaluation.evaluate_checkpoint --id vaegan_final --split val
```


# 8. Milestone 2: results {.new}

## 8.1 Step 1: classifiers

> **Prediction (written before the runs).** Both convolutional networks clearly beat the Milestone 1 baseline and the vision transformer, because convolutions learn faster on a small dataset. The efficient network comes close to the residual network with far fewer weights.

<p class="tcap">Table 2.1. The three classifiers, the Milestone 1 encoders and the pretrained reference (TEST only)</p>
{{table classifiers}}

The prediction was right. The residual network is best (VAL macro-F1 78.0 %) and is the selected classifier for steps 2 and 5. The efficient network is only 1.3 points behind with a third of the weights. The vision transformer reaches 60.8 %, just above the Milestone 1 baseline (59.2 %): it has no built-in knowledge that neighbouring pixels belong together and must learn it from 11,700 images. On TEST the order is the same. The pretrained reference (94.2 %) saw all ImageNet training images with their labels, so it is an upper limit and not a competitor. The fine-tuned encoder and the supervised baseline are the two Milestone 1 models of Section 3.4; they use the encoder of the plain autoencoder, not of the VAE. Training times were measured on different GPUs, so only times on the same GPU can be compared.

<p class="tcap">All twelve trials (at most four per classifier)</p>
{{table trials_classifiers}}

{{figure m2_classifier_curves.png | 100% | Required figure 1. Training and VAL curves of the three classifiers.}}

The training loss of the two convolutional networks falls close to zero while their VAL loss stops improving early: they fit TRAIN almost perfectly. VAL macro-F1 still rises slowly, so the kept checkpoint is a late one. The transformer learns more slowly in all three plots and is still behind at the end.

{{figure m2_size_against_quality.png | 66% | Quality against size. All five networks were trained from scratch or from our own autoencoder.}}

The number of weights does not decide the result. The two Milestone 1 networks and the transformer have between 2.2 and 2.3 million weights and stay near 57 to 61 %, while the efficient network reaches 76.7 % with 0.9 million. The Milestone 1 encoder spends almost all its weights on one linear layer and has only three convolutions. Depth, skip connections and batch normalisation are worth more than size.

{{figure m2_resnet_val_confusion.png | 62% | Answers of the ResNet on the real VAL images, in percent of each true class.}}

<p class="tcap">ResNet64 on VAL, class by class</p>
{{table resnet_per_class}}

The remaining errors are of the same kind as in Milestone 1, only fewer. The two dogs are still confused (17 % of the Greater Swiss Mountain dogs are called miniature pinscher), and eft and slug are mixed up in both directions. Clog is now the weakest class with 55 %: it is taken for a pop bottle or a squash, probably because clogs come in many colours, shapes and scenes. These figures come from VAL; TEST was used only once for the total values in Table 2.1.

## 8.2 Step 2: optimisers

> **Prediction (written before the runs).** AdamW and NAdam reach 90 % of their best accuracy in fewer steps and end higher than RMSprop and SGD. SGD is slower and more sensitive to the learning rate.

<p class="tcap">Table 2.2. Best setting of every optimiser. The best setting overall was repeated with three seeds (mean ± standard deviation)</p>
{{table optimizers}}

The first half of the prediction was right: AdamW needs the fewest steps to 90 % of its best accuracy (1,250) and SGD the most (2,000). The second half was wrong: SGD with learning rate 0.03 gave the best single run (VAL macro-F1 78.4 %) and was selected. Its lead is not a real difference, however. Over three seeds SGD has 76.6 ± 1.6 %, and the single AdamW run (77.3 %) lies inside this spread. SGD was also the least sensitive to the learning rate, and AdamW the most. The best SGD seed scored 74.2 % accuracy on TEST. RMSprop, Adam and AdamW were best at the largest learning rate that was tried, so an even larger one might be better for them.

{{figure m2_optimizer_study.png | 100% | Required figure 2. Left: VAL accuracy against the learning rate. Right: curves of the best setting of each optimiser; the dots mark 90 % of the best accuracy.}}

{{figure m2_optimiser_curves_all.png | 100% | VAL macro-F1 of all fifteen runs. Light to dark blue: small to large learning rate.}}

For Adam, NAdam and AdamW the smallest rate (0.0003) is clearly behind during the whole training. With 5,000 steps and a constant rate, slow runs do not catch up. The curves jump by several points between two checks, because the learning rate never falls. This noise is as large as the differences between the optimisers, which is another reason not to call SGD a clear winner.

<p class="tcap">All fifteen runs</p>
{{table optimizer_grid}}

{{figure m2_adamw_verification.png | 92% | Our own AdamW against the library version on a small problem. The largest difference between any two weights stays at the level of rounding errors (about 10⁻⁷).}}

## 8.3 Steps 3 and 4: new images, and VAE against VAE-GAN

> **Prediction for step 4 (written before the runs).** The discriminator makes the images sharper but the pixel error worse. FID drops a lot compared with the plain VAE, because the discriminator punishes blur. The VAL error gets worse than 0.0105, because the sharp details that the decoder adds rarely line up with the original pixel by pixel.

### Step 3: the plain VAE

{{figure generation_latent_mismatch_grid_gaussian_z256_b1.png | 90% | Mean and spread of the real TRAIN codes of the VAE, compared with N(0, I).}}

{{figure generation_normal_vs_fitted_grid_gaussian_z256_b1.png | 100% | Required figure 3. 64 images from N(0, I) (left) and 64 from the Gaussian fitted to the TRAIN codes (right). Plain VAE.}}

With the plain VAE, the fitted Gaussian lowers the FID only from 205.7 to 200.8. The KL term already keeps the codes near N(0, I), so there is little to repair. For the plain autoencoder the gap is much larger (Section 4.3). All images are blurry: colours and layouts are typical, but objects are rarely recognisable. The codes are not the problem, the decoder is.

{{figure latent_code_cloud_grid_gaussian_z256_b1.png | 92% | Where the codes lie. Left: the two main directions of the real codes. Right: distance from the mean code.}}

<p class="tcap">Distances in the code space of the VAE</p>
{{table code_distances}}

In 256 dimensions almost no code lies near the centre: the typical distance is about 13 for real codes and 16 for N(0, I). The fitted Gaussian has the right average distance (13.3), but its codes lie in a much narrower shell than the real ones, which spread from about 5 to 20. A Gaussian is thus a good description of the average code but not of the unusual ones.

<p class="tcap">How well each model describes unseen codes: mean log-likelihood in five-fold cross-validation on TRAIN (higher is better)</p>
{{table held_out}}

{{figure latent_covariances_grid_gaussian_z256_b1.png | 92% | Left: the same comparison for one Gaussian per class. Right: amount of shrinkage for every class.}}

<p class="tcap">Effect of the covariance on the images of the VAE, one Gaussian per class</p>
{{table covariance_images}}

With all labels, the full and the scaled covariance describe unseen codes best. With 117 codes per class the scaled version is best, and the normal Ledoit-Wolf version is the worst. This is why step 5 uses the scaled version. For the *images* of the VAE the choice hardly matters: all FID values lie between 197 and 202. The blur of the decoder hides the difference. Mixtures of 2 to 10 Gaussians gave no gain either, on unseen codes or on the FID.

### Step 4: VAE against VAE-GAN

<p class="tcap">Table 2.3. New images, 5,000 per generator and kind of code. Lower FID is better</p>
{{table generation}}

**The prediction was right on both points.** The VAE-GAN lowers the FID with the fitted Gaussian from 200.8 to 115.6 and with one Gaussian per class from 198.7 to 104.7. The share of class-conditional images that the ResNet recognises rises from 15.4 % to 38.5 %, where guessing gives 10 %. The price is the pixel error: 0.0274 instead of 0.0105, which is 2.6 times higher. For scale, real VAL images have an FID of 24.3, so the images are much better but still far from real.

**The gain comes from the discriminator and not from the larger networks.** The control run has the same encoder and decoder and the same VAE loss, but no discriminator. Its FID is 195.3, almost the same as that of the small VAE. The control was trained for 15,000 steps; its FID did not improve after step 10,000. The generator with the lower FID, and therefore the one used in step 5, is the VAE-GAN.

{{figure m2_class_samples_vae_vs_vaegan.png | 100% | Required figure 4. New images of every class from the VAE and the VAE-GAN. They are the first samples of the fixed seed and were not selected.}}

The VAE images are smooth clouds of colour. The VAE-GAN images have edges and textures, and many show the typical look of the class: orange bodies on moss for the eft, rough stone texture for the stone wall, black and tan shapes for the two dogs. Complete objects are rare: a dog often has a plausible coat but no correct head or legs. The network learned local texture better than global shape.

<p class="tcap">Agreement and copy check for every class</p>
{{table by_class}}

{{figure m2_agreement_by_class.png | 100% | The agreement of the table above as a graph.}}

Agreement rises in nine of the ten classes. Stone wall (81.6 %) and eft (63.0 %) are best: both are defined by colour and texture. King snake (12.0 %) and pop bottle (17.8 %) stay close to guessing, because they need a long, exact outline. Slug falls from 95.4 % to 25.8 %, but the old value meant nothing: the ResNet answered "slug" for most blurry images of any class. The judge itself recognises 78.1 % of the real VAL images, 20.1 % of the VAE rebuilds and 37.3 % of the VAE-GAN rebuilds. New VAE-GAN images (38.5 %) are thus recognised as often as rebuilds of real photographs, so the decoder is again the limit and not the way codes are drawn.

{{figure m2_requested_against_recognised.png | 100% | Requested class (rows) against the answer of the ResNet (columns), in percent of 100 new images per class.}}

The left matrix shows the problem of the VAE directly: the ResNet answers "slug" for 825 of the 1,000 VAE images. A blurry brown and green image without edges looks most like a slug to it. The right matrix has a visible diagonal, so the VAE-GAN images carry class information. Its typical mistakes make sense: Greater Swiss Mountain dogs are taken for miniature pinschers, and slugs and king snakes for a stone wall or an eft, because the texture of the ground is drawn better than the animal on it.

{{figure m2_rebuilds_vae_vs_vaegan.png | 100% | Required figure 5. The same VAL images, one per class, rebuilt by the generators.}}

This figure explains the higher pixel error. The VAE rebuild is blurry but keeps the position of every part. The VAE-GAN rebuild looks sharp, yet it invents details: the wheel of the forklift becomes a yellow shape with edges and the snake gets a dog-like body. As a *generator* the VAE-GAN is better; to *store* an image, the VAE is better.

{{figure generation_copy_check_grid_gaussian_z256_b1.png | 100% | Required figure 6, VAE. The generated image of every class that is closest to a TRAIN image, and that TRAIN image.}}

{{figure generation_copy_check_vaegan_final.png | 100% | Required figure 6, VAE-GAN.}}

**No sign of copying.** Even the closest pairs show different objects, often from different classes; they are close only because both have a plain background. The smallest distance is 0.107 for the VAE-GAN and 0.096 for the VAE. New VAE-GAN images are as far from their nearest TRAIN image (median 0.165) as rebuilds of VAL images, which the model never saw (0.167).

{{figure generation_normal_vs_fitted_vaegan_final.png | 100% | Codes from N(0, I) (left) and from the fitted Gaussian (right), decoded by the VAE-GAN.}}

For the VAE-GAN the choice of the code matters more: the FID is 123.7 with N(0, I), 115.6 with the fitted Gaussian and 104.7 with one Gaussian per class. Images from N(0, I) have hard contrasts and mixed-up objects, because these codes lie further out than the codes of real images. This holds although the discriminator saw new images from N(0, I) during training.

{{figure generation_latent_mismatch_vaegan_final.png | 88% | Mean and spread of the TRAIN codes of the VAE-GAN, compared with N(0, I).}}

### The path to the stable run

Eleven trials came before the final run. Each one changed one idea and was judged by the lowest FID (Gaussian fitted to the TRAIN codes) and by the balance between the two sides. All eleven run records are in `results/runs/`, including the failed and the interrupted ones.

<p class="tcap">All VAE-GAN runs. "Networks" are the encoder and decoder. FID is the lowest value of the run</p>
{{table vaegan_trials}}

| Trial | What was changed, and why | What happened |
|---|---|---|
| 1 | Networks of the original VAE, discriminator of slide 32, cross-entropy loss, no stabilisation | **Failure.** The discriminator became too strong (accuracy 74 % → 84 %, adversarial loss 1.6 → 2.8). The new images became alike: their spread fell from 0.33 to 0.14 (mode collapse). FID 290 to 338, worse than the plain VAE |
| 2 | Spectral normalisation, hinge loss, augmentation, feature loss, λ<sub>adv</sub> = 0.1 | Stable. FID 183.9 with almost no loss in pixel error (0.0121), but still blurry |
| 3 | λ<sub>adv</sub> = 1, because the discriminator had little influence | FID 160.2; pixel error about twice as high (0.0226) |
| 4 | Trial 2 with new codes from the Gaussian fitted to the codes, the same source as in step 3 | **Worse and unstable:** FID between 189 and 253. The target moves while the encoder is trained |
| 5 | Larger residual encoder, decoder and discriminator | **Stopped early.** The discriminator stayed at 50 % accuracy, which is guessing, so it taught the decoder nothing |
| 6 | Trial 5 with an R1 gradient penalty [5] instead of spectral normalisation | **Stopped early.** The discriminator was still close to guessing |
| 7 | Trial 3 with weaker augmentation | FID 154.8. The rebuilds of TRAIN images alone have an FID of 109, so the small decoder is the limit |
| 8 | Trial 7 with codes from the fitted Gaussian | **Worse:** FID 173.6 and pixel error 0.0395. Same result as in trial 4 |
| 9 | Trial 7 with the larger encoder and decoder | **Stopped early.** Now the decoder was too strong: discriminator accuracy 51 % |
| 10 | Trial 9 with colour changes only as augmentation, to make the discriminator's task easier | **Stopped early.** Accuracy 52 %, no better |
| 11 | Trial 10 with the learning rates 0.0001 (decoder) and 0.0004 (discriminator), and two discriminator steps | **First run with large networks in balance** (accuracy 62 to 68 %). FID 132.9 at step 7,500, then worse: the discriminator began to memorise TRAIN (P(real) 0.55 for TRAIN but 0.38 for unseen VAL images) |
| Final | Trial 11 with the shifts switched on again (against memorising), a slower average of the weights, a fading learning rate and 45,000 steps | **Best run.** FID 115.6 at step 22,500. No collapse and no memorising: accuracy 56 to 57 %, and P(real) for unseen VAL images stays near the value for TRAIN images. The second half brought no further gain (FID 116 to 125) |

The failures are of two opposite kinds. In trial 1 the discriminator won and the decoder collapsed to a few images. In trials 5, 6, 9 and 10 the discriminator was too weak and gave no useful gradient. The final settings lie between the two.

{{figure m2_fid_of_all_trials.png | 100% | FID during training for every trial (blue) over all other runs (grey). The dashed line is the plain VAE (200.8).}}

The graph shows the whole path in one view. Trial 1 never gets below the plain VAE. The trials with the small networks (2, 3 and 7) improve slowly and then flatten out. The large networks mostly start better, but only trial 11 and the final run stay in balance long enough to use this advantage.

<p class="tcap">Test of the discriminators alone: accuracy against a fixed VAE after 50 and 250 steps</p>
{{table discriminator_check}}

This short test was made to find out why the large discriminator of trial 5 only guessed. It trains a discriminator against images of a VAE that does not change. The simple discriminator of slide 32 learned faster than the residual one in every pair of settings. Without shifts it separated real from generated images almost perfectly after 250 steps (98.8 %). So the weak point was not the size of the discriminator but the difficulty of its task under augmentation.

{{figure m2_vaegan_loss_curves.png | 100% | Required figure 7. Loss curves of the final run (top) and of failed runs. In trial 1 the curves of real and generated images move apart until the discriminator wins; in trial 9 they lie on top of each other (guessing). In the final run they stay apart by a small, constant distance. Spectral normalisation keeps all values close to 0.5.}}

{{figure m2_vaegan_progress.png | 78% | The same eight codes during the final run. Sharp texture appears within 2,500 steps; larger shapes form later. After step 22,500 the content keeps changing without getting better, which agrees with the flat FID curve.}}

### Extras: KID, features and interpolation

<p class="tcap">FID and KID with 10,000 generated images (project brief)</p>
{{table fid_kid}}

KID has no small-sample bias and gives the same ranking: it is halved by the discriminator and hardly changed by the larger networks. FID with 10,000 images is 1 to 3 points lower than with 5,000, which is the bias described in Section 5.5.

<p class="tcap">Linear probe on the frozen encoders, all TRAIN labels (TEST used once per encoder)</p>
{{table probe}}

The features of the encoder become much better for classification, from 28.6 % to 41.2 % TEST accuracy, but **the control reaches the same value**. This gain comes from the larger encoder. The discriminator improves what the decoder draws, not what the encoder knows about the classes.

{{figure m2_interpolation_6_7.png | 100% | Interpolation between the codes of two VAL images, Greater Swiss Mountain dog to miniature pinscher.}}

{{figure m2_interpolation_3_9.png | 100% | Interpolation from an eft to a king snake.}}

{{figure m2_interpolation_0_4.png | 100% | Interpolation from an acorn squash to a forklift.}}

The images change smoothly in all three generators, so there are no empty regions between the codes. The VAE goes through a blurry average; the VAE-GAN stays sharp on the whole way, but its shapes in the middle do not belong to either animal.

## 8.4 Step 5: generated images as training data

> **Prediction (written before the runs).** At 10 % of the labels, adding one generated image per real image hurts the best classifier. The class Gaussians are fitted on only about 117 codes and overlap, so many generated images do not show the requested class and act like wrong labels.

<p class="tcap">Table 2.4. Generated images as training data, 10 % of the labels, three seeds (mean ± standard deviation)</p>
{{table usefulness}}

{{figure m2_accuracy_by_ratio.png | 100% | Required figure 8. Left: ratio 0 against ratio 1 for the best classifier; the dots are the three seeds. Right: all ratios and the second model (extra).}}

**The prediction was right on VAL.** The generated images lower the VAL macro-F1 from 52.9 ± 0.8 % to 50.2 ± 0.7 %. The difference of 2.7 points is larger than the larger standard deviation (0.8), so by our rule (Section 7) it is real. All three seeds with generated images are below all three seeds without them. **On TEST the effect is not certain:** the macro-F1 falls from 44.7 ± 2.3 % to 43.6 ± 1.0 %, and this 1.1 points is smaller than the spread. In no case did the generated images help this classifier.

**Why they hurt.** The ResNet of step 1, which was trained on all labels, recognises the requested class in only 39.3 % of the 1,170 generated training images (`results/tables/usefulness_image_agreement.csv`). For king snake it is 12 % and for slug 17 %. This judge makes mistakes on generated images, but the size of the number supports the reason in the prediction: a large part of the added images acts like wrong labels. The images also add little that is new, because everything they show was learned from the same TRAIN images.

<p class="tcap">Generated training images recognised as their class by the ResNet trained on all labels</p>
{{table step5_images}}

{{figure m2_step5_curves.png | 100% | Training curves at ratio 0 and ratio 1, three seeds each.}}

With and without generated images the training loss is almost zero after 1,000 steps: the network can memorise 1,170 or 2,340 images easily. The extra images therefore do not prevent overfitting. With them the VAL curve is smoother, but its best values are lower. All single runs are listed in Appendix D.

<p class="tcap">All ratios and both models (extra)</p>
{{table usefulness_extra}}

A smaller share of generated images does less harm: at ratios 0.25 and 0.5 there is no real difference for the best classifier. For the fine-tuned VAE encoder the rule says "helps" at 0.25, "hurts" at 0.5 and "no real difference" at 1. Effects of less than one point that change their direction are most likely noise: three seeds give an unreliable, sometimes very small standard deviation (0.1 points at ratio 0). We draw no conclusion from this row. The best classifier itself is clearly better than the fine-tuned encoder at 10 % of the labels, with and without generated images.

## 8.5 Cost

<p class="tcap">Table 2.6 (project brief). Cost of every model</p>
{{table cost}}

The VAE-GAN is the most expensive model of the project. It trained for 101 minutes, about 97 times as long as the plain VAE on the same GPU, because it has larger networks, a second network, two discriminator steps per decoder step and many more steps. The best checkpoint appeared at half of this time. The larger VAE without a discriminator needed 13 minutes and brought almost nothing, so the time was well spent on the discriminator and not on the size. Making one image takes 0.25 ms instead of 0.02 ms, which is still very fast. The memory of about 6 GB in both step 4 runs includes the FID network and all TRAIN images on the GPU, so it is not the need of the networks alone. The efficient network gives the best accuracy for its size: 1.3 points of VAL macro-F1 less than the residual network with a third of the weights.

# 9. Discussion

**What worked**

- *The KL term makes the code space usable.* With codes from N(0, I) the FID is 307.4 for the plain autoencoder and 205.7 for the VAE, for 6 % more pixel error.
- *The discriminator removes most of the blur.* FID falls from 200.8 to 115.6 and KID is halved. The control run shows that this comes from the discriminator and not from the larger networks.
- *Balance decided whether the training worked.* The largest steps forward came from spectral normalisation, from augmentation in front of the discriminator, and from giving the discriminator a higher learning rate and two steps when the decoder became larger. The kind of discriminator mattered less: the simple one of slide 32 was enough.
- *Sampling with one Gaussian per class.* It gave the lowest FID for every generator, and the gain is larger for the VAE-GAN (11 points) than for the VAE (2 points).

**What did not work**

- *Training the discriminator on codes from the fitted Gaussian* (trials 4 and 8). The idea was to train on exactly the codes that are used later. It made the FID worse twice, probably because this Gaussian moves while the encoder is trained.
- *Longer training.* The second half of the final run gave no gain.
- *Generated images as training data.* They did not help the best classifier at any ratio, and at ratio 1 they hurt it on VAL.

**Why better images still do not help a classifier.** FID rewards a realistic look: textures, colours and edges. A classifier needs images that show the right class. Our VAE-GAN learned the first much better than the second, because it never saw a label. The label enters only through the class Gaussians, and with 117 codes in 256 dimensions these overlap. A generator that receives the class during training is the natural next step.

**Quality against cost.** The VAE-GAN needs 101 minutes of training instead of 1 minute, and its rebuilds have 2.6 times the pixel error. It is worth this for generating images. For compressing or restoring an image, the plain VAE is the better and cheaper choice. For classification, the ResNet trained from scratch is far better than any encoder of our autoencoders.

**From Milestone 1 to Milestone 2.** The three generators form one line. The plain autoencoder rebuilds best, but its code space is unknown (FID 307.4 with random codes). The KL term gives the space a known shape and makes sampling possible (205.7), but the pixel error keeps the images blurry. The discriminator replaces a part of the pixel error by a learned judgement and makes the images sharp (123.7), and now the rebuild is less exact. Each step gives up some accuracy in rebuilding for better new images. For the encoder the story is different: neither the KL term nor the discriminator made the features as useful as direct training with labels.

**What we would do next**

1. Give the class to the generator and the discriminator during training (a conditional VAE-GAN). This attacks the main reason why step 5 failed.
2. Train the final VAE-GAN with two more seeds to measure its spread.
3. Filter the generated images and keep only those that a classifier trained on the 10 % labels accepts.
4. Lower the learning rate at the end of the classifier training, because the VAL curves are noisy with a constant rate.

**Limitations**

1. The final VAE-GAN was trained with **one seed**. The gap to the VAE (85 FID points) is far larger than the changes within the run (116 to 125 after step 22,500), but we did not measure the spread between seeds.
2. The best checkpoint and the reported FID use the same measure, codes and TRAIN reference. The reported value may therefore be slightly too good. The FID with 10,000 images (113.1) and the KID confirm it.
3. The eleven trials changed one idea at a time but not always one setting, and four were stopped early. They show a path and not a complete comparison.
4. FID and KID use a network trained on photographs of ImageNet, and the copy check compares pixels. A copy that is shifted or recoloured could be missed.
5. The judge of the agreement was trained on sharp photographs, so its answers for blurry VAE images are unreliable.
6. In step 2 only the best setting has three seeds, and three optimisers were best at the edge of their learning-rate range.
7. The project brief also asks for a VAE run with KL warm-up. It was not done. The choice of the VAE rests on the 48 runs without warm-up, and no prediction was written before them.
8. The comparison of Section 4.3 uses a repeated training of the autoencoder, because its original weights were not available.
9. All results are for ten classes and 64 × 64 pixels.

# 10. Contribution report

The table and the chart show the accounts of the Git history without names, in the order of their number of commits. Both are generated by `python -m src.analysis.contributions`. Merge commits are left out. Code lines are those of .py, .sh, .yaml, .yml, .toml, .cfg and .ini files.

{{table contributions}}

{{figure contributions_weekly_no_names.png | 80% | Commits per week and account.}}

**Work of each member.** The members, their IDs and their contributions are listed in the table on the first page. "AI tool (Claude)" in the table above is the author name of three commits made by an AI tool in the step 3 work (see the next section).

# 11. AI-tool disclosure

- **Claude Code (Anthropic), steps 4 and 5 and this report.** For these parts, the tool wrote most of the code for the VAE-GAN, step 5, the comparison scripts (also the one of Section 4.3), their tests and the figures. It ran the experiments, chose the settings of the trials from their results and drafted this report. The predictions for steps 4 and 5 are the choice of the responsible member, made before the runs; the tool put them into words. These commits carry the line "Co-Authored-By: Claude".
- **Claude, step 3.** Several step 3 commits carry the same line, and three have "Claude" as their author.
- **GitHub Copilot, Milestone 1.** Four early commits carry a "Co-Authored-By: Copilot" line.
- The history shows no AI mark on the commits of the other members.

# 12. References

1. D. P. Kingma, M. Welling. Auto-Encoding Variational Bayes. ICLR 2014.
2. A. B. L. Larsen, S. K. Sønderby, H. Larochelle, O. Winther. Autoencoding beyond pixels using a learned similarity metric (VAE-GAN). ICML 2016.
3. I. Goodfellow et al. Generative Adversarial Nets. NeurIPS 2014.
4. A. Radford, L. Metz, S. Chintala. Unsupervised Representation Learning with Deep Convolutional GANs. ICLR 2016.
5. L. Mescheder, A. Geiger, S. Nowozin. Which Training Methods for GANs do actually Converge? (R1 penalty). ICML 2018.
6. T. Miyato, T. Kataoka, M. Koyama, Y. Yoshida. Spectral Normalization for GANs. ICLR 2018.
7. S. Zhao, Z. Liu, J. Lin, J.-Y. Zhu, S. Han. Differentiable Augmentation for Data-Efficient GAN Training. NeurIPS 2020.
8. M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter. GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID). NeurIPS 2017.
9. H. Zhang, I. Goodfellow, D. Metaxas, A. Odena. Self-Attention GANs. ICML 2019.
10. M. Bińkowski, D. J. Sutherland, M. Arbel, A. Gretton. Demystifying MMD GANs (KID). ICLR 2018.
11. T. Chen, M. Lucic, N. Houlsby, S. Gelly. On Self Modulation for GANs. ICLR 2019.
12. O. Ledoit, M. Wolf. A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 2004.
13. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016.
14. M. Tan, Q. V. Le. EfficientNet. ICML 2019. M. Sandler et al. MobileNetV2. CVPR 2018.
15. A. Dosovitskiy et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021.
16. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization (AdamW). ICLR 2019. D. P. Kingma, J. Ba. Adam. ICLR 2015. T. Dozat. Incorporating Nesterov Momentum into Adam. ICLR Workshop 2016.
17. O. Russakovsky et al. ImageNet Large Scale Visual Recognition Challenge. IJCV 2015.
18. A. Obukhov et al. torch-fidelity: High-fidelity performance metrics for generative models in PyTorch. 2020.
19. L. van der Maaten, G. Hinton. Visualizing Data using t-SNE. Journal of Machine Learning Research, 2008.

# Appendix A. Where every requirement is answered {.new}

| Requirement | Place in this report |
|---|---|
| Dataset, splits, converted and rejected files | Section 2, Table 1.1 |
| Autoencoder settings, one change at a time | Section 3.2, Table 1.2 |
| Training curves and rebuilds of every class | Section 3.2 |
| Projection, traversal, interpolation, overlapping classes | Section 3.3 |
| Milestone 1 classifiers and label efficiency | Section 3.4, Tables 1.3 and 1.4 |
| Confusion matrix and most confused pair | Section 3.4 |
| Bonus: VAE, its loss and settings | Section 4 |
| Three classifiers from three families, with diagrams | Sections 5.1, 6 and 8.1, Table 2.1, required figure 1 |
| Five optimisers and our own update rule | Sections 5.2 and 8.2, Table 2.2, required figure 2 |
| New images from N(0, I) and from fitted Gaussians | Sections 5.3 and 8.3, required figure 3 |
| FID, its bias, classifier agreement, copy check | Sections 5.5 and 8.3, required figure 6 |
| Discriminator, loss terms and weights, stability, failures | Sections 5.4 and 8.3, required figure 7 |
| VAE against VAE-GAN | Section 8.3, Table 2.3, required figures 4 and 5 |
| Generated images as training data | Sections 5.6 and 8.4, Table 2.4, required figure 8 |
| Cost | Section 8.5, Table 2.6 |
| Contribution report and AI-tool disclosure | Sections 10 and 11 |

**Not done.** The project brief also asks for KL warm-up, for five learning rates and two extra settings per optimiser, and for generated images with all labels. The milestone slides reduce the optimiser study and step 5 to the version reported here. KL warm-up is listed as a limitation in Section 9.

# Appendix B. The predictions in short

The full text is in `results/predictions.md`. Each entry was committed before the runs of its study.

| Study | Prediction | Result |
|---|---|---|
| Autoencoder settings | 16 numbers: highest error. 256: lowest, with a small gain over 64. Denoising: slightly higher error on clean images. Equal training times | Order right; the gain of 256 was large (42 %) and not small |
| Label efficiency | At 10 % of the labels the fine-tuned encoder beats the supervised baseline | Not confirmed; no real difference |
| Advanced classifiers | Both convolutional networks beat the baseline and the transformer; the efficient one comes close to the residual one | Right |
| Optimisers | AdamW and NAdam are faster and end higher than RMSprop and SGD | Speed right for AdamW; the final order was not |
| Discriminator | Sharper images and a much lower FID, but a pixel error above 0.0105 | Right on both points |
| Generated training data | One generated image per real image hurts at 10 % of the labels | Right on VAL; not certain on TEST |

# Appendix C. VAE runs with the other two losses

The negative ELBO can only be compared within one loss.

{{table vae_grid_other}}

# Appendix D. All single runs of step 5

{{table step5_seeds}}

# Appendix E. Main checkpoints

The weights are not in Git. The full list with complete hashes is `results/checkpoints.csv`.

{{table checkpoints}}

# Appendix F. Terms

| Term | Meaning in this report |
|---|---|
| Code, latent vector | The 256 numbers into which the encoder turns an image |
| Rebuild | The image that the decoder makes from the code of a real image |
| New image | An image that the decoder makes from a code that we drew ourselves |
| MSE per pixel | Mean of the squared differences over all 12,288 colour values, with colours in [0, 1] |
| KL | Distance between the code distribution of an image and N(0, I) |
| ELBO | The lower bound of the log-probability that a VAE maximises |
| Active number | A latent number whose mean changes between images (variance above 0.01) |
| FID, KID | Distances between the features of generated and real images; lower is better |
| Agreement | Share of new images that the ResNet recognises as the requested class |
| Macro-F1 | F1 score of every class, averaged with equal weight |
| Linear probe | A single linear layer trained on frozen codes |
| Mode collapse | The generator makes nearly the same few images for all codes |
| Ratio | Number of generated images per real image in the training set |
