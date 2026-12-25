# Autoencoder predictions

Written before training the four runs. Do not change these after seeing results.

## Autoencoder settings

- Date: 2026-12-01
- Member: Seif Mohamed
- Prediction and reason:
  - Run 1 (default, latent size 64): reconstruction error on VAL will be moderate. The rebuilds will be recognisable but blurry, because 64 numbers keep only the main colours and shapes.
  - Run 2 (smaller latent size, 16): highest error of all four runs. With only 16 numbers the network must throw away most detail.
  - Run 3 (larger latent size, 256): lowest error of the four. More numbers allow a closer rebuild, but the gain over latent size 64 will be small.
  - Run 4 (denoising on, latent size 64): slightly higher VAL error than run 1 on clean pictures, because the network trains on noisy inputs. Its rebuilds will be smoother.
  - Training time: roughly the same for all four runs, because the epochs and batch size stay the same.
- Selection criterion: lowest reconstruction error on VAL

## Label efficiency

- Date: 2026-12-01
- Member: Ahmed
- Prediction and reason: At 10% of the labels, the fine-tuned autoencoder encoder will reach a higher VAL macro-F1 than the supervised baseline trained from random weights. The autoencoder saw all TRAIN pictures (about 11,700) during pretraining, while the baseline sees only the labelled 10% (about 1,170) and is likely to overfit them.

## Optimiser study

- Date: 2026-12-22
- Member: Mohamed Ibrahim
- Prediction and reason: On the selected best Milestone 2 classifier trained from scratch under the 5,000-step budget, AdamW and NAdam at a moderate learning rate (around 1e-3) will reach 90% of their best VAL accuracy in fewer steps and achieve higher final VAL macro-F1 than RMSprop and SGD with Nesterov momentum. Adaptive per-parameter step scaling speeds up early convergence on 64x64 ImageNet-10, while decoupled weight decay in AdamW regularizes the network more cleanly than coupled L2 decay in standard Adam. SGD with Nesterov momentum is expected to be more sensitive to learning rate and slower to reach 90% accuracy, though its best learning rate (around 0.03) may close part of the final accuracy gap.

## Advanced classifiers

- Date: 2026-12-22
- Member: Mohamed Ibrahim
- Prediction and reason: Trained from scratch on 11,700 64x64 ImageNet-10 pictures, both convolutional architectures (Residual network and EfficientNet64) will clearly outperform the Milestone 1 supervised baseline (0.5919 VAL macro-F1) and will beat the from-scratch Vision Transformer (ViT), because convolutional layers have strong local translation-equivariant inductive bias that learns faster on a small dataset. Between the two CNNs, EfficientNet64 (~0.8M parameters with depthwise separable MBConv blocks and BatchNorm) is expected to achieve strong generalization close to or competitive with the Residual network while using substantially fewer parameters.

## Discriminator (VAE versus VAE-GAN)

- Date: 2026-12-26
- Member: Ibrahim Eldawy
- Prediction and reason: Adding the discriminator will make the images sharper but the pixel error worse. FID against TRAIN will drop a lot compared with the plain VAE (198.7 to 205.7 in step 3), because the discriminator punishes blur, which is the main weakness of the VAE. The VAL reconstruction error per pixel will get worse than the 0.0105 of the plain VAE, because the sharp details that the decoder adds rarely line up pixel by pixel with the original.
- Selection criterion: lowest FID against TRAIN of samples from the Gaussian fitted to the TRAIN codes. TEST is not used.

## Generated images as training data

- Date: 2026-12-26
- Member: Ibrahim Eldawy
- Prediction and reason: At 10 % of the labels, adding one generated image per real image will hurt the best classifier. The class Gaussians are fitted on only about 117 codes per class and overlap, so many generated images will not show the requested class and act like wrong labels.
- Decision rule: a difference in VAL macro-F1 counts as real only if it is larger than the larger standard deviation over the three seeds.
