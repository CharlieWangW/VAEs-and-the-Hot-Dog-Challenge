# Part 2 — Hot-dog generation

The default generator uses the 64-channel rectified flow from `50300bb0`, which scored **19.3/25** on LabTS. Rectified flow suited the single-GPU experiments because each training target can be computed directly from a cached image latent and a fresh Gaussian noise sample.

## Data and method

The course dataset contains 9,000 synthetic hot-dog images for training and 1,000 held out for evaluation. Preprocessing resizes each RGB image to 112×112 with bilinear interpolation and scales the intensities to [0, 1]. Image gradients in warm-coloured regions determine whether to transpose or reflect the image before encoding. Frozen TAESD maps each image to a 4×14×14 latent. Caching these latents avoids running the encoder at every training step, and the compact decoder keeps the submitted weights small. Each latent channel is standardised using its training-set mean and standard deviation. K-means groups pooled latent means and standard deviations into 32 layout classes using the training split.

A randomly initialised 64-channel residual network predicts velocity, with 4-head attention over the 196 latent positions. For a data latent `x`, Gaussian noise `e` and time `t = sigmoid(1.3 × N(0, 1))`, the input is `(1 − t)x + te` and the MSE target is `e − x`. Layout labels are dropped for 15% of training examples. Training used seed 112, batch size 64, AdamW with constant learning rates of 0.0002 for the network and 0.003 for the layout embedding, BF16 autocast and an FP32 exponential moving average (EMA).

The RGB refiner first learned from paired training images and TAESD reconstructions for 5,000 updates. For the next 10,000 updates, each batch contained 24 such pairs and 16 unpaired samples from an earlier 32-channel generator. Pixel and gradient losses compare the paired reconstructions with their targets. A patch discriminator supplies a texture signal, while a pooled reconstruction loss limits changes to the coarse structure of the unpaired images.

## Sampling and compute

For each sample, the generator draws fresh Gaussian noise and chooses a layout according to its frequency in the training set. It integrates the velocity field from noise to data in 32 Heun steps, with layout guidance 0.25, early model guidance 0.5 for `0.2 < t < 0.8`, and churn 4 for `0.05 < t < 0.85`. After decoding, the sampler restores an orientation drawn from the layout's observed pose frequencies. A 3×3 binomial filter smooths the chroma of the refiner's RGB correction before the sampler applies 90% of that correction.

The following command reproduces the main training run.

```bash
python train_layout.py --from-scratch --pose --time-sampling logit-normal --base 64 --bf16 --steps 90000 --run-name scratch_w64
```

The submitted generator uses the EMA checkpoint at 75k updates, reached in **24.9 minutes** on a local RTX 4060. The full 90k run took **30.4 minutes**, with **313 MiB** peak PyTorch-allocated memory. The two refiner stages took 3.5 and 11.1 minutes. Training across all Part 2 experiments took approximately 5.06 GPU hours, excluding data preparation, sampling and evaluation. With per-channel INT8 quantisation of large tensors, the committed weights total 4,464,616 bytes. [Training and packaging commands](https://gitlab.doc.ic.ac.uk/lab2627_autumn/60038_VAEs_and_the_hot-dog_challenge_cw2923/-/blob/fec1e7dfc5bcade162266b3da9c4c3adc87c4d48/README.md#reproduce-the-coursework)

## Results and limitations

The local metrics in both tables average two sampling seeds (381 and 9023) for each checkpoint. All 1,024 images from each seed count towards both metrics. The classifier metric penalises near-duplicates. To compare the generated and held-out images, the local evaluation computes Gaussian MMD² × 1,000 between their normalised CLIP ViT-B/32 embeddings. Both the classifier and CLIP were used only for evaluation.

In both tables, a dash in the LabTS column marks a configuration used only for local checkpoint or encoder comparisons. Only selected configurations were packaged for LabTS.

| Configuration | Local classifier ↑ | Local CLIP distance ↓ | LabTS / 25 |
|---|---:|---:|---:|
| Width 48, 90k, original RGB correction | 0.2775 | 116.00 | 17.7 |
| Width 48, 90k, chroma-filtered correction | 0.3134 | 117.75 | 19.0 |
| Width 64, 60k, same filter | 0.3067 | 115.79 | — |
| **Width 64, 75k, selected** | **0.3153** | **113.86** | **19.3** |
| Width 64, 90k | 0.3023 | 112.44 | — |
| Width 64, 75k, time embedding scaled by 100 | 0.3100 | 111.02 | 19.0 |

Filtering the chroma of the RGB correction raised the LabTS score by 1.3 points with network width and training steps held fixed. The best run used both a wider network and an earlier checkpoint, so the official scores cannot separate their contributions. Scaling the time embedding (`797cdb5`) reduced local CLIP distance, yet the LabTS score fell.

Three continuations started from the selected checkpoint and used the same training budget (12k updates) and RGB correction strength (90%). All outputs were scored at 112 pixels.

| Continuation | Local classifier ↑ | Local CLIP distance ↓ | LabTS / 25 |
|---|---:|---:|---:|
| TAESD encoder, 112 pixels | 0.3087 | 111.97 | — |
| TAESD encoder, 160 pixels | 0.2828 | 88.86 | 19.2 |
| Frozen SD encoder, 112 pixels, TAESD decoder | 0.3038 | 105.07 | — |

Training at higher resolution reduced the local CLIP distance but made the samples less recognisable to the classifier. The same trade-off appeared with a fresh seed. In a separate decoder comparison using identical generated codes, replacing TAESD with the full SD decoder worsened both local metrics.

![First 16 consecutive samples from the selected model, seed 381](figures/wide_pose.png)

The top-right image shows two sausages without a bun. In the second image of the third row, a regular coloured pattern runs across the sausages where individual toppings would be expected.

## Sources & AI Declaration

 The frozen encoder and decoder use the MIT-licensed TAESD architecture and weights. The encoder comparison used Stability AI's frozen SD VAE. [TAESD revision](https://github.com/madebyollin/taesd/tree/fdbae2df989db95761f482efb8977e1182fb68d2) · [SD VAE weights](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)

Early model guidance adapts Autoguidance with a limited guidance interval. Local evaluation uses pretrained CLIP ViT-B/32. [Autoguidance](https://arxiv.org/abs/2406.02507) · [Limited guidance interval](https://arxiv.org/abs/2404.07724) · [CLIP](https://github.com/openai/CLIP)

AI helped with rewording content and improving structure for this model card. It also helped with researching potential experiments choice. Provided suggestion on my evaluation and guidance for PyTorch. 

All suggestions provided by AI are researched, evaluated and validated by myself.
