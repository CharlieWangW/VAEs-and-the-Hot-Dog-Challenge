# Part 2 · Hot-dog generation

This candidate uses a 64-channel flow with a sinusoidal embedding of `100 × t`. Its LabTS result is pending. The previous 64-channel model with an embedding of `t` scored **19.3/25** on LabTS at `50300bb`. The previous 48-channel model at `dff91fafbf92` scored **19.0/25** on LabTS. On 1,024 samples, the classifier metric was **0.3189**, diversity was **1.0000**, CMMD was **1.750** and the efficiency multiplier was **×1.00**. [Official result](https://gpudojo.doc.ic.ac.uk/leaderboard/?q=dff91fa)

## Method and data

The model learns rectified flow in frozen TAESD latents. TAESD was chosen for its compact, deterministic 4×14×14 representation and small decoder. The course dataset provides 9,000 synthetic training images and 1,000 held-out images for evaluation. Inputs are bilinearly resized to 112×112 in [0, 1]. A warm-colour gradient heuristic chooses a transpose and reflection to put the dominant edge direction into a common sector before encoding. Latents are standardised with training-set channel moments. K-means on pooled latent means and standard deviations assigns 32 layout labels.

## Training

The width-64 residual velocity network has four-head attention over all 196 latent positions. It was randomly initialised with layout conditioning active from the first update. Given data latent `x`, standard Gaussian noise `e` and `t = sigmoid(1.3 × N(0, 1))`, it predicts `e − x` from `(1 − t)x + te` with mean squared error. Layout labels are dropped on 15% of examples for classifier-free guidance. AdamW uses batch 64, seed 112 and constant learning rates of 0.0002 for the network and 0.003 for the layout embedding. Training uses BF16 autocast and an FP32 EMA. The main network embeds `100 × t`. Interpolation and integration use `t`. The early guidance network retains its original embedding of `t`. Training the selected 75,000-step EMA on a local RTX 4060 took 26.3 minutes and peaked at 313 MiB of PyTorch-allocated memory.

The RGB refiner trained on paired images and frozen-decoder reconstructions for 5,000 updates, then on those pairs plus 4,096 outputs from the earlier 32-channel pose model for 10,000 updates. Its losses use pixel and gradient L1, a learned patch discriminator and low-frequency consistency on generated inputs. The stages took 3.5 and 11.1 minutes on the same GPU. AdamW learning rates were 0.0002 for the refiner and 0.00015 for the discriminator. Batches contain 24 pairs and, in the second stage, 16 generated inputs.

## Sampling and reproduction

Sample the layout from training frequencies and integrate fresh Gaussian noise to data in 32 Heun steps. Layout guidance has strength 0.25. An early 1,500-step model contributes guidance at strength 0.5 for `0.2 < t < 0.8`. Intermediate Gaussian refresh uses churn 4 at `0.05 < t < 0.85`. Decode after undoing standardisation, restore an orientation drawn from the class-specific training counts, and apply 90% of the RGB correction. A 3×3 binomial filter smooths the correction's chroma while preserving its luminance before clipping.

The shipped weights total 4,463,363 bytes. Large tensors use symmetric per-channel INT8 storage and are restored to floating point at load time. A clean committed snapshot generated 1,024 RGB PNGs at 112×112 with `python generate.py --out samples --n 1024`. [Training and packaging commands](README.md#reproduce-the-coursework)

## Evaluation and limitations

Local comparisons use 1,024 samples per seed (381 and 9023). The table reports the two-seed means. Local distance is Gaussian MMD² × 1,000 on normalised CLIP ViT-B/32 features against the held-out split. Official CMMD uses a different scale. The public classifier and CLIP are used for evaluation. All generated images are retained and the comparisons had zero detected near-duplicates.

| Configuration | Local classifier ↑ | Local CLIP distance ↓ | LabTS / 25 |
|---|---:|---:|---:|
| Staged training, 123,000 updates | 0.2617 | 117.30 | 17.5 |
| From scratch, 60,000 updates | 0.2766 | 122.85 | — |
| From scratch, 90,000 updates | 0.2775 | 116.00 | 17.7 |
| From scratch, 123,000 updates | 0.2722 | 117.68 | — |
| 90,000 updates, 45% RGB correction | 0.2388 | 102.01 | — |
| Width 48, 90,000 updates, chroma filter | 0.3134 | 117.75 | 19.0 |
| Width 64, 60,000 updates, same filter | 0.3067 | 115.79 | — |
| Width 64, 75,000 updates, same filter | 0.3153 | 113.86 | 19.3 |
| Width 64, 75,000 updates, time scale 100 | 0.3100 | 111.02 | — |
| Width 64, 90,000 updates, same filter | 0.3023 | 112.44 | — |

At width 48, chroma filtering raised the official score from 17.7 to 19.0. At width 64, 75,000 updates gave the highest mean classifier score while reducing local CLIP distance relative to the width-48 baseline. On a third seed (2137), the selected checkpoint raised the classifier metric from 0.2930 to 0.2983 and reduced local distance from 119.71 to 116.37.

The 70k and 80k checkpoints scored 0.3150/115.35 and 0.3094/115.87 (classifier/distance). Averaging the 70k, 75k and 80k velocity EMAs before quantisation gave 0.3035/116.63. A separate refiner experiment used 4,096 unrefined outputs from the packed 75k generator (seed 14285). Starting from the same paired 5k refiner, 2.5k, 5k and 10k further updates gave 0.2683/121.67, 0.2789/120.70 and 0.3060/125.03. Those updates took 6.8 minutes in total on the RTX 4060. The original 75k generator and refiner led all six alternatives on both two-seed means.

At 30k updates, scaling the time embedding increased mean classifier score from 0.2887 to 0.2911 and reduced mean distance from 122.25 to 118.35. At 75k, distance fell on both selection seeds while mean classifier score fell slightly. On a fresh seed (7619), the classifier rose from 0.3026 to 0.3141 and distance fell from 111.89 to 111.14.

![First sixteen samples from the width-64 setting, seed 381, in generation order](figures/wide_pose.png)

The second image of the third row shows a regular speckled pattern on two sausages. The first image of the last row has oversized green toppings. The top-right image depicts two bare sausages. Widening the network still leaves some buns and toppings poorly defined.

## Sources

The course starter supplied the residual blocks, dataset loader and public classifier. The frozen codec is MIT-licensed TAESD at revision `fdbae2df989db95761f482efb8977e1182fb68d2`. Guidance adapts early-model autoguidance and its restricted time interval. [TAESD](https://github.com/madebyollin/taesd/tree/fdbae2df989db95761f482efb8977e1182fb68d2) · [Autoguidance](https://arxiv.org/abs/2406.02507) · [Limited guidance](https://arxiv.org/abs/2404.07724) · [CLIP](https://github.com/openai/CLIP)
