# Part 2 — Hot-dog generation

The selected model is the 64-channel rectified flow from `50300bb0`. It scored **19.3/25** on LabTS. The later time-embedding experiment (`797cdb5`) scored 19.0/25. This test commit uses the 12k SD-encoder continuation with full-strength RGB correction. Its LabTS score is pending.

## Data and method

The course dataset contains 9,000 synthetic training images and 1,000 held-out images. Images are resized bilinearly to 112×112 RGB in [0, 1]. A warm-colour gradient heuristic estimates orientation and applies a transpose or reflection before encoding. Frozen TAESD compresses each image to a 4×14×14 latent. Its small decoder keeps the submitted weights compact, and caching the latents makes training the flow practical on one GPU. Latents are standardised using training-set channel statistics. K-means groups pooled latent means and standard deviations into 32 layout classes using the training split.

A randomly initialised 64-channel residual network predicts velocity, with four-head attention over the 196 latent positions. For a data latent `x`, Gaussian noise `e` and time `t = sigmoid(1.3 × N(0, 1))`, the input is `(1 − t)x + te` and the MSE target is `e − x`. The network embeds `t` directly. Layout labels are dropped for 15% of training examples. Training used seed 112, batch size 64, AdamW with constant learning rates of 0.0002 for the network and 0.003 for the layout embedding, BF16 autocast and an FP32 exponential moving average (EMA).

The test candidate continues from the 75k EMA for 12k AdamW updates using the frozen SD VAE posterior mode scaled by 0.18215. Learning rates are 0.00008 for the network and 0.0002 for the layout embedding. Labels, orientations and normalisation follow the original run. Fine-tuning took 4.8 minutes on the RTX 4060, excluding encoding. Sampling uses the compact TAESD decoder.

The RGB refiner first learned from paired training images and TAESD reconstructions for 5,000 updates. Another 10,000 updates mixed 24 pairs per batch with 16 unpaired outputs sampled from an earlier 32-channel generator. Pixel and gradient losses preserve paired detail. A patch discriminator encourages texture, and a pooled reconstruction loss constrains coarse changes on unpaired outputs.

## Sampling and compute

Generation draws fresh Gaussian noise and a layout from its training frequency. It integrates the velocity field from noise to data in 32 Heun steps, with layout guidance 0.25, early-model guidance 0.5 for `0.2 < t < 0.8`, and churn 4 for `0.05 < t < 0.85`. After decoding, the sampler restores an orientation drawn from the layout's observed pose frequencies. It applies 100% of the refiner's RGB correction and smooths its chroma with a 3×3 binomial filter.

On a local RTX 4060, the main run reached the selected 75k EMA in **24.9 minutes** and finished 90k updates in **30.4 minutes**, with **313 MiB** peak PyTorch-allocated memory. The two refiner stages took 3.5 and 11.1 minutes. Recorded Part 2 training loops across experiments totalled approximately 5.06 hours, excluding data preparation, sampling and evaluation. Large weight tensors use per-output-channel INT8 storage. The committed weights total 4,463,202 bytes. Run `python generate.py --out samples --n 1024` to generate 112×112 RGB PNGs. [Training and packaging commands](README.md#reproduce-the-coursework)

## Results and limitations

Local results average two seeds (381 and 9023), each with 1,024 samples. The classifier metric includes the duplicate penalty. Local distance is Gaussian MMD² × 1,000 on normalised CLIP ViT-B/32 embeddings against the held-out split. The classifier and CLIP were used for evaluation only. Every generated sample was retained.

| Configuration | Local classifier ↑ | Local CLIP distance ↓ | LabTS / 25 |
|---|---:|---:|---:|
| Width 48, 90k, original RGB correction | 0.2775 | 116.00 | 17.7 |
| Width 48, 90k, chroma-filtered correction | 0.3134 | 117.75 | 19.0 |
| Width 64, 60k, same filter | 0.3067 | 115.79 | — |
| **Width 64, 75k, selected** | **0.3153** | **113.86** | **19.3** |
| Width 64, 90k | 0.3023 | 112.44 | — |
| Width 64, 75k, time embedding scaled by 100 | 0.3100 | 111.02 | 19.0 |

Chroma filtering produced the largest official gain in this comparison (+1.3 points). At width 64, training past 75k reduced local recognition. Scaling the time embedding lowered local CLIP distance on all three seeds tested, including a fresh seed (7619), yet cost 0.3 points on LabTS. This limits how confidently the local distance can rank close candidates.

Starting from the selected 75k EMA, a further 12k updates at 112 pixels gave 0.3087 classifier / 111.97 local distance. Matched training at 160 pixels with the original layout labels and interpolated position embeddings gave 0.2828 / 88.86 after decoding and resizing to 112. A fresh seed (31417) gave 0.3066 / 109.17 at 112 and 0.2847 / 92.13 at 160. Both continuations fell below the selected model on mean recognition.

With the generated codes fixed, the original-precision TAESD decoder gave 0.3132 classifier / 116.53 distance. Substituting the full SD decoder with the same RGB refiner gave 0.2997 / 170.28. The trained 133,408-parameter latent upsampler (8k updates, half blend) gave 0.2691 / 89.97. A separate 12k flow continuation used the frozen SD encoder's posterior mode for training and retained TAESD decoding for sampling. At 90% and 100% RGB correction it gave 0.3038 / 105.07 and 0.3087 / 109.64 respectively. On the reserved seed 6743 the full-strength variant gave 0.3216 / 108.99 versus 0.3156 / 114.03 for the selected baseline. [Frozen SD VAE weights](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)

![First 16 consecutive samples from the SD-encoder test candidate, seed 381](figures/wide_pose.png)

The plate and bun are recognisable in the top-left sample. The third image of the third row has two bare sausages and an incomplete bun, and the second image in row three has a repeating coloured pattern across the sausages. The grid varies in framing and plate colour, but the model sometimes misses the bun or renders toppings as regular texture.

## Sources and AI assistance

The course starter supplied the residual blocks, data utilities and public classifier. The frozen encoder and decoder use MIT-licensed TAESD at revision `fdbae2df989db95761f482efb8977e1182fb68d2`. 

AI helped structure and rewording content for this Markdown model card. Helped with providing potential optimization direction, guidance for PyTorch. All the suggestions provided by AI are researched, evaluated and validated by myself.
