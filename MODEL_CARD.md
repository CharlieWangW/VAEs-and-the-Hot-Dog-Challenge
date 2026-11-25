# Part 2 — Hot-dog generation

The default generator uses the 64-channel rectified flow from `50300bb0`, which scored **19.3/25** on LabTS. Rectified flow fits the velocity along a known path between data and noise, so the same network can generate a sample by integrating that velocity backwards.

## Data and method

The hot dog dataset contains 9,000 synthetic training images and 1,000 held out images. Images are resized bilinearly to 112×112 RGB in [0, 1]. A warm colour gradient heuristic estimates orientation and applies a transpose or reflection before encoding. Frozen TAESD compresses each image to a 4×14×14 latent. Its small decoder keeps the submitted weights compact, and caching the latents makes training the flow practical on one GPU. Latents are standardised using training set channel statistics. K-means groups pooled latent means and standard deviations into 32 layout classes using the training split.

A randomly initialised 64-channel residual network predicts velocity, with 4-head attention over the 196 latent positions. For a data latent `x`, Gaussian noise `e` and time `t = sigmoid(1.3 × N(0, 1))`, the input is `(1 − t)x + te` and the MSE target is `e − x`. The network embeds `t` directly. Layout labels are dropped for 15% of training examples. Training used seed 112, batch size 64, AdamW with constant learning rates of 0.0002 for the network and 0.003 for the layout embedding, BF16 autocast and an FP32 exponential moving average (EMA).

The RGB refiner first learned from paired training images and TAESD reconstructions for 5,000 updates. Another 10,000 updates mixed 24 pairs per batch with 16 unpaired outputs sampled from an earlier 32-channel generator. Pixel and gradient losses preserve paired detail. A patch discriminator encourages texture, and a pooled reconstruction loss constrains coarse changes on unpaired outputs.

## Sampling and compute

Generation draws fresh Gaussian noise and a layout from its training frequency. It integrates the velocity field from noise to data in 32 Heun steps, with layout guidance 0.25, early model guidance 0.5 for `0.2 < t < 0.8`, and churn 4 for `0.05 < t < 0.85`. After decoding, the sampler restores an orientation drawn from the layout's observed pose frequencies. It applies 90% of the refiner's RGB correction and smooths its chroma with a 3×3 binomial filter.

On a local RTX 4060, the main run reached the selected 75k EMA in **24.9 minutes** and finished 90k updates in **30.4 minutes**, with **313 MiB** peak PyTorch-allocated memory. The two refiner stages took 3.5 and 11.1 minutes. Across all Part 2 experiments, including preliminary runs, unsuccessful configurations and the ablation studies reported below, the recorded training time totalled approximately 5.06 GPU hours, excluding data preparation, sampling and evaluation. Large weight tensors use per output channel INT8 storage. The committed weights total 4,464,616 bytes. Run `python generate.py --out samples --n 1024` to generate 112×112 RGB PNGs. [Training and packaging commands](README.md#reproduce-the-coursework)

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

Filtering the colour correction produced the largest official gain in this comparison (+1.3 points). The later checkpoint lost recognition, and the scaled time embedding (`797cdb5`) lowered local CLIP distance but also lowered the LabTS score. These comparisons motivated keeping the original time embedding and the earlier checkpoint.

Three continuations started from the selected checkpoint and used the same training budget (12k updates) and RGB correction strength (90%). All outputs were scored at 112 pixels.

| Continuation | Local classifier ↑ | Local CLIP distance ↓ |
|---|---:|---:|
| TAESD encoder, 112 pixels | 0.3087 | 111.97 |
| TAESD encoder, 160 pixels | 0.2828 | 88.86 |
| Frozen SD encoder, 112 pixels, TAESD decoder | 0.3038 | 105.07 |

Higher resolution improved distributional similarity at the cost of recognition. A fresh seed reproduced that trade off. The SD encoder gave a smaller shift in the same direction. In a separate decoder comparison using identical generated codes, replacing TAESD with the full SD decoder worsened both local metrics.

![First 16 consecutive samples from the selected model, seed 381](figures/wide_pose.png)

The plate and bun are recognisable in the top left sample. The top right sample contains two bare sausages, and the second image in row three has a repeating coloured pattern across the sausages. The grid varies in framing and plate colour, but the model sometimes misses the bun or renders toppings as regular texture.

## Sources & AI Declaration

 The frozen encoder and decoder use the MIT-licensed TAESD architecture and weights. The encoder comparison used Stability AI's frozen SD VAE. [TAESD revision](https://github.com/madebyollin/taesd/tree/fdbae2df989db95761f482efb8977e1182fb68d2) · [SD VAE weights](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)

Early model guidance adapts Autoguidance with a limited guidance interval. Local evaluation uses pretrained CLIP ViT-B/32. [Autoguidance](https://arxiv.org/abs/2406.02507) · [Limited guidance interval](https://arxiv.org/abs/2404.07724) · [CLIP](https://github.com/openai/CLIP)

AI helped with rewording content and improving structure for this model card. It also helped with researching potential experiments choice. Provided suggestion on my evaluation and guidance for PyTorch. 

All suggestions provided by AI are researched, evaluated and validated by myself.
