# Hot-dog generation with latent rectified flow

**RGB refinement without high-frequency colour artefacts.** The previous 90,000-step version, `fa06d6655ed5`, received **17.7/25** on LabTS with a classifier metric of 0.2814, diversity of 1.0000, CMMD of 2.328 and an efficiency multiplier of ×1.00. Its sample grid showed repeating red, yellow and green speckles on several sausages. Matched decoder-only, 45%-refinement, INT8 and FP16 samples located most of that texture in the RGB correction. [Official baseline score](https://gpudojo.doc.ic.ac.uk/leaderboard/?q=fa06d665)

The candidate decomposes the refiner's correction into a luminance term and two independent colour dimensions represented in RGB. It preserves the luminance term and filters the colour term with a normalised 3×3 binomial kernel before applying the 90% blend and clipping. This processes every sample deterministically.

| Refinement setting | Classifier, seeds 381 / 9023 ↑ | Local CLIP distance, seeds 381 / 9023 ↓ |
|---|---:|---:|
| 90% blend, previous baseline | 0.2817 / 0.2732 | 117.74 / 114.26 |
| 45% blend | 0.2426 / 0.2350 | 104.33 / 99.69 |
| 65% blend | 0.2663 / 0.2591 | 106.42 / 102.18 |
| 90% blend, 65% chroma filtering | 0.3067 / 0.2964 | 117.65 / 114.08 |
| **90% blend, full chroma filtering** | **0.3193 / 0.3074** | **119.51 / 115.99** |

All variants use the same 1,024 base images per seed and have zero detected near-duplicates. On the combined 2,048 images, average adjacent-pixel chroma variation fell from 6.34 to 5.12 in 8-bit channel units. The selected variant led both seeds on recognition with a small increase in local CLIP distance. Total weight storage is 3,751,899 bytes. The chroma-filtered candidate awaits an official result.

**From-scratch layout training.** The main width-48 velocity network was randomly initialised with full-resolution attention and all 32 layout classes available from the first update. Pose processing, channel moments, class probabilities and pose counts match the staged model. The TAESD codec stayed frozen. Training used the same straight-line velocity objective, logit-normal time draws, batch 64, seed 112 and 15% label dropout. AdamW used constant learning rates of 0.0002 for the velocity network and 0.003 for the layout embedding. BF16 autocast was used for training, with FP32 parameters and EMA. The run reached 123,000 updates in 2,283.5 seconds on an RTX 4060, with 243.5 MiB peak allocated by PyTorch.

| Main-model training route | Classifier, seeds 381 / 9023 ↑ | Local CLIP distance, seeds 381 / 9023 ↓ |
|---|---:|---:|
| Staged, 123,000 total updates, official baseline `47164e3` | 0.2663 / 0.2570 | 116.11 / 118.49 |
| From scratch, 60,000 updates | 0.2805 / 0.2727 | 123.72 / 121.98 |
| **From scratch, 90,000 updates** | **0.2817 / 0.2732** | **117.74 / 114.26** |
| From scratch, 123,000 updates | 0.2812 / 0.2632 | 117.11 / 118.26 |

The default uses the 90,000-step EMA, reached after 1,648.5 seconds. Every row uses the same INT8 storage, early guidance network, RGB refiner and sampler settings. All 1,024 images per seed were retained, with zero detected near-duplicates. The 90,000-step checkpoint led the two-seed averages. At 123,000 equal updates, the from-scratch route retained an average recognition advantage, while the local distribution distance was slightly higher. The comparison evaluates the training recipes as a whole, including the time schedule, learning rates and training precision.

**Matched continuation and spatial layout experiment.** Two INT8 candidates started from the same 48-channel pose EMA after its original logit-normal fine-tune. Both continued for 20,000 updates with AdamW, batch size 64, seed 112, a learning rate of 0.00008 for the velocity network and 0.0002 for the layout embedding. The control used the existing class condition and took 882.4 seconds on the local RTX 4060. The spatial experiment took 892.9 seconds. Runs overlapped on the same GPU.

The spatial branch averages each training latent to a 4×4 map, standardises the four channels and learns a class-conditional flow for those maps at learning rate 0.0005. The main velocity model sees the bilinearly upsampled map through a zero-initialised convolution. Training adds Gaussian jitter with standard deviation 0.10 in standardised map space and drops the map on the unconditional branch. Both flows minimise straight-path velocity MSE. At inference the prior generates each coarse map from fresh Gaussian noise with 12 Heun steps. The main sampler then uses its usual 32 steps. No training maps are stored in the checkpoint.

| Configuration | Classifier, seeds 381 / 9023 ↑ | Local CLIP distance, seeds 381 / 9023 ↓ | Total weight bytes |
|---|---:|---:|---:|
| Earlier INT8 baseline, `581273ae80cd` | 0.2649 / 0.2393 | 118.62 / 124.22 | 3,751,835 |
| Spatial prior, 10,000 updates | 0.2554 / — | 136.49 / — | 3,874,190 |
| Spatial prior, 20,000 updates | 0.2498 / 0.2532 | 128.79 / 131.29 | 3,874,190 |
| Spatial prior, 20,000 updates and churn 1 | 0.2415 / 0.2385 | 139.35 / 138.03 | 3,874,190 |
| Class-only continuation, 5,000 updates | 0.2605 / 0.2480 | 118.15 / 125.60 | 3,751,835 |
| Class-only continuation, 16,000 updates | 0.2635 / 0.2490 | 117.01 / 120.80 | 3,751,835 |
| **Class-only continuation, 20,000 updates** | **0.2663 / 0.2570** | **116.11 / 118.49** | **3,751,835** |

The staged baseline uses the class-only continuation. Each run retained all 1,024 images per seed, with zero detected near-duplicates. A dense coarse map may convey more information than a class label, but errors from the learned map prior also reach the main generator. The spatial branch had higher local distribution distance than the matched control on both seeds. The 20,000-step EMA outperformed the 5,000- and 16,000-step snapshots on the two local sample metrics under identical sampling settings. Its submitted velocity tensors match the quantised training EMA, with the same early guide and RGB refiner as the previous INT8 checkpoint.

| LabTS commit | Classifier ↑ | Official CMMD ↓ | Efficiency multiplier | Challenge mark / 25 |
|---|---:|---:|---:|---:|
| [Original 90% refinement, retry `d469fc7`](https://gpudojo.doc.ic.ac.uk/leaderboard/?q=d469fc7) | 0.2510 | 2.373 | ×0.99 | 17.1 |
| [FP16 fine-tune `b330b11`](https://gpudojo.doc.ic.ac.uk/leaderboard/?q=b330b11) | 0.2623 | 2.360 | ×0.99 | 17.2 |
| [Initial INT8 `581273a`](https://gpudojo.doc.ic.ac.uk/leaderboard/?q=581273a) | 0.2650 | 2.421 | ×1.00 | 17.3 |
| [INT8 continuation `47164e3`](https://gpudojo.doc.ic.ac.uk/leaderboard/?q=47164e3) | 0.2666 | 2.335 | ×1.00 | 17.5 |

**Weight storage and detail experiments.** For compact storage, large weight tensors use symmetric INT8 values and FP32 scales per output channel. Biases, normalisation parameters and small tensors retain their original types. The generator restores floating-point tensors before loading the networks. The VAE checkpoint retains its original format. This measures storage efficiency with the same floating-point inference operations.

The two-stage experiment conditioned a new RGB residual velocity model on a 56×56 coarse image and generated a correction at 112×112. The first-stage weights stayed fixed. Training conditions came from real images and their paired frozen-decoder reconstructions, with added blur and Gaussian noise. The model trained for 7,000 AdamW updates (batch 32, learning rate 0.00025, seed 813, 154.6 seconds on RTX 4060). Its eight-step Heun sampler produced visible coloured grain around plate rims, on the background and on the fillings. Blending 65% of the prediction into the first-stage image reduced the grain but still underperformed the earlier RGB refiner. [Cascaded generation and conditioning augmentation](https://jmlr.csail.mit.edu/papers/volume23/21-0635/21-0635.pdf)

| Configuration | Classifier, seeds 381 / 9023 ↑ | Local CLIP distance, seeds 381 / 9023 ↓ |
|---|---:|---:|
| Prior 17-point model, FP16 storage | 0.2625 / 0.2427 | 122.02 / 126.69 |
| **INT8 storage, 90% RGB refinement** | **0.2649 / 0.2393** | **118.62 / 124.22** |
| INT8 storage, 80% RGB refinement | 0.2617 / 0.2351 | 113.79 / 119.63 |
| INT8 storage, refiner retrained on width-48 outputs | 0.2399 / 0.2205 | 122.27 / 129.32 |
| Two-stage residual flow, 100% blend | 0.1260 / 0.1234 | 610.35 / 631.97 |
| Two-stage residual flow, 65% blend | 0.2147 / 0.2084 | 475.52 / 492.24 |

Each seed generated 1,024 samples with zero detected near-duplicates. The retrained refiner started from the paired 5,000-step checkpoint and trained for 8,000 updates (248.1 seconds) with 4,096 unrefined outputs from the INT8 width-48 generator. It was evaluated with the same INT8 first stage and 90% refinement strength. The selected INT8 setting reduced the committed weight total from 6,664,456 to 3,751,835 bytes, while its mean local recognition moved from 0.2526 to 0.2521. The lower-strength INT8 setting had a lower local CLIP distance but lost recognition on both seeds.

**Generator training.** The model uses width 48 with 60,000 base updates, 20,000 attention updates and 15,000 pose-conditioned updates before the 8,000-step fine-tune described below. The first three stages took 1,429.5, 391.2 and 285.4 seconds on the local RTX 4060. The original 32-channel early model guides only at 0.2 < t < 0.8. Layout guidance stays active throughout. The selected RGB refiner trained for 10,000 updates in 665.9 seconds using 4,096 independently generated training images from the 32-channel pose model.

| Width and sampling change | Classifier, seeds 381 / 9023 ↑ | Local CLIP distance, seeds 381 / 9023 ↓ |
|---|---:|---:|
| 32, original | 0.1984 / 0.1771 | 144.00 / 147.69 |
| 32, mid-trajectory early guidance | 0.2164 / 0.2017 | 141.51 / 148.14 |
| 32, no early guidance | 0.1505 / 0.1562 | 226.56 / 226.99 |
| 32, retrained refiner | 0.2231 / 0.2021 | 160.65 / 161.86 |
| 32, mid-trajectory guidance and retrained refiner | 0.2385 / 0.2266 | 154.19 / 158.68 |
| 48, original guidance and refiner | 0.1944 / 0.1962 | 121.72 / 122.80 |
| 48, retrained refiner | 0.2252 / 0.2118 | 139.96 / 141.73 |
| 48, mid-trajectory guidance | 0.2256 / 0.2195 | 120.49 / 120.43 |
| 48, mid-trajectory guidance and retrained refiner | 0.2519 / 0.2412 | 132.57 / 133.32 |

Each setting generated 1,024 images per seed with zero detected near-duplicates. The selected setting improved both local metrics over the width-32 baseline on each seed. LabTS reported a scorer CUDA out-of-memory error for `ed0db0a1dd59` and recorded no score. A local re-run validated all 1,024 RGB PNGs at 112×112 and reproduced the seed-381 classifier metric.

**Refinement and sampler comparison.** With the width-48 checkpoint fixed, the decoder output is moved a fraction of the way towards the refiner's RGB prediction before clipping. The table shows averages over seeds 381 and 9023, with 1,024 samples per seed and zero detected near-duplicates for every setting.

| Refiner strength | Heun steps | Churn | Classifier ↑ | Local CLIP distance ↓ |
|---:|---:|---:|---:|---:|
| 1.00 | 32 | 4 | 0.2466 | 132.95 |
| 0.75 | 32 | 4 | 0.2411 | 119.57 |
| **0.90** | **32** | **4** | **0.2457** | **126.80** |
| 1.00 | 48 | 6 | 0.2401 | 138.69 |

The default applies 90% of the predicted correction.

**Fine-tuning and layout guidance.** Starting from the same width-48 pose EMA, each fine-tuning run used 8,000 additional updates, AdamW at 0.00008, layout embedding learning rate 0.0002, batch size 64 and seed 112. The first run kept a uniform time distribution and took 225.1 seconds on the local RTX 4060. The second drew time from the sigmoid of a zero-mean Gaussian with standard deviation 1.3 and took 181.8 seconds. Both used uniform time for held-out loss evaluation, yielding 1.0066 and 1.0072 respectively.

| Change from the 90% refiner baseline | Classifier, seeds 381 / 9023 ↑ | Local CLIP distance, seeds 381 / 9023 ↓ |
|---|---:|---:|
| Baseline | 0.2508 / 0.2405 | 126.51 / 127.08 |
| Layout guidance 0.75 | 0.2425 / — | 125.02 / — |
| Early-model guidance 0.65 | 0.2458 / — | 140.21 / — |
| Layout guidance 0.25 | 0.2508 / 0.2472 | 123.61 / 126.46 |
| Uniform-time fine-tuning | 0.2510 / 0.2412 | 121.20 / 126.01 |
| Logit-normal fine-tuning | 0.2605 / 0.2386 | 122.18 / 125.92 |
| **Logit-normal fine-tuning and layout guidance 0.25** | **0.2625 / 0.2427** | **122.02 / 126.69** |

Each seed produces 1,024 images with zero detected near-duplicates. This fine-tune used the combined setting, which improved both local metrics on both seeds over the 90% refiner baseline. Layout guidance 0.25 alone had a higher recognition score on seed 9023.

![First sixteen samples from the selected 90,000-step model with chroma-filtered refinement](figures/wide_pose.png)

**Previous official baseline (width 32).** The following official score and selected-generator description refer to the earlier checkpoint.

LabTS awarded the selected commit `4b57e50ae4de` **16.0/25** on 1,024 images. Its classifier metric was 0.1985, diversity 1.0000 and CMMD 2.650. The board reported 5.4 MB and an efficiency multiplier of ×0.99. Compared with the 14.5-point attention model, recognition accounted for most of the gain. A clean clone passed all ten tests. [Official result](https://gpudojo.doc.ic.ac.uk/leaderboard/?q=4b57e50a)

**Selected generator.** The default is the pose-conditioned 112-pixel flow with 32 learned layout embeddings, early-model guidance, 32 stochastic Heun steps and the unpaired RGB refiner. The flow checkpoint includes the early field, layout and orientation probabilities and refiner. The three committed weight files total 5,673,336 bytes. The normal entry point produced a public metric of 0.1984 and local CLIP distance of 144.00 on seed 381. Seed 9023 gave 0.1771 and 147.69. All 1,024 samples in each run were kept, with no detected near-duplicates.

![First sixteen samples from the selected model, seed 381](figures/selected_flow.png)

Most central samples show a long sausage and two bun edges. The top-left plate has a grainy halo, and the lower-left green filling blends into the bun. Several plates contain repeated parallel sausages. Sharper detail improved recognition while leaving occasional compositional errors.

The alternative high-resolution model trained for 48,000 updates from scratch on 224-pixel encodings and their horizontal flips. Its 2,524,688-parameter multiscale velocity network used AdamW, batch 48, a 500-step warmup to 0.0003 and a drop to 0.000195 after 30,000 updates. Training took 1,869.1 s on the local RTX 4060. Its 32-step sampler scored 0.0902 with local distance 263.52, or 0.1380 and 241.11 after applying the same unpaired refiner to its PNGs. The smaller pose model led both measures.

**Method and data.** A frozen TAESD encoder compresses bilinearly resized 112×112 RGB images in [0,1] to deterministic 4×14×14 latents. Its small decoder ships with the repository for offline sampling. The only generator training data were the 9,000 synthetic images in the official training split. Training caches FP16 codes and standardises each channel with training-set moments. The 1,000-image test split supplies monitoring loss and a distribution reference.

The 436,900-parameter baseline residual convolutional network predicts velocity at 14×14 with sinusoidal time embeddings. For data latent x, independent standard normal e and uniform t, it learns e−x at (1−t)x + te. AdamW minimises velocity MSE at a constant learning rate of 0.0003, batch 64 and gradient norm limit 1. The baseline sampler integrates from noise to data with 24 Heun steps, using the EMA models at steps 60,000 and 1,500. Its velocity is 1.5v(late) − 0.5v(early). At intermediate times (0.05 < t < 0.85) the selected sampler first increases the noise level by three time increments with fresh Gaussian noise, then integrates back to the next scheduled time. After undoing standardisation, the frozen decoder outputs RGB. All generated images are kept.

**What changed.** Every row uses the same 1,024 Gaussian draws, seed 381 and 24 Heun steps. The supplied local classifier found zero near-duplicates for these runs. The independent distribution measure is biased Gaussian MMD² × 1,000 on normalised OpenAI CLIP ViT-B/32 features against the held-out images (bandwidth 0.5). Its scale differs from LabTS CMMD. Dashes indicate unmeasured values.

| Architecture | Updates | Guidance | Public metric ↑ | Local CLIP MMD² × 1,000 ↓ |
|---|---:|---:|---:|---:|
| Single scale | 1,500 | 0 | 0.02367 | — |
| Single scale | 6,000 | 0 | 0.03992 | — |
| 7×7 attention bottleneck | 20,000 | 0 | 0.04351 | 464.99 |
| Single scale | 20,000 | 0 | 0.05594 | 431.72 |
| Single scale | 20,000 | 1 | 0.05946 | 329.24 |
| Single scale | 60,000 | 0 | 0.06578 | 387.53 |
| Single scale | 60,000 | 1 | 0.07319 | **271.23** |
| **Selected single scale** | **60,000** | **0.5** | **0.07730** | **298.88** |

Longer training improved both local metrics. The larger attention variant underperformed at equal updates. Euler at 6,000 steps gave 0.04068 versus Heun’s 0.03992 on this seed. Full guidance gave the closest CLIP distribution. Half guidance improved recognition, retained more texture in the contact sheet and substantially improved distribution distance over unguided sampling. These are single-seed comparisons. LabTS scored commit `101de830` at 10.7/25 with classifier metric 0.0773, diversity factor 1.0000 and CMMD 3.1372.

**Budget.** The single-scale run took 920.6 cumulative training-loop seconds on the local RTX 4060 and the separate 522,404-parameter attention run took 382.4 seconds. Runs partially overlapped. Initial latent preparation and setup took 41.7 seconds. Peak PyTorch allocation including preparation was 411 MiB. Both runs used training seed 38. Flow and decoder weights are stored in half precision and loaded into FP32 modules for generation.

![Training and held-out velocity losses](figures/flow_training.png)

With weights fixed, intermediate re-noising at strengths 1 and 3 raised the local public metric to 0.0870 and 0.0933. Local CLIP distances fell to 274.83 and 253.74. All three runs used seed 381 and 1,024 unfiltered images. LabTS awarded the strength-3 sampler (`ba3fcbc8`) 14.2/25 with a 0.0933 classifier metric, 1.0000 diversity and CMMD 2.857. The original deterministic 20k submissions received 2.1/25 (plain) and 4.8/25 (guided) on LabTS.

**Attention refinement.** Starting from the 60,000-step EMA, a four-head attention layer at full latent resolution mixes all 196 positions in the middle residual block. A zero-initialised output projection preserved the starting velocity field. Another 20,000 AdamW updates trained all 466,212 parameters in 352.9 s (183 MiB peak allocated). Sampling uses the refined EMA with the same early-model guidance, stochastic refresh and decoder. On 1,024 unfiltered images, the local classifier metric rose from 0.0933 to 0.0946, duplicate fraction remained zero and local CLIP distance fell from 253.74 to 230.57. Held-out velocity MSE fell from 1.0629 to 1.0484. Continued training and the added attention both changed in this comparison.

LabTS awarded the attention-refined commit `bef48da06f99` **14.5/25** on 1,024 images. The classifier metric was 0.0946, diversity was 1.0000, CMMD was 2.661 and the leaderboard reported 4.8 MB of weights. A clean clone of this commit passed all six tests, including offline generation of 1, 17 and 1,024 distinct RGB PNGs at 112×112. [Official result](https://gpudojo.doc.ic.ac.uk/leaderboard/?q=bef48da)

![First sixteen attention-refined samples](figures/context_flow.png)

The bottom row includes a recognisable diagonal sausage and a horizontal filled bun. In the top-right panel, disconnected red pieces sit inside an almost circular bun. Several plates have clean silhouettes while fillings lose texture or merge into glossy red bands. Early-model guidance improves coarse shape more consistently than topping detail.

**RGB detail experiment.** The candidate uses 48 Heun steps, churn 6 and the same half-strength early-model guidance. A small residual network refines the frozen decoder's output. It trained for 5,000 updates (210.9 s on the local RTX 4060) with paired training images, pixel and gradient L1, and a learned patch discriminator. The discriminator is used only during training. The stored FP16 detail weights add 0.68 MB. Starting from the same 1,024 generated PNGs, refinement raised the public metric from 0.0920 to 0.1426 and reduced local CLIP distance from 213.91 to 187.96. Neither set contained near-duplicates. The top row shows the original images and the bottom row their refined counterparts. Buns have clearer rims, but the disconnected pieces in the third image persist.

![Matched samples before and after learned RGB refinement](figures/detail_ablation.png)

**Pose and transfer experiment.** Warm-coloured image gradients indicate the prevailing local edge direction. Before encoding, the trainer transposes and horizontally reflects each image as needed to put this direction into a common 45-degree sector. K-means groups the resulting training codes into 32 coarse layouts using pooled means and standard deviations. Sampling draws a layout from its training frequency, uses classifier-free velocity guidance, and restores an orientation sampled from the layout's four observed pose counts. Only counts and learned network parameters are needed at inference. With 15,000 additional updates (582.8 s), this model reached 0.1121 on 1,024 samples with local CLIP distance 177.69. The 20,000-update layout model without pose processing reached 0.0921 and 215.60 with the same sampling settings.

For unpaired RGB refinement, a separate noise seed produced 4,096 training inputs from the attention model. The detail network continued training for 10,000 updates (570.8 s), combining paired reconstruction supervision with adversarial and coarse-content losses on these generated inputs. Neither evaluator supplied a training signal. On the same pose-model PNGs, the paired refiner scored 0.1672 and 154.99; the unpaired extension scored 0.1984 and 147.40. Both used 0.68 MB of detail weights and had zero local near-duplicates.

**Attribution.** The implementation uses the course starter residual blocks, dataset loader and public classifier, plus the frozen MIT-licensed TAESD encoder and decoder. CLIP ViT-B/32 was used for evaluation. Guidance adapts the early-model method of Karras et al. and a limited guidance interval. [TAESD](https://github.com/madebyollin/taesd/tree/fdbae2df989db95761f482efb8977e1182fb68d2) · [Autoguidance](https://arxiv.org/abs/2406.02507) · [Limited guidance](https://arxiv.org/abs/2404.07724) · [CLIP](https://github.com/openai/CLIP)

