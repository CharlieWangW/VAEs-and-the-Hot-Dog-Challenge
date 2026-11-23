# Latent rectified flow for hot-dog generation

**20,000-step guided candidate.** The training split contains 9,000 course-supplied synthetic images. A frozen Tiny AutoEncoder for Stable Diffusion (TAESD) encodes each RGB image after bilinear resize to 112×112 and scaling to [0,1]. Its deterministic 4×14×14 codes are cached in FP16. Per-channel training means and standard deviations centre and scale codes. The separate 1,000-image test split supplies monitoring loss. TAESD lets the complete decoder ship with the model for offline sampling.

The width-32 convolutional residual network uses sinusoidal time embeddings and skip connections at 14×14. For data code x, independent Gaussian e and uniform t, the input is (1−t)x + te and the velocity target is e−x. AdamW minimises mean squared velocity error (constant learning rate 0.0003, batch 64, gradient norm limit 1). The sampler integrates EMA weights from t=1 to 0 with 24 Heun steps, restores channel scale, decodes and clips to [0,1]. All samples are retained.

**Measured budget.** On a local RTX 4060, the 436,900-parameter network took 312 cumulative training-loop seconds to reach 20,000 updates. Initial dataset encoding and setup took 41.7 s. Peak torch allocation was 411 MiB including encoding. Measurement excludes Python startup and public scoring. Training seed 38.

| Training steps | Sampler | Held-out velocity MSE | Local public metric |
|---:|---|---:|---:|
| 1,500 | Heun 24 | 1.230 | 0.02367 |
| 6,000 | Heun 24 | 1.125 | 0.03992 |
| 6,000 | Euler 24 | 1.125 | 0.04068 |
| 20,000 | Heun 24 | 1.084 | 0.05594 |

Each row uses 1,024 unfiltered outputs, seed 381, and the supplied classifier and duplicate rule. Duplicate fraction was zero throughout. Longer training improved the public metric. Switching solvers at 6,000 steps changed it by only 0.00076 on this seed. Official CMMD and LabTS marks require cluster evaluation.

An additional 7×7 attention bottleneck (522,404 parameters) underperformed the original network at 20,000 steps: public metric 0.04351 versus 0.05594. Guidance instead uses the original network twice, extrapolating its velocity away from its 1,500-step estimate: 2v(strong) − v(early). This improved the 20,000-step public metric to 0.05946. On the same outputs, a separate CLIP ViT-B/32 comparison to 1,000 held-out images improved from 431.72 to 329.24 (lower is better; biased Gaussian MMD squared ×1,000, L2-normalised features, bandwidth 0.5). This local check uses a different scale from official CMMD. The guided grid has sharper plate edges and more recognisable buns, but several fillings become smooth red strips and some plates contain disconnected pieces.

![First sixteen guided samples in generation order](figures/flow_guide1500_1_20000_heun_24.png)

**Sources.** The time-conditioned residual blocks and flow convention build on the course starter. The course supplied the training set and evaluation classifier. The frozen pretrained encoder and decoder come from Ollin Boer Bohan’s TAESD, revision fdbae2df989db95761f482efb8977e1182fb68d2, MIT licence included beside the decoder. OpenAI Codex assisted with implementation, experiment execution, analysis and writing. [TAESD source](https://github.com/madebyollin/taesd/tree/fdbae2df989db95761f482efb8977e1182fb68d2)
