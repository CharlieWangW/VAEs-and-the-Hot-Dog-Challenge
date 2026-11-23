# Two-stage convolutional VAE

Two stride-2 convolutions (32 and 64 channels) reduce a 28×28 input to 7×7 features. Linear heads predict a diagonal Gaussian mean and log variance. Training samples a differentiable latent using standard normal noise. A linear projection and two transposed convolutions decode it. Both stages use Adam at 0.002, batch 256 and seed 38. Beta rises linearly from zero to one over the first 4 and 13 epoch intervals respectively.

| Stage | Train / test | Latent | Parameters | Epochs | Train + evaluation time | Peak allocated GPU memory | Final test NLL / KL per image |
|---|---:|---:|---:|---:|---:|---:|---:|
| MNIST | 60,000 / 10,000 | 32 | 370,945 | 12 | 12.92 s | 276 MiB | 45.35 / 36.42 |
| Hot dogs | 9,000 / 1,000 | 10 | 165,975 | 40 | 6.86 s | 182 MiB | 4674.88 / 48.74 |

Timings cover epoch loops on a local NVIDIA RTX 4060. On the first 1,024 training images, 81.60% of MNIST intensities and 0.20% of resized RGB hot-dog intensities were exactly black or white. MNIST is thresholded at 128/255 and uses a Bernoulli likelihood with logits. RGB uses a Gaussian with fixed standard deviation 0.2 and a tanh mean in [−1,1]. Both losses sum over pixels and average over examples. Gaussian NLL omits its additive constant.

| Evidence | MNIST | Hot dogs |
|---|---|---|
| Raw intensities | ![](figures/mnist_hist.png) | ![](figures/hotdog_hist.png) |
| Training and held-out objectives | ![](figures/mnist_curves.png) | ![](figures/hotdog_curves.png) |
| Input above posterior-mean reconstruction | ![](figures/mnist_recon.png) | ![](figures/hotdog_recon.png) |
| Standard normal prior | ![](figures/mnist_prior.png) | ![](figures/hotdog_prior.png) |
| Linear interpolation between posterior means | ![](figures/mnist_interp.png) | ![](figures/hotdog_interp.png) |

![MNIST posterior means coloured by test label](figures/mnist_tsne.png)

The MNIST prior produces several legible 3s, 6s and 9s alongside broken strokes. Hot-dog samples preserve broad orange centres and grey backgrounds but lose bun edges and toppings. Downsampling removes texture before training. The ten-dimensional bottleneck and squared pixel error favour averaging ambiguous details. The positive held-out KL shows the encoder still conveys information. Challenge generation bilinearly enlarges 28×28 prior samples to 112×112.

**Official LabTS result.** Commit `0a95ee8b7143216abb682d7a117bb8971970b9fd` generated 1,024 images in 50 seconds on 23 November 2026. Mean hot-dog probability was 0.0090, diversity factor 0.0645, classifier metric 0.0006 and CMMD 6.5770. The generation challenge awarded 0.0/25. The classifier component reached the floor, giving zero combined quality despite a positive distributional score of 8.7/100. The leaderboard screenshot is pending. Sources include torchvision MNIST, the supplied course dataset loader and starter skeleton. OpenAI Codex assisted with implementation, training, figure generation and writing. No pretrained weights were used in Part 1.

