# Two-stage convolutional VAE

Two stride-2 convolutions (32 and 64 channels) reduce a 28×28 input to 7×7 features. Linear heads predict a diagonal Gaussian mean and log variance. Training samples a differentiable latent using standard normal noise. A linear projection and two transposed convolutions decode it. Both stages use Adam at 0.002, batch 256 and seed 38. Beta rises linearly from zero to one over the first 4 and 13 epoch intervals respectively.

| Stage | Train / test | Latent | Parameters | Epochs | Train + evaluation time | Peak allocated GPU memory | Final test NLL / KL per image |
|---|---:|---:|---:|---:|---:|---:|---:|
| MNIST | 60,000 / 10,000 | 32 | 370,945 | 12 | 12.92 s | 276 MiB | 45.35 / 36.42 |
| Hot dogs | 9,000 / 1,000 | 10 | 165,975 | 40 | 6.86 s | 182 MiB | 4674.88 / 48.74 |

Timings cover epoch loops on a local NVIDIA RTX 4060 (8GB VRAM). On the first 1,024 training images, 81.60% of MNIST intensities and 0.20% of resized RGB hot dog intensities were exactly black or white. MNIST is thresholded at 128/255 and uses a Bernoulli likelihood with logits. RGB uses a Gaussian with fixed standard deviation 0.2 and a tanh mean in [−1,1]. Both losses sum over pixels and average over examples. Gaussian NLL omits its additive constant.

![MNIST samples, reconstructions, original intensities and interpolation](figures/mnist_overview.png)

![Hot-dog samples, reconstructions, original intensities and interpolation](figures/hotdog_overview.png)

![MNIST train and test losses](figures/mnist_curves.png)

![Hot-dog train and test losses](figures/hotdog_curves.png)

![MNIST posterior means coloured by test label](figures/mnist_tsne.png)

On MNIST, the decoder preserves individual strokes. The interpolation changes a 7 into a 2 as the lower stroke appears. In the t-SNE plot, 0 and 1 each form a distinct cluster, while 4 and 9 overlap. Their similar strokes help explain why the encoder places some examples close together.

On hot dogs, the reconstruction often preserves the plate rim while the bun and toppings merge into an orange patch. Interpolating changes the patch and background smoothly, but the food stays indistinct. Downsampling removes texture before training, and the small latent and squared pixel error favour averaging details that the decoder cannot resolve. The KL stays above zero, so complete posterior collapse does not explain these images. Bilinear enlargement to the required 112×112 preserves the blur.

The Part 1 VAE (`0a95ee8b7143`) scored **0.0/25** on LabTS. The classifier rarely recognised a hot dog and the diversity penalty further reduced the classifier metric to the scoring floor.

![Official leaderboard row for the Part 1 VAE](figures/leaderboard.png)

Both stages were trained from scratch using the given VAE skeleton, torchvision MNIST and the given hot dog dataset loader.

## AI Declaration
AI helped with rewording content for this model card. Provided suggestion on my evaluation and guidance for writing PyTorch. 

All the suggestions provided by AI are researched, evaluated and validated by myself.
