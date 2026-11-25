# Two-stage convolutional VAE

Both stages use the same encoder. Its two stride-2 convolutions have 32 and 64 output channels, respectively, and reduce a 28×28 image to a 7×7 feature map. Two linear heads predict the mean and log variance for each latent dimension. During training, the encoder scales standard normal noise by the predicted standard deviation and adds the mean. A linear projection and two transposed convolutions decode the resulting sample.

Both runs used Adam with a learning rate of 0.002, a batch size of 256 and seed 38. The KL weight rose linearly from 0 to 1 over the first 4 epoch intervals on MNIST and the first 13 on hot dogs.

| Stage | Train / test | Latent | Parameters | Epochs | Train + evaluation time | Peak allocated GPU memory | Final test NLL / KL per image |
|---|---:|---:|---:|---:|---:|---:|---:|
| MNIST | 60,000 / 10,000 | 32 | 370,945 | 12 | 12.92 s | 276 MiB | 45.35 / 36.42 |
| Hot dogs | 9,000 / 1,000 | 10 | 165,975 | 40 | 6.86 s | 182 MiB | 4674.88 / 48.74 |

Timings cover training and evaluation on a local NVIDIA RTX 4060 (8 GB VRAM).

Among the first 1,024 training images in each dataset, 81.60% of MNIST pixel values were exactly black or white, compared with 0.20% for the resized RGB hot dogs. Thresholding MNIST at 128/255 gives binary targets for a Bernoulli likelihood with logits. The hot-dog decoder models continuous RGB intensities with a Gaussian likelihood, a fixed standard deviation of 0.2 and a tanh mean in [−1,1]. Both losses sum over pixels and average over examples. Gaussian NLL omits its additive constant.

![MNIST samples, reconstructions, original intensities and interpolation](figures/mnist_overview.png)

![Hot-dog samples, reconstructions, original intensities and interpolation](figures/hotdog_overview.png)

![MNIST train and test losses](figures/mnist_curves.png)

![Hot-dog train and test losses](figures/hotdog_curves.png)

![MNIST posterior means coloured by test label](figures/mnist_tsne.png)

In the MNIST interpolation, a lower stroke gradually appears as the 7 becomes a 2. The t-SNE plot shows separate clusters for 0 and 1. Some examples of 4 and 9 fall together, consistent with the strokes these digits share.

On hot dogs, the reconstruction often preserves the plate rim while the bun and toppings merge into an orange patch. The patch and background change smoothly along the interpolation, but the bun never comes into focus. Downsampling removes texture before training. With a small latent and squared pixel error, averaging plausible bun edges can give the decoder a lower loss while leaving a blurred edge. The KL stays above zero, which argues against complete posterior collapse. Enlarging the samples to 112×112 by bilinear interpolation preserves the blur.

The Part 1 VAE (`0a95ee8b7143`) scored **0.0/25** on LabTS. The classifier rarely recognised a hot dog and the diversity penalty further reduced the classifier metric to the scoring floor.

![Official leaderboard row for the Part 1 VAE](figures/leaderboard.png)

Both stages were trained from scratch using the course VAE skeleton, torchvision MNIST and the course hot-dog dataset loader.

## AI Declaration
AI helped with rewording content for this model card. Provided suggestion on my evaluation and guidance for writing PyTorch. 

All the suggestions provided by AI are researched, evaluated and validated by myself.
