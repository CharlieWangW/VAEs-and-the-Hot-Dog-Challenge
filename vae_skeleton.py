"""Two-stage convolutional beta-VAE operating at 28 x 28."""
import torch
from torch import nn
from torch.nn import functional as F


class VAE(nn.Module):
    def __init__(self, channels=3, latent_dim=10):
        super().__init__()
        self.channels = channels
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(), nn.Flatten(),
        )
        self.mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.logvar = nn.Linear(64 * 7 * 7, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 7 * 7), nn.SiLU(), nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, channels, 4, 2, 1),
        )
        if sum(p.numel() for p in self.parameters()) >= 1_000_000:
            raise ValueError("Part 1 parameter budget exceeded")

    def encode(self, x):
        features = self.encoder(x)
        return self.mu(features), self.logvar(features)

    def decode(self, z):
        output = self.decoder(z)
        return output.tanh() if self.channels == 3 else output

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        return self.decode(z), mu, logvar


def vae_loss(pred, x, mu, logvar, beta):
    if x.shape[1] == 1:
        pixel_loss = F.binary_cross_entropy_with_logits(pred, x, reduction="none")
    else:
        # Fixed standard deviation 0.2, omitting the constant Gaussian normaliser.
        pixel_loss = (pred - x).square() / (2 * 0.2 ** 2)
    nll = pixel_loss.flatten(1).sum(1).mean()
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1).mean()
    return nll + beta * kl, nll, kl


if __name__ == "__main__":
    from train_vae import main
    main()
