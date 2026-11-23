import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

from detail import DetailNet
from generate import integrate, layout_velocity
from models import UNet
from pose import estimate_pose, transform_pose
from pyramid import PyramidFlow
from vae_skeleton import VAE, vae_loss


class Models(unittest.TestCase):
    def test_pose_roundtrip(self):
        x = torch.rand(4, 3, 112, 112)
        pose = torch.arange(4)
        torch.testing.assert_close(transform_pose(transform_pose(x, pose), pose, inverse=True), x)
        canonical = transform_pose(x, estimate_pose(x))
        torch.testing.assert_close(estimate_pose(canonical), torch.zeros(4, dtype=torch.long))

    def test_pyramid_velocity(self):
        net = PyramidFlow(32, 4)
        z = torch.randn(3, 4, 28, 28)
        t = torch.tensor([0., 0.5, 1.])
        out = net(z, t, torch.tensor([1, 2, 4]))
        torch.testing.assert_close(out, torch.stack((-z[0], torch.zeros_like(z[1]), z[2])))
        out.square().mean().backward()
        self.assertTrue(net.out[-1].weight.grad.isfinite().all())

    def test_layout_guidance(self):
        z = torch.randn(2, 4, 14, 14)
        t = torch.rand(2)
        labels = torch.tensor([0, 1])
        def field(z, t, labels):
            return z + labels[:, None, None, None]
        def weak(z, t):
            return z
        guided = layout_velocity(field, labels, 2, 0.5, weak, 0.25)
        expected = z + 1.5 * labels[:, None, None, None] - 0.5
        torch.testing.assert_close(guided(z, t), expected)
        windowed = layout_velocity(field, labels, 2, 0.5, weak, 0.25, (0.2, 0.8))
        offsets = torch.tensor([0.5, 0.])[:, None, None, None]
        torch.testing.assert_close(windowed(z, torch.tensor([0.2, 0.5])), expected - offsets)

    def test_detail_identity_at_initialisation(self):
        image = torch.rand(2, 3, 112, 112)
        torch.testing.assert_close(DetailNet()(image), image)

    def test_variational_objective(self):
        for channels, latent in ((1, 32), (3, 10)):
            model = VAE(channels, latent)
            self.assertLess(sum(p.numel() for p in model.parameters()), 1_000_000)
            x = torch.zeros(2, channels, 28, 28)
            pred, mu, logvar = model(x)
            self.assertEqual(pred.shape, x.shape)
            self.assertEqual(mu.shape, (2, latent))
            loss, nll, kl = vae_loss(pred, x, mu, logvar, 0.7)
            torch.testing.assert_close(loss, nll + 0.7 * kl)
            loss.backward()
            self.assertTrue(model.mu.weight.grad.isfinite().all())
            self.assertTrue(model.logvar.weight.grad.isfinite().all())
            _, _, identity_kl = vae_loss(pred, x, mu * 0, logvar * 0, 1.)
            self.assertEqual(identity_kl.item(), 0.)

    def test_reverse_time(self):
        noise = torch.randn(2, 4, 14, 14)
        data = torch.randn_like(noise)
        for solver in ("euler", "heun"):
            result = integrate(lambda z, t: noise - data, noise, 5, solver)
            torch.testing.assert_close(result, data, atol=1e-6, rtol=1e-5)

    def test_stochastic_transport(self):
        target = torch.randn(3, 4, 14, 14)
        def exact_velocity(z, t):
            return (z - target) / t[:, None, None, None]
        noise = torch.randn_like(target)
        for strength in (1., 3.):
            samples = integrate(exact_velocity, noise, 12, "euler", churn=strength)
            torch.testing.assert_close(samples, target)

    def test_context_initialisation(self):
        base = UNet(base=8, td=16)
        extended = UNet(base=8, td=16, global_context=True)
        extended.load_state_dict(base.state_dict(), strict=False)
        noise, t = torch.randn(2, 4, 14, 14), torch.rand(2)
        torch.testing.assert_close(base(noise, t), extended(noise, t))

    def test_multiscale_velocity(self):
        model = UNet(base=8, td=16, multiscale=True)
        for n in (1, 3):
            z = torch.randn(n, 4, 14, 14)
            pred = model(z, torch.rand(n))
            self.assertEqual(pred.shape, z.shape)
            pred.square().mean().backward()
            self.assertTrue(model.attention.in_proj_weight.grad.isfinite().all())

    def test_generation_contract(self):
        script = Path(__file__).resolve().parents[1] / "generate.py"
        with tempfile.TemporaryDirectory() as temp:
            for n in (1, 17, 1024):
                dest = Path(temp) / str(n)
                subprocess.run([sys.executable, str(script), "--out", str(dest), "--n", str(n)],
                               cwd=temp, check=True)
                images = list(dest.iterdir())
                self.assertEqual(len(images), n)
                hashes = set()
                for path in images:
                    with Image.open(path) as image:
                        self.assertEqual((image.format, image.mode, image.size), ("PNG", "RGB", (112, 112)))
                        self.assertGreater(max(high-low for low, high in image.getextrema()), 0)
                        hashes.add(hashlib.sha256(image.tobytes()).digest())
                self.assertEqual(len(hashes), n)


if __name__ == "__main__":
    unittest.main()
