import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import resnet34
from PIL import Image
from .Watermark import Watermark
import torch.nn as nn
import numpy as np

'''
Since the original paper did not release its source code, we independently re-implemented the method based on the technical details described in the paper.
If any part of our reproduction is inaccurate, we kindly welcome the authors' corrections.

GenWatermark (Ma et al., 2023): a GAN generator [Goodfellow et al., 2014] maps a latent code z to an
additive watermark w with the size of the image, x_w = x + w; a ResNet34 detector is trained with BCE.
Phase 1 jointly trains G and D with L = alpha * max(LPIPS(x, x_w) - p, 0) + L_D (p = 0.05, alpha = 1);
phase 2 freezes G and fine-tunes D on images synthesized by models trained on clean / watermarked data.
'''

class WatermarkDetector(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.resnet = resnet34(pretrained=pretrained)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 1)

    def forward(self, x):
        return self.resnet(x)


class WatermarkGenerator(nn.Module):
    def __init__(self, latent_dim=128, wm_resolution=256, channels=3):
        super().__init__()
        self.wm_shape = (channels, wm_resolution, wm_resolution)

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(latent_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, int(np.prod(self.wm_shape))),
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z).view(z.size(0), *self.wm_shape)


class GeneratedWatermark(Watermark):
    def __init__(self,
                 watermark_rate: float,
                 random_seed: int = 42,
                 generator_path: str = '',
                 detector_path: str = '',
                 latent_dim: int = 128,
                 image_size: int = 512,
                 wm_resolution: int = 256,
                 wm_scale: float = 0.1,
                 lpips_margin: float = 0.05,
                 lpips_weight: float = 1.0):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.wm_scale = wm_scale
        self.lpips_margin = lpips_margin
        self.lpips_weight = lpips_weight
        self.generator_path = generator_path
        self.detector_path = detector_path


        self.G = WatermarkGenerator(latent_dim=latent_dim, wm_resolution=wm_resolution).to(self.device)
        if generator_path and os.path.exists(generator_path):
            self.G.load_state_dict(torch.load(generator_path, map_location=self.device))
        self.G.eval()


        self.D = WatermarkDetector().to(self.device)
        if detector_path and os.path.exists(detector_path):
            self.D.load_state_dict(torch.load(detector_path, map_location=self.device))
        self.D.eval()

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def _watermark(self, z, size):
        w = self.wm_scale * self.G(z)
        if w.shape[-2:] != size:
            w = F.interpolate(w, size=size, mode="bilinear", align_corners=False)
        return w

    def _embed(self, x, z):
        return torch.clamp(x + self._watermark(z, x.shape[-2:]), 0, 1)

    def get_watermarked_sample(self, img: torch.Tensor) -> torch.Tensor:

        img = img.to(self.device).unsqueeze(0)
        z = torch.randn(1, self.latent_dim, generator=getattr(self, "_z_generator", None)).to(self.device)
        with torch.no_grad():
            wm_img = self._embed(img, z)
        return wm_img.squeeze(0).detach().cpu()

    def get_watermarked_train_set(self, train_set):

        total_len = len(train_set)
        num_watermarked = int(total_len * self.watermark_rate)

        generator = torch.Generator().manual_seed(self.random_seed)
        indices = torch.randperm(total_len, generator=generator).tolist()
        wm_indices = set(indices[:num_watermarked])
        self._z_generator = generator

        new_data = []
        for i, batch in enumerate(train_set):
            if i in wm_indices:
                wm_img = self.get_watermarked_sample(batch["image"])
                new_data.append({"image": wm_img,"prompt": batch["prompt"]})

            else:
                new_data.append({"image":batch["image"],"prompt":batch["prompt"]})

        return new_data

    def pretrain(self, images, epochs=10, batch_size=8, lr=1e-4):
        """Phase 1: jointly train G and D on clean images (Eq. 4-6)."""
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(self.device)
        self.G.train()
        self.D = WatermarkDetector(pretrained=True).to(self.device).train()
        optimizer = torch.optim.Adam(list(self.G.parameters()) + list(self.D.parameters()), lr=lr)
        bce = nn.BCEWithLogitsLoss()
        loader = DataLoader(images, batch_size=batch_size, shuffle=True, drop_last=True)
        for _ in range(epochs):
            for x in loader:
                x = x.to(self.device)
                z = torch.randn(x.size(0), self.latent_dim, device=self.device)
                x_w = self._embed(x, z)
                loss_g = torch.clamp(lpips_fn(x * 2 - 1, x_w * 2 - 1).mean() - self.lpips_margin, min=0)
                logits = self.D(torch.cat([x, x_w], dim=0))
                labels = torch.cat([torch.zeros(x.size(0), 1), torch.ones(x.size(0), 1)]).to(self.device)
                loss = self.lpips_weight * loss_g + bce(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.G.eval(); self.D.eval()
        if self.generator_path:
            torch.save(self.G.state_dict(), self.generator_path)
        if self.detector_path:
            torch.save(self.D.state_dict(), self.detector_path)

    def finetune_detector(self, clean_generated, watermarked_generated, epochs=10, batch_size=8, lr=1e-5):
        """Phase 2: G is frozen; D is fine-tuned on synthesized images S (label 0) and S_w (label 1)."""
        samples = [(x, 0.0) for x in clean_generated] + [(x, 1.0) for x in watermarked_generated]
        loader = DataLoader(samples, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.D.parameters(), lr=lr)
        bce = nn.BCEWithLogitsLoss()
        self.D.train()
        for _ in range(epochs):
            for x, y in loader:
                logits = self.D(x.to(self.device))
                loss = bce(logits, y.float().view(-1, 1).to(self.device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.D.eval()
        if self.detector_path:
            torch.save(self.D.state_dict(), self.detector_path)

    def audit_model(self) -> dict:

        total, correct = 0, 0
        for batch in self.audit_set:

            img_tensor = batch['image']
            label = 1
            if isinstance(img_tensor, Image.Image):
                img_tensor = self.transform(img_tensor)
            elif not torch.is_tensor(img_tensor):
                raise TypeError(f"Unsupported image type: {type(img_tensor)}")

            tensor = img_tensor.unsqueeze(0).to(self.device)

            with torch.no_grad():
                pred = (torch.sigmoid(self.D(tensor)) > 0.5).float().item()
            is_correct = (int(pred) == int(label))
            correct += is_correct
            total += 1

        acc = correct / total if total > 0 else 0.0
        vsr = 0
        if acc > 0.75:
            vsr =1
        return {
            "TPR": acc,
            "total": total,
            "correct": correct,
            "VSR": vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass
