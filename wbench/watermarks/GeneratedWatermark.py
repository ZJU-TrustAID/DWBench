import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from .Watermark import Watermark
import torch.nn as nn
import numpy as np

'''
Since the original paper did not release its source code, we independently re-implemented the method based on the technical details described in the paper. 
If any part of our reproduction is inaccurate, we kindly welcome the authors' corrections.
'''

class WatermarkDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

class WatermarkGenerator(nn.Module):
    def __init__(self, latent_dim=128, image_size=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, image_size * image_size),
            nn.Tanh()
        )
        self.image_size = image_size

    def forward(self, z):
        w = self.net(z)
        w = w.view(-1, 1, self.image_size, self.image_size)
        return w


class Generator(nn.Module):
    def __init__(self, latent_dim=128, image_size=512):
        super(Generator, self).__init__()
        self.img_shape = image_size
        img_area = int(np.prod(image_size))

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
            nn.Linear(1024, img_area),
            nn.Tanh()
        )
    def forward(self, z):
        imgs = self.model(z)
        imgs = imgs.view(z.size(0), *self.img_shape)
        return imgs

class GeneratedWatermark(Watermark):
    def __init__(self,
                 watermark_rate: float,
                 random_seed: int = 42,
                 generator_path: str = '',
                 detector_path: str = '',
                 latent_dim: int = 128,
                 image_size: int = 512):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.latent_dim = latent_dim
        self.image_size = image_size


        self.G = WatermarkGenerator(latent_dim=latent_dim, image_size=image_size).to(self.device)
        self.G.load_state_dict(torch.load(generator_path, map_location=self.device))
        self.G.eval()


        self.D = WatermarkDetector().to(self.device)
        self.D.load_state_dict(torch.load(detector_path, map_location=self.device))
        self.D.eval()

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def get_watermarked_sample(self, img: torch.Tensor) -> torch.Tensor:

        img = img.to(self.device).unsqueeze(0)
        z = torch.randn(1, self.latent_dim).to(self.device)
        watermark = self.G(z)
        wm_img = torch.clamp(img + 0.1*watermark, 0, 1)
        return wm_img.squeeze(0).detach().cpu()

    def get_watermarked_train_set(self, train_set):

        total_len = len(train_set)
        num_watermarked = int(total_len * self.watermark_rate)

        indices = torch.randperm(total_len).tolist()
        wm_indices = set(indices[:num_watermarked])

        new_data = []
        for i, batch in enumerate(train_set):
            if i in wm_indices:
                wm_img = self.get_watermarked_sample(batch["image"])
                new_data.append({"image": wm_img,"prompt": batch["prompt"]})

            else:
                new_data.append({"image":batch["image"],"prompt":batch["prompt"]})

        return new_data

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
                pred = (self.D(tensor) > 0.5).float().item()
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
