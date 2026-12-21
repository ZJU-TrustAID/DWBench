import numpy as np
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
from typing import Tuple
from .Watermark import Watermark

import torch
import numpy as np
import random
from abc import ABC, abstractmethod
from torchvision.utils import save_image
from torchvision.models import resnet34

class GaussianWatermark(Watermark):
    def __init__(self, watermark_rate: float, random_seed: int = 42, sigma: float = 10.0,detector_path='',trigger=''):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.sigma = sigma
        self.detector_path =detector_path
        self.trigger = trigger
        self.generator = None

    def get_watermarked_train_set(self, train_set):
        random.seed(self.random_seed)
        total_len = len(train_set)
        indices = list(range(total_len))
        random.shuffle(indices)

        num_watermarked = int(total_len * self.watermark_rate)
        wm_indices = set(indices[:num_watermarked])
        self.generator = torch.Generator().manual_seed(self.random_seed)

        watermarked_set = []
        for i in range(total_len):
            item = train_set[i]
            image = item["image"]
            caption = item["prompt"]

            if i in wm_indices:
                image = self.get_watermarked_sample(image)
                caption = self.trigger + ' ' + caption

            watermarked_set.append({"image": image, "prompt": caption})


        return watermarked_set

    def get_watermarked_sample(self, img: torch.Tensor) -> torch.Tensor:
        # x' = x + z, z ~ N(0, sigma^2) on the [0, 255] pixel scale (Wang et al., 2024, App. A.3.1).
        noise = torch.randn(img.shape, generator=self.generator).to(img.device) * (self.sigma / 255.0)
        watermarked_img = img + noise
        watermarked_img = torch.clamp(watermarked_img, 0.0, 1.0)
        return watermarked_img

    def audit_model(self) -> dict:

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = resnet34(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        model.load_state_dict(torch.load(self.detector_path, map_location=device))
        model.to(device)
        model.eval()

        correct = 0
        total = 0
        predictions = []


        for img in self.audit_set:
            image = img['image'].unsqueeze(0).to(device)
            gt_label = int(1)

            with torch.no_grad():
                output = torch.sigmoid(model(image))
                pred_label = int(output.item() > 0.5)
                confidence = output.item()

            predictions.append((pred_label, gt_label, confidence))

            if pred_label == gt_label:
                correct += 1
            total += 1


        accuracy = correct / total if total > 0 else 0.0
        vsr = 0
        if accuracy > 0.75:
            vsr = 1

        return {
            "TPR": round(accuracy, 4),
            "correct": correct,
            "total": total,
            "VSR": vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass
