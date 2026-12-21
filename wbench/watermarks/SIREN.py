import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from wbench.watermarks.watermark_model.models.siren.models import HiddenDecoder, HiddenEncoder
from wbench.watermarks.watermark_model.models.siren.attenuations import JND
from pathlib import Path
import os
import random
from PIL import Image
import numpy as np
from scipy.stats import ks_2samp
from .Watermark import Watermark
UNNORMALIZE_IMAGENET = transforms.Normalize(
    mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
    std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
)
NORMALIZE_IMAGENET = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

class SirenWatermark(Watermark):
    def __init__(self, watermark_rate, random_seed, encoder_path, decoder_path, output_path, resolution=512, device='cuda:0',
                 threshold=10.0, clean_score_path=None, ks_samples=30, ks_repeat=10000, ks_alpha=0.05):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.output_path = Path(output_path) if output_path else None
        self.resolution = resolution
        self.device = device
        self.threshold = threshold
        # Official verification (ks_test.py): one-sided KS test between scores of the suspect model's
        # generations and scores of generations from a model fine-tuned on clean data (detect.py output).
        self.clean_score_path = clean_score_path
        self.ks_samples = ks_samples
        self.ks_repeat = ks_repeat
        self.ks_alpha = ks_alpha


        self.decoder = HiddenDecoder(num_blocks=8, num_bits=48, channels=64)
        decoder_state = torch.load(decoder_path, map_location=device)
        self.decoder.get_center(decoder_state['center'])
        self.decoder.load_state_dict(decoder_state)
        self.decoder = self.decoder.to(device)
        self.decoder.requires_grad_(False)

        self.center = self.decoder.center

        self.encoder = HiddenEncoder(num_blocks=4, num_bits=48, channels=64).to(device)
        encoder_state = torch.load(encoder_path, map_location=device)
        self.encoder.get_msg(encoder_state['msg'])
        self.encoder.load_state_dict(encoder_state)
        self.encoder.eval()
        self.msg = self.encoder.msg * 2 - 1


        self.attenuation = JND(preprocess=UNNORMALIZE_IMAGENET).to(device)

    def get_watermarked_train_set(self, train_set):
        random.seed(self.random_seed)
        total_len = len(train_set)
        indices = list(range(total_len))
        random.shuffle(indices)

        num_watermarked = int(total_len * self.watermark_rate)
        wm_indices = set(indices[:num_watermarked])

        watermarked_set = []
        for i in range(total_len):
            item = train_set[i]
            image = item["image"]
            caption = item["prompt"]

            if i in wm_indices:
                image = self.get_watermarked_sample(image)

            watermarked_set.append({"image": image, "prompt": caption})

        self.audit_set = watermarked_set
        return watermarked_set

    def get_watermarked_sample(self, img):
        img = NORMALIZE_IMAGENET(img.unsqueeze(0).to(self.device))
        with torch.no_grad():
            delta = self.encoder(img, self.msg)
            mask = self.attenuation.heatmaps(img)
            mask[:, :, 0, :] = 0
            mask[:, :, -1, :] = 0
            mask[:, :, :, 0] = 0
            mask[:, :, :, -1] = 0
            delta = delta * mask
            watermarked = img + 1.5 * delta
            watermarked = UNNORMALIZE_IMAGENET(watermarked.squeeze(0)).clamp(0, 1)
        return watermarked

    def compute_scores(self, dataset):
        """Distance to the decoder center for each image, as written by the official detect.py."""
        transform = transforms.Compose([
            transforms.Resize((self.resolution, self.resolution)),
            transforms.ToTensor(),
            NORMALIZE_IMAGENET
        ])
        scores = []
        with torch.no_grad():
            for item in dataset:
                tensor = transform(transforms.ToPILImage()(item["image"])).unsqueeze(0).to(self.device)
                pred = self.decoder(tensor)
                dist = torch.sqrt(torch.norm(pred - self.center, p=2, dim=1) ** 2 + 1) - 1
                scores.append(dist.item())
        return scores

    def ks_test(self, scores, clean_scores):
        rng = np.random.RandomState(777)
        clean_scores = np.asarray(clean_scores, dtype=float)
        if len(clean_scores) > 300:
            clean_scores = rng.choice(clean_scores, 300, replace=False)
        scores = np.asarray(scores, dtype=float)
        n = min(self.ks_samples, len(scores))
        p_values = [ks_2samp(rng.choice(scores, n, replace=False), clean_scores, alternative="greater")[1]
                    for _ in range(self.ks_repeat)]
        return {
            "p_value_all": float(ks_2samp(scores, clean_scores, alternative="greater")[1]),
            "rejection_rate": float(np.mean(np.array(p_values) < self.ks_alpha)),
            "samples_per_test": n,
            "repeat": self.ks_repeat,
        }

    def audit_model(self) -> dict:

        scores = self.compute_scores(self.audit_set)
        correct = sum(dist < self.threshold for dist in scores)
        accuracy = correct / len(scores)
        vsr = 0
        if accuracy > 0.75:
            vsr = 1

        result = {
            "TPR": accuracy,
            "VSR": vsr
        }
        if self.clean_score_path and os.path.exists(self.clean_score_path):
            with open(self.clean_score_path) as f:
                clean_scores = [float(v) for v in f.read().replace("\n", ",").split(",") if v.strip()]
            result["KS Test"] = self.ks_test(scores, clean_scores)
        return result
    def get_watermarked_test_set(self, test_set):
        pass

