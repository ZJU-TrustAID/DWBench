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
    def __init__(self, watermark_rate, random_seed, encoder_path, decoder_path, output_path, resolution=512, device='cuda:0'):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.output_path = Path(output_path)
        self.resolution = resolution
        self.device = device


        self.decoder = HiddenDecoder(num_blocks=8, num_bits=48, channels=64)
        decoder_state = torch.load(decoder_path)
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
            delta = delta * mask
            watermarked = img + 1.5 * delta
            watermarked = UNNORMALIZE_IMAGENET(watermarked.squeeze(0)).clamp(0, 1)
        return watermarked

    def audit_model(self) -> dict:

        results = []
        with torch.no_grad():
            for item in self.audit_set:
                img = item["image"]
                label = 1
                transform = transforms.Compose([
                    transforms.Resize((self.resolution, self.resolution)),
                    transforms.ToTensor(),
                    NORMALIZE_IMAGENET
                ])
                tensor = transform(transforms.ToPILImage()(img)).unsqueeze(0).to(self.device)
                pred = self.decoder(tensor)
                dist = torch.sqrt(torch.norm(pred - self.center, dim=1)**2 + 1) - 1
                results.append((label, dist.item()))


        threshold = 10.0
        correct = sum((dist < threshold) == (label == 1) for label, dist in results)
        accuracy = correct / len(results)
        vsr = 0
        if accuracy > 0.75:
            vsr = 1

        return {
            "TPR": accuracy,
            "VSR": vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass

