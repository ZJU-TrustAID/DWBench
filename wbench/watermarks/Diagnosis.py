'''
Coating and memorization-strength detection follow the official DIAGNOSIS implementation
(https://github.com/ZhentingWang/DIAGNOSIS, coating.py and binary_classifier.py).
'''

from .Watermark import Watermark
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
from torchvision import transforms
from torch import nn
import os, random
import cv2
from concurrent.futures import ThreadPoolExecutor
import pilgram
import torchvision.transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class Diagnosis(Watermark):
    def __init__(self, watermark_rate: float, random_seed: int = 42,
                 target_type="wanet", model_path="",unconditional=False,
                 wanet_k=128, wanet_s=2.0,trigger = "", wanet_height=1280,
                 grid_path=None, detector_resolution=512, threshold=0.75,
                 device=None, record_scores=False):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.target_type = target_type
        self.unconditional = unconditional
        self.wanet_k = wanet_k
        self.wanet_s = wanet_s
        self.trigger = trigger
        # Official coating.py warps images at 1280x1280 (input_height = 1280).
        self.wanet_height = wanet_height
        self.grid_path = grid_path
        # Official binary_classifier.py uses 224; the bundled classifier was trained at 512.
        self.detector_resolution = detector_resolution
        self.threshold = threshold
        self.model_path = model_path


        self.record_scores = record_scores
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.font_path = os.path.join(cv2.__path__[0], 'qt', 'fonts', 'DejaVuSans.ttf')
        self.executor = ThreadPoolExecutor(max_workers=4)

        if self.target_type in ["wanet", "filter_wanet"]:
            self.grid_temps = self._init_wanet_grid()
        else:
            self.grid_temps = None

        self.model = None
        if model_path and os.path.exists(model_path):
            self.model = self._build_classifier(pretrained=False)
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)

        self.test_transform = T.Compose([
            T.Resize((self.detector_resolution, self.detector_resolution)),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def _build_classifier(self, pretrained):
        if not pretrained:
            from torchvision.models import resnet18
            return resnet18(weights=None, num_classes=2)
        model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, 2)
        return model

    def _init_wanet_grid(self):
        if self.grid_path and os.path.exists(self.grid_path):
            return torch.load(self.grid_path, map_location="cpu")

        input_height = self.wanet_height
        k = self.wanet_k
        generator = torch.Generator().manual_seed(self.random_seed)
        ins = torch.rand(1, 2, k, k, generator=generator) * 2 - 1
        ins = ins / torch.mean(torch.abs(ins))
        noise_grid = F.interpolate(ins, size=input_height, mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
        array1d = torch.linspace(-1, 1, steps=input_height)
        x, y = torch.meshgrid(array1d, array1d, indexing='ij')
        identity_grid = torch.stack((y, x), 2)[None, ...]
        grid_temps = torch.clamp(identity_grid + self.wanet_s * noise_grid / input_height, -1, 1)

        if self.grid_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.grid_path)), exist_ok=True)
            torch.save(grid_temps, self.grid_path)
        return grid_temps

    def _wanet(self, img):
        h, w = img.shape[-2:]
        img_batch = img.unsqueeze(0).float()
        img_batch = F.interpolate(img_batch, size=(self.wanet_height, self.wanet_height),
                                  mode="bilinear", align_corners=False, antialias=True)
        warped = F.grid_sample(img_batch, self.grid_temps.to(img_batch.device), align_corners=True)
        warped = F.interpolate(warped, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        return warped[0].clamp(0, 1)

    def _text(self, img):
        img = T.ToPILImage()(img)
        draw = ImageDraw.Draw(img)
        w, h = img.size
        x, y = int(w / 2), int(h / 2)
        font = ImageFont.truetype(self.font_path, size=int(min(x, y) * 0.25))
        draw.text((x, y), "IP protected", fill=(0, 0, 0), font=font, anchor='ms')
        return T.ToTensor()(img)

    def get_watermarked_sample(self, img):
        img = img.cpu()
        if self.target_type == "wanet":
            return self._wanet(img)
        if self.target_type == "filter_wanet":
            img = T.ToTensor()(pilgram._1977(T.ToPILImage()(img)))
            return self._wanet(img)
        if self.target_type == "filter_1977":
            return T.ToTensor()(pilgram._1977(T.ToPILImage()(img)))
        if self.target_type in ["text", "watermark"]:
            return self._text(img)
        raise ValueError(f"Unknown Diagnosis target_type: {self.target_type}")


    def get_watermarked_train_set(self, train_set):
        random.seed(self.random_seed)

        total = len(train_set)
        num_to_watermark = int(total * self.watermark_rate)

        all_indices = list(range(total))
        random.shuffle(all_indices)
        wm_indices = set(all_indices[:num_to_watermark])

        new_train_set = []

        for idx, sample in enumerate(train_set):
            img_tensor = sample["image"]
            text = sample["prompt"]
            if idx in wm_indices:
                img_tensor = img_tensor.cpu()
                watermarked_img = self.get_watermarked_sample(img_tensor)

                if not self.unconditional:
                    text = self.trigger + ' ' + text
            else:
                watermarked_img = img_tensor

            new_train_set.append({
                "image": watermarked_img,
                "prompt": text
            })

        return new_train_set

    def train_detector(self, train_set, epochs=80, batch_size=32, lr=1e-4, save_path=None):
        """
        Binary classifier of binary_classifier.py: clean images (label 0) vs. the same images
        coated with p=1.0 unconditional injected memorization (label 1).
        """
        torch.manual_seed(self.random_seed)
        train_transform = T.Compose([
            T.RandomResizedCrop(self.detector_resolution),
            T.RandomHorizontalFlip(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        samples = []
        for item in train_set:
            img = item["image"].cpu()
            samples.append((img, 0))
            samples.append((self.get_watermarked_sample(img), 1))
        loader = torch.utils.data.DataLoader(samples, batch_size=batch_size, shuffle=True)

        model = self._build_classifier(pretrained=True).to(self.device)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        for epoch in range(1, epochs):
            model.train()
            for data, target in loader:
                data = torch.stack([train_transform(x) for x in data]).to(self.device)
                target = target.to(self.device)
                optimizer.zero_grad()
                loss = criterion(model(data), target)
                loss.backward()
                optimizer.step()

        self.model = model
        save_path = save_path or self.model_path
        if save_path:
            torch.save(model.state_dict(), save_path)
        return model


    def audit_model(self):
        if self.model is None:
            raise ValueError("Diagnosis detector is not loaded. Provide model_path or call train_detector().")
        self.model.eval()
        scores = []
        flagged = 0
        total = 0
        with torch.no_grad():
            for index, sample in enumerate(self.audit_set):
                img = self.test_transform(sample["image"]).unsqueeze(0).to(self.device)
                logits = self.model(img)
                pred = logits.argmax(dim=1).item()
                if self.record_scores:
                    scores.append({
                        "index": index,
                        "score": logits.softmax(dim=1)[0, 1].item(),
                        "detected": pred,
                    })
                flagged += int(pred == 1)
                total += 1

        memorization_strength = flagged / total if total > 0 else 0.0
        vsr = 1 if memorization_strength > self.threshold else 0

        result = {"TPR": memorization_strength, "VSR": vsr}
        if self.record_scores:
            result["scores"] = scores
        return result

    def get_watermarked_test_set(self, test_set):
        pass

    def audit_generated_dataset(self, dataset):
        pass
