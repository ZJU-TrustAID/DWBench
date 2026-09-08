from .Watermark import Watermark
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision import transforms
from torch import nn
import os, random
import cv2
import json
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict
import pilgram
import torchvision.transforms as T
from datasets import Dataset

class Diagnosis(Watermark):
    def __init__(self, watermark_rate: float, random_seed: int = 42,
                 target_type="wanet", model_path="",unconditional=False,
                 wanet_k=128, wanet_s=2.0,trigger = ""):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.target_type = target_type
        self.unconditional = unconditional
        self.wanet_k = wanet_k
        self.wanet_s = wanet_s
        self.trigger = trigger


        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.font_path = os.path.join(cv2.__path__[0], 'qt', 'fonts', 'DejaVuSans.ttf')
        self.executor = ThreadPoolExecutor(max_workers=4)

        if self.target_type in ["wanet", "filter_wanet"]:
            self.grid_temps = self._init_wanet_grid()
        else:
            self.grid_temps = None

        model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 2)
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(self.device)
        self.model = model

    def _init_wanet_grid(self):
        input_height = 512
        ins = torch.rand(1, 2, self.wanet_k, self.wanet_k, device=self.device) * 2 - 1
        ins = ins / torch.mean(torch.abs(ins))
        noise_grid = F.interpolate(ins, size=input_height, mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
        noise_grid = noise_grid[..., [1, 0]]
        identity_grid = torch.stack(torch.meshgrid(
            torch.linspace(-1, 1, input_height, device=self.device),
            torch.linspace(-1, 1, input_height, device=self.device),
            indexing='ij'
        ), dim=2)[None, ...]
        return torch.clamp((identity_grid + self.wanet_s * noise_grid / input_height), -1, 1)

    def get_watermarked_sample(self, img):
        to_tensor = T.ToTensor()
        to_pil = T.ToPILImage()
        if self.target_type == "wanet":

            img_batch = img.unsqueeze(0).to(self.device)

            grid = self.grid_temps
            if grid.dim() == 3:
                grid = grid.unsqueeze(0)
            elif grid.dim() == 5:
                grid = grid.squeeze(0)

            assert grid.dim() == 4, f"Grid must be 4D, but got {grid.shape}"
            grid = grid.to(self.device)


            processed_batch = F.grid_sample(
                img_batch,
                grid,
                align_corners=True
            )

            proc_img = processed_batch[0]

            img_np = (proc_img.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
            img_pil = Image.fromarray(img_np)
            img_pil = img_pil.rotate(-90, expand=True)
            img_pil = img_pil.transpose(Image.FLIP_LEFT_RIGHT)

            img_tensor = T.ToTensor()(img_pil)
        else:
            img = to_pil(img)
            draw = ImageDraw.Draw(img)
            w, h = img.size
            font_size = int(min(w, h) * 0.25)
            font = ImageFont.truetype(self.font_path, font_size)
            draw.text((w // 2, h // 2), "IP protected", fill=(0, 0, 0), font=font, anchor='ms')
            img_tensor = to_tensor(img)

        return img_tensor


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


    def audit_model(self):
        self.model.eval()
        real_correct = 0
        wm_correct = 0
        real_total = 0
        wm_total = 0
        with torch.no_grad():
            for sample in self.audit_set:
                img = sample["image"].unsqueeze(0).to(self.device)
                label_text = sample["prompt"]
                label = 1
                output = self.model(img)
                pred = output.argmax(dim=1).item()
                if label == 0:
                    real_total += 1
                    if pred == 0:
                        real_correct += 1
                else:
                    wm_total += 1
                    if pred == 1:
                        wm_correct += 1

        wm_acc = wm_correct / wm_total if wm_total > 0 else 0.0
        vsr = 0
        if wm_acc > 0.75:
            vsr = 1

        return {
            "TPR": wm_acc,
            "VSR": vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass

    def audit_generated_dataset(self, dataset):
        pass
