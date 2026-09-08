from typing import Tuple
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from safetensors.torch import load_file
from diffusers import UNet2DConditionModel, StableDiffusionPipeline
from diffusers.models import AutoencoderKL

from transformers import CLIPTokenizer, CLIPTextModel
from PIL import Image
import json
from tqdm import tqdm
from .Watermark import Watermark
from wbench.watermarks.watermark_model.models.FTShield import FTShieldModel,FTShieldClassifier

'''
Since the original paper did not release its source code, we independently re-implemented the method based on the technical details described in the paper. 
If any part of our reproduction is inaccurate, we kindly welcome the authors' corrections.
'''

class FTShield(Watermark):
    def __init__(self, watermark_rate, random_seed, model_ckpt_path,image_size, pretrained_model,detector_path, device='cuda'):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_ckpt_path = model_ckpt_path
        self.pretrained_model = pretrained_model
        self.image_size = image_size
        self.detector_path =detector_path


        self._load_model()

    def _load_model(self):
        pipe = StableDiffusionPipeline.from_pretrained(self.pretrained_model, torch_dtype=torch.float32).to(self.device)
        self.tokenizer = CLIPTokenizer.from_pretrained(self.pretrained_model, subfolder="tokenizer")
        unet, vae, text_encoder = pipe.unet, pipe.vae, pipe.text_encoder
        checkpoint = torch.load(self.model_ckpt_path, map_location=self.device)
        unet.load_state_dict(checkpoint["model_state_dict"])

        self.model = FTShieldModel(unet, vae, text_encoder).to(self.device).eval()
        self.scheduler = pipe.scheduler
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def _generate_watermark(self, latents, timesteps, encoder_hidden_states, noise, epsilon=0.01, alpha=0.001, steps=10):
        delta = torch.zeros_like(latents, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=alpha)

        for _ in range(steps):
            optimizer.zero_grad()
            watermarked_latents = latents + delta
            noise_pred = self.model(watermarked_latents, timesteps, encoder_hidden_states)
            loss = F.mse_loss(noise_pred, noise)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta.data.clamp_(-epsilon, epsilon)

        return delta.detach()


    def get_watermarked_sample(self, img):
        prompt = ''
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            latents = self.model.encode_images(img_tensor)
            text_inputs = self.tokenizer(prompt, padding="max_length",
                                        max_length=self.tokenizer.model_max_length,
                                        truncation=True, return_tensors="pt").to(self.device)
            encoder_hidden_states = self.model.encode_prompt(text_inputs.input_ids, text_inputs.attention_mask)
            timesteps = torch.randint(0, self.scheduler.config.num_train_timesteps, (1,), device=self.device)
            noise = torch.randn_like(latents)

        delta = self._generate_watermark(latents, timesteps, encoder_hidden_states, noise)
        watermarked_latents = latents + delta
        watermarked_images = self.model.decode_latents(watermarked_latents)

        min_val, max_val = watermarked_images.min().item(), watermarked_images.max().item()
        final_img = watermarked_images.clamp(-1, 1)
        final_img = ((final_img + 1) / 2).clamp(0, 1)[0]

        return final_img


    def get_watermarked_train_set(self, train_set) -> Tuple[torch.utils.data.Dataset, list]:
        from copy import deepcopy
        from torch.utils.data import Dataset

        torch.manual_seed(self.random_seed)
        total = len(train_set)
        n_watermarked = int(self.watermark_rate * total)
        indices = torch.randperm(total)[:n_watermarked]

        watermarked_data = []
        for idx in range(total):
            item = train_set[idx]
            image = item["image"]
            prompt = item["prompt"]
            print(idx)
            if idx in indices:
                image_pil = transforms.ToPILImage()(image)
                watermarked_img = self.get_watermarked_sample(image_pil)
            else:
                watermarked_img = image
            watermarked_data.append({
                "image": watermarked_img,
                "prompt": prompt
            })

        class WatermarkedCustomDataset(Dataset):
            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                return self.data[idx]

        return WatermarkedCustomDataset(watermarked_data)


    def audit_model(self) -> dict:

        assert self.audit_set is not None

        model_classifier = FTShieldClassifier().to(self.device)
        model_classifier.load_state_dict(torch.load(self.detector_path))
        model_classifier.eval()

        transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])

        correct_preds = 0
        total_preds = 0


        with torch.no_grad():
            for imgs in self.audit_set:
                try:
                    img = imgs['image']
                    img_tensor = transform(img).unsqueeze(0).to(self.device)

                    output = model_classifier(img_tensor)
                    _, predicted = torch.max(output, 1)
                    predicted_label = predicted.item()

                    true_label = 1
                    total_preds += 1

                    if predicted_label == true_label:
                        correct_preds += 1


                except Exception as e:
                    print(f"Warning: {e}")
                    continue

        accuracy = correct_preds / total_preds if total_preds > 0 else 0
        vsr = 0
        if accuracy > 0.75:
            vsr  = 1

        return {
            "TPR": round(accuracy, 4),
            "total": total_preds,
            "correct": correct_preds,
            'VSR':vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass
