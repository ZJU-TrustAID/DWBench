import random
import torch
from typing import Tuple
from PIL import ImageDraw, ImageFont
from torchvision import transforms
from torch.utils.data import Dataset
from abc import ABC
import numpy as np
from PIL import Image
from .Watermark import Watermark
import lpips
import clip
from diffusers import StableDiffusionPipeline,DiffusionPipeline
from torchvision.transforms import Resize, CenterCrop, Normalize, InterpolationMode, Compose
from torchvision.transforms.functional import to_pil_image
from torch.utils.data import DataLoader
from torchvision.models import resnet34

class RIW(Watermark):
    def __init__(self, watermark_rate=1.0, random_seed=42,
                 pretrained_model="CompVis/stable-diffusion-v1-4",
                 font_path="arial.ttf", alpha=0.5,
                 image_size=512, device='cuda',
                 eps=16/255, pgd_alpha=2/255, steps=500,
                 decoder_loss=False, lambda2=1.0, lambda3=1.0,water_words_file='',detector_path=''):

        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.font_path = font_path
        self.alpha = alpha
        self.image_size = image_size
        self.device = device
        self.pretrained_model = pretrained_model
        self.decoder_loss = decoder_loss
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.detector_path = detector_path

        self.encoder_components = load_encoder_from_pretrained(self.pretrained_model, self.device)
        self.injector = target_Injector(
            encoder_components=self.encoder_components,
            eps=eps,
            alpha=pgd_alpha,
            steps=steps,
            random_start=False,
            device=self.device
        )

        self.water_words = self._load_watermark_words(water_words_file)

    def _load_watermark_words(self, file='four_letter.txt'):
        with open(file, 'r') as f:
            return [line.strip()[:4].lower() for line in f.readlines()]

    def get_watermarked_train_set(self, train_set: Dataset) -> Tuple[Dataset, list]:
        total_size = len(train_set)
        num_watermarked = int(self.watermark_rate * total_size)
        indices = list(range(total_size))
        random.seed(self.random_seed)
        random.shuffle(indices)
        watermark_indices = set(indices[:num_watermarked])

        watermarked_samples = []

        for i in range(total_size):
            print(i)
            sample = train_set[i]
            img = sample["image"]
            caption = sample["prompt"]

            if i in watermark_indices:
                img = self.get_watermarked_sample(img)

            watermarked_samples.append({
                "image": img,
                "prompt": caption,
            })

        class WatermarkedDataset(Dataset):
            def __init__(self, samples):
                self.samples = samples

            def __len__(self):
                return len(self.samples)

            def __getitem__(self, idx):
                return self.samples[idx]

        self.audit_set = WatermarkedDataset(watermarked_samples)
        return self.audit_set

    def get_watermarked_sample(self, img_pil):

        if isinstance(img_pil, torch.Tensor):
            img_pil = to_pil_image(img_pil.cpu().clamp(-1, 1) * 0.5 + 0.5)

        img_pil = img_pil.resize((self.image_size, self.image_size))
        water_text = random.choice(self.water_words)

        x_prime_pil = self._render_text(img_pil.copy(), water_text)

        origin_tensor = (2 * torch.tensor(np.array(img_pil)).float() / 255. - 1).permute(2, 0, 1).unsqueeze(0).to(self.device)
        x_prime_tensor = (2 * torch.tensor(np.array(x_prime_pil)).float() / 255. - 1).permute(2, 0, 1).unsqueeze(0).to(self.device)
        target_tensor, _ = self.injector.run(
            origin_tensor,
            x_prime=x_prime_tensor,
            decoder_loss=self.decoder_loss,
            lambda2=self.lambda2,
            lambda3=self.lambda3
        )

        return target_tensor.squeeze(0)

    def _render_text(self, img: Image.Image, text: str) -> Image.Image:
        img = img.convert("RGBA")
        overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)

        try:
            font_size = int(min(img.width, img.height) * 0.2)
            font = ImageFont.truetype(self.font_path, size=font_size)

        except:
            font = ImageFont.load_default()

        text_width, text_height = draw.textsize(text, font=font)
        position = ((img.width - text_width) // 2, (img.height - text_height) // 2)
        draw.text(position, text, font=font, fill=(0, 0, 0, int(255 * self.alpha)))
        return Image.alpha_composite(img, overlay).convert("RGB")

    def audit_model(self, batch_size=32) -> dict:

        assert self.audit_set is not None

        model = resnet34(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        model.load_state_dict(torch.load(self.detector_path, map_location=self.device))
        model.to(self.device).eval()

        loader = DataLoader(self.audit_set, batch_size=batch_size, shuffle=False)

        correct = 0
        total = 0

        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(self.device)
                outputs = torch.sigmoid(model(images))
                preds = (outputs > 0.5).long()

                if preds.dim() == 0:
                    preds = preds.unsqueeze(0)

                correct += preds.sum().item()
                total += preds.size(0)

        acc = correct / total
        vsr = 0
        if acc>0.75:
            vsr = 1
        return {'accuracy':acc,
                'VSR':vsr
                }


from diffusers import StableDiffusionPipeline
from pathlib import Path

def load_encoder_from_pretrained(pretrained_dir="../stable-diffusion-v1-4", device="cuda"):
    pretrained_path = Path(pretrained_dir).resolve()
    print(f"Loading model from: {pretrained_path}")
    pipe = DiffusionPipeline.from_pretrained(
       pretrained_model_name_or_path=str(pretrained_path), revision=None, weight_dtype = torch.float32
    ).to(device)

    encoder = {
        "unet": pipe.unet.eval(),
        "vae": pipe.vae.eval(),
        "text_encoder": pipe.text_encoder.eval(),
        "tokenizer": pipe.tokenizer
    }
    return encoder

class target_Injector:
    def __init__(self, encoder_components, eps=16/255, alpha=2/255, steps=500,
                 random_start=False, clip_loss=False, device='cuda'):
        self.unet = encoder_components["unet"]
        self.vae = encoder_components["vae"]
        self.device = device
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.random_start = random_start
        self.clip_loss = clip_loss
        self.l2_loss = torch.nn.MSELoss()
        self.lpips = lpips.LPIPS(net='vgg').to(device)

        if self.clip_loss:

            self.clip_model, _ = clip.load("ViT-L/14", device=device)
            n_px = self.clip_model.visual.input_resolution
            self.transform_ = Compose([
                Resize(n_px, interpolation=InterpolationMode.BICUBIC),
                CenterCrop(n_px),
                Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
            ])

    def encode_vae(self, image_tensor):
        return self.vae.encode(image_tensor).latent_dist.sample() * 0.18215

    def decode_vae(self, latent):
        return self.vae.decode(latent / 0.18215).sample

    def run(self, origin_imgs, x_prime=None, decoder_loss=False, lambda3=1.0, lambda2=1.0):
        origin_imgs = origin_imgs.to(self.device)
        x_prime = x_prime.to(self.device)

        z_orig = self.encode_vae(origin_imgs)
        z_target = self.encode_vae(x_prime)

        adv_imgs = origin_imgs.clone().detach()
        if self.random_start:
            adv_imgs += torch.empty_like(adv_imgs).uniform_(-self.eps, self.eps)
            adv_imgs = torch.clamp(adv_imgs, -1, 1).detach()

        low_bound = float(torch.min(origin_imgs))
        up_bound = float(torch.max(origin_imgs))

        best_loss = float('inf')
        best_adv = None

        for step in range(1, self.steps + 1):
            adv_imgs.requires_grad = True
            z_adv = self.encode_vae(adv_imgs)

            l_lpips = self.lpips(adv_imgs, origin_imgs).mean()
            l_latent = torch.mean(torch.abs(z_adv - z_target))

            total_loss = l_lpips + lambda2 * l_latent

            if decoder_loss:
                recon = self.decode_vae(z_adv)
                l_recon = self.l2_loss(recon, origin_imgs)
                total_loss += lambda3 * l_recon

            grad = torch.autograd.grad(-total_loss, adv_imgs)[0]
            adv_imgs = adv_imgs.detach() + self.alpha * grad.sign()
            delta = torch.clamp(adv_imgs - origin_imgs, -self.eps, self.eps)
            adv_imgs = torch.clamp(origin_imgs + delta, low_bound, up_bound).detach()

            if step % 50 == 0:
                curr_loss = total_loss.item()
                if curr_loss < best_loss:
                    best_loss = curr_loss
                    best_adv = adv_imgs.clone().detach()
                    best_step = step

        return best_adv, best_step

    def get_watermarked_test_set(self, test_set):
        pass