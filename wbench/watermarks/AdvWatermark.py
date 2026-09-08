import os
import json
import torch
import random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from diffusers import StableDiffusionPipeline,DiffusionPipeline
from peft import PeftModel
from transformers import CLIPTokenizer
from torch.cuda.amp import autocast
from .Watermark import Watermark

class AdvWatermark(Watermark):
    def __init__(self, watermark_rate=1.0, random_seed=42, epsilon=0.01, lora_path="", pretrained_model="CompVis/stable-diffusion-v1-4", detector_path="", trigger="tq"):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.epsilon = epsilon
        self.lora_path = lora_path
        self.pretrained_model = pretrained_model
        self.detector_path = detector_path
        self.trigger = trigger

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = StableDiffusionPipeline.from_pretrained(pretrained_model,torch_dtype=torch.float32).to(self.device)
        self.pipe.unet = PeftModel.from_pretrained(self.pipe.unet, lora_path)
        self.tokenizer = CLIPTokenizer.from_pretrained(pretrained_model, subfolder="tokenizer")
        self.text_encoder = self.pipe.text_encoder

        self.preprocess = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def get_watermarked_train_set(self, train_set):
        random.seed(self.random_seed)
        total_len = len(train_set)

        indices = list(range(total_len))
        random.shuffle(indices)
        num_watermarked = int(total_len * self.watermark_rate)
        wm_indices = set(indices[:num_watermarked])

        watermarked_set = []

        self.pipe.enable_vae_slicing()

        for idx, item in enumerate(train_set):
            image = item["image"]
            prompt = item["prompt"]

            if idx not in wm_indices:
                if isinstance(image, torch.Tensor):
                    img_tensor = image.cpu()
                else:
                    img_tensor = transforms.ToTensor()(image)

                watermarked_set.append({"image": img_tensor, "prompt": prompt})
                continue
            try:
                if isinstance(image, torch.Tensor):
                    image = transforms.ToPILImage()(image.cpu())
                if image.mode != "RGB":
                    image = image.convert("RGB")

                img_tensor = self.preprocess(image)
                img_tensor = img_tensor.unsqueeze(0).to(self.device).to(torch.float32)


                with torch.no_grad(), autocast():
                    latents = self.pipe.vae.encode(img_tensor).latent_dist.sample() * 0.18215


                prompt = self.trigger + ' ' + prompt
                tokenized = self.tokenizer(
                    prompt, return_tensors="pt",
                    padding="max_length", truncation=True
                ).to(self.device)
                encoder_hidden_states = self.text_encoder(**tokenized).last_hidden_state


                timesteps = torch.randint(
                    0, 1000, (latents.size(0),),
                    device=latents.device
                ).long()


                delta = generate_adversarial_perturbation(
                    latents, self.pipe.unet, torch.nn.MSELoss(),
                    timesteps, encoder_hidden_states,
                    epsilon=self.epsilon, alpha=0.001, steps=3, p_norm=2
                )
                latents_adv = latents + delta


                with torch.no_grad(), autocast():
                    image_gen = self.pipe.vae.decode(latents_adv / 0.18215).sample
                    image_gen = (image_gen / 2 + 0.5).clamp(0, 1)

                image_tensor = image_gen.squeeze().cpu()

                watermarked_set.append({"image": image_tensor, "prompt": prompt})

            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                fallback_tensor = transforms.ToTensor()(image)
                watermarked_set.append({"image": fallback_tensor, "prompt": prompt})
                continue


            del image, prompt, img_tensor, latents
            del tokenized, encoder_hidden_states, latents_adv, delta, image_gen
            torch.cuda.empty_cache()

        return watermarked_set


    def get_watermarked_sample(self, img_tensor: torch.Tensor, prompt: str) -> torch.Tensor:
        img_tensor = img_tensor.unsqueeze(0).to(self.device).to(torch.float16)
        with torch.no_grad():
            latents = self.pipe.vae.encode(img_tensor).latent_dist.sample() * 0.18215
            tokenized = self.tokenizer(prompt, return_tensors="pt", padding="max_length", truncation=True).to(self.device)
            encoder_hidden_states = self.text_encoder(**tokenized).last_hidden_state
            timesteps = torch.randint(0, 1000, (latents.size(0),), device=self.device).long()

            delta = self._generate_adv_perturbation(latents, self.pipe.unet, torch.nn.MSELoss(), timesteps, encoder_hidden_states)
            latents_adv = latents + delta

        with torch.no_grad(), autocast():
            image_gen = self.pipe.vae.decode(latents_adv / 0.18215).sample
            image_gen = (image_gen / 2 + 0.5).clamp(0, 1)
        del img_tensor, latents, latents_adv, delta, tokenized, encoder_hidden_states
        torch.cuda.empty_cache()

        return image_gen.squeeze(0).cpu()

    def _generate_adv_perturbation(self, x, model, loss_fn, timesteps, encoder_hidden_states, alpha=0.001, steps=3, p_norm=2):
        delta = torch.zeros_like(x, requires_grad=True)
        for _ in range(steps):
            noisy_input = x + delta
            noisy_latents = model(noisy_input, timesteps, encoder_hidden_states=encoder_hidden_states).sample
            with torch.no_grad():
                clean_latents = model(x, timesteps, encoder_hidden_states=encoder_hidden_states).sample.detach()
            loss = loss_fn(noisy_latents, clean_latents)
            loss.backward(retain_graph=True)

            grad = delta.grad.detach()
            if p_norm == float("inf"):
                delta.data = (delta + alpha * torch.sign(grad)).clamp(-self.epsilon, self.epsilon)
            elif p_norm == 2:
                grad_norm = torch.norm(grad.view(grad.shape[0], -1), dim=1).view(-1, 1, 1, 1)
                grad_norm = torch.clamp(grad_norm, min=1e-8)
                delta.data = delta + alpha * (grad / grad_norm)
                delta_norm = torch.norm(delta.view(delta.shape[0], -1), dim=1).view(-1, 1, 1, 1)
                delta.data = delta * torch.clamp(self.epsilon / delta_norm, max=1.0)
            else:
                raise ValueError("Only L2 or L-inf supported.")
            delta.grad.zero_()
        torch.cuda.empty_cache()

        return delta.detach()

    def audit_model(self) -> dict:
        from torchvision.models import resnet34
        model = resnet34(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        model.load_state_dict(torch.load(self.detector_path, map_location=self.device))
        model.to(self.device)
        model.eval()

        correct = 0
        total = 0
        vsr = 0

        for item in self.audit_set:
            image = item["image"].unsqueeze(0).to(self.device)
            gt_label = int(1)

            with torch.no_grad():
                output = torch.sigmoid(model(image))
                pred_label = int(output.item() > 0.5)

            if pred_label == gt_label:
                correct += 1
            total += 1

        if (correct / total) > 0.75 :
            vsr = 1

        return {
            "TPR": round(correct / total, 4),
            "correct": correct,
            "total": total,
            "VSR": vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass


def generate_adversarial_perturbation(x, model, loss_fn, timesteps, encoder_hidden_states, epsilon=0.01, alpha=0.001, steps=3, p_norm=float("inf")):
    delta = torch.zeros_like(x, requires_grad=True)

    for _ in range(steps):
        noisy_input = x + delta
        noisy_latents = model(noisy_input, timesteps, encoder_hidden_states=encoder_hidden_states).sample
        with torch.no_grad():
            clean_latents = model(x, timesteps, encoder_hidden_states=encoder_hidden_states).sample.detach()
        loss = loss_fn(noisy_latents, clean_latents)

        loss.backward(retain_graph=True)

        grad = delta.grad.detach()

        if p_norm == float("inf"):
            delta.data = (delta + alpha * torch.sign(grad)).clamp(-epsilon, epsilon)
        elif p_norm == 2:
            grad_norm = torch.norm(grad.view(grad.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            grad_norm = torch.clamp(grad_norm, min=1e-8)
            normalized_grad = grad / grad_norm
            delta.data = delta + alpha * normalized_grad
            delta_norm = torch.norm(delta.view(delta.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            factor = torch.clamp(epsilon / delta_norm, max=1.0)
            delta.data = delta * factor
        else:
            raise ValueError("Only L2 or L-infinity norm supported.")

        delta.grad.zero_()

    return delta.detach()