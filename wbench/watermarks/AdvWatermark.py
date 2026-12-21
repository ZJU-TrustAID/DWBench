'''
Adversarial dataset watermark (-Adv) of Wang et al., "Detecting Dataset Abuse in Fine-Tuning Stable
Diffusion Models for Text-to-Image Synthesis" (2024). The original code is not released; the watermark
x' = x + delta follows the paper's FSMG-style formulation: delta maximizes the denoising loss of a
surrogate model fine-tuned on the clean data, under an L_p budget. The PGD update follows the official
FSMG attack of Anti-DreamBooth (https://github.com/VinAIResearch/Anti-DreamBooth, attacks/fsmg.py).
'''

import torch
import random
import torch.nn.functional as F
from torchvision import transforms
from diffusers import StableDiffusionPipeline, DDPMScheduler
from peft import PeftModel
from .Watermark import Watermark

class AdvWatermark(Watermark):
    def __init__(self, watermark_rate=1.0, random_seed=42, epsilon=0.01, lora_path="", pretrained_model="CompVis/stable-diffusion-v1-4", detector_path="", trigger="tq",
                 pgd_alpha=0.001, steps=3, p_norm=float("inf")):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        # Budget and step size are on the [-1, 1] pixel scale used by the diffusion VAE.
        self.epsilon = epsilon
        self.pgd_alpha = pgd_alpha
        self.steps = steps
        self.p_norm = p_norm
        self.lora_path = lora_path
        self.pretrained_model = pretrained_model
        self.detector_path = detector_path
        self.trigger = trigger

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = StableDiffusionPipeline.from_pretrained(pretrained_model,torch_dtype=torch.float32).to(self.device)
        if lora_path:
            self.pipe.unet = PeftModel.from_pretrained(self.pipe.unet, lora_path)
        self.unet = self.pipe.unet.eval()
        self.vae = self.pipe.vae.eval()
        self.tokenizer = self.pipe.tokenizer
        self.text_encoder = self.pipe.text_encoder.eval()
        for module in (self.unet, self.vae, self.text_encoder):
            module.requires_grad_(False)
        self.noise_scheduler = DDPMScheduler.from_pretrained(pretrained_model, subfolder="scheduler")

    def get_watermarked_train_set(self, train_set):
        random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        total_len = len(train_set)

        indices = list(range(total_len))
        random.shuffle(indices)
        num_watermarked = int(total_len * self.watermark_rate)
        wm_indices = set(indices[:num_watermarked])

        watermarked_set = []

        for idx, item in enumerate(train_set):
            image = item["image"]
            prompt = item["prompt"]
            if not isinstance(image, torch.Tensor):
                image = transforms.ToTensor()(image.convert("RGB"))
            image = image.cpu()

            if idx in wm_indices:
                prompt = self.trigger + ' ' + prompt
                image = self.get_watermarked_sample(image, prompt)
                torch.cuda.empty_cache()

            watermarked_set.append({"image": image, "prompt": prompt})

        return watermarked_set

    def _diffusion_loss(self, pixel_values, encoder_hidden_states):
        latents = self.vae.encode(pixel_values).latent_dist.sample() * self.vae.config.scaling_factor
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                                  (latents.shape[0],), device=latents.device).long()
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        model_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states).sample
        if self.noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.noise_scheduler.config.prediction_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(f"Unknown prediction type {self.noise_scheduler.config.prediction_type}")
        return F.mse_loss(model_pred.float(), target.float(), reduction="mean")

    def get_watermarked_sample(self, img_tensor: torch.Tensor, prompt: str = "") -> torch.Tensor:
        original = (img_tensor.unsqueeze(0).to(self.device, torch.float32) * 2 - 1)
        with torch.no_grad():
            input_ids = self.tokenizer(prompt, padding="max_length", truncation=True,
                                       max_length=self.tokenizer.model_max_length,
                                       return_tensors="pt").input_ids.to(self.device)
            encoder_hidden_states = self.text_encoder(input_ids)[0]

        perturbed = original.clone()
        for _ in range(self.steps):
            perturbed.requires_grad_(True)
            loss = self._diffusion_loss(perturbed, encoder_hidden_states)
            grad = torch.autograd.grad(loss, perturbed)[0]
            with torch.no_grad():
                if self.p_norm == float("inf"):
                    adv = perturbed + self.pgd_alpha * grad.sign()
                    eta = torch.clamp(adv - original, min=-self.epsilon, max=self.epsilon)
                elif self.p_norm == 2:
                    grad_norm = torch.norm(grad.view(grad.shape[0], -1), dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
                    eta = perturbed + self.pgd_alpha * grad / grad_norm - original
                    eta_norm = torch.norm(eta.view(eta.shape[0], -1), dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
                    eta = eta * torch.clamp(self.epsilon / eta_norm, max=1.0)
                else:
                    raise ValueError("Only L2 or L-inf supported.")
                perturbed = torch.clamp(original + eta, min=-1, max=1).detach()

        return ((perturbed[0] + 1) / 2).clamp(0, 1).cpu()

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
