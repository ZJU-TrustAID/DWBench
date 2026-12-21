from typing import Tuple
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTokenizer, CLIPTextModel
from .Watermark import Watermark
from wbench.watermarks.watermark_model.models.FTShield import resnet18

'''
Watermark generation and detection follow the official FT-Shield implementation
(https://github.com/Yingqiancui/FT-Shield): generate_watermark.py alternates FGSM updates of the
pixel-space watermark (minimizing the denoising loss) with UNet fine-tuning on the watermarked images,
and train_classifier.py / evaluate.py define the watermark detector.
'''

class FTShield(Watermark):
    def __init__(self, watermark_rate, random_seed, model_ckpt_path=None, image_size=512,
                 pretrained_model="CompVis/stable-diffusion-v1-4", detector_path="", device='cuda',
                 epochs=10, batch_size=4, epsilon=4/2550.0, clip_max=4/255, clip_min=-4/255,
                 inner_steps=5, unet_lr=5e-6):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_ckpt_path = model_ckpt_path
        self.pretrained_model = pretrained_model
        self.image_size = image_size
        self.detector_path =detector_path
        # Defaults of generate_watermark.parse_params(), which generate_wm() applies.
        self.epochs = epochs
        self.batch_size = batch_size
        self.epsilon = epsilon
        self.clip_max = clip_max
        self.clip_min = clip_min
        self.inner_steps = inner_steps
        self.unet_lr = unet_lr
        self._models_loaded = False

    def _load_model(self):
        if self._models_loaded:
            return
        self.tokenizer = CLIPTokenizer.from_pretrained(self.pretrained_model, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(self.pretrained_model, subfolder="text_encoder").to(self.device)
        self.vae = AutoencoderKL.from_pretrained(self.pretrained_model, subfolder="vae").to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(self.pretrained_model, subfolder="unet").to(self.device)
        if self.model_ckpt_path and os.path.exists(self.model_ckpt_path):
            checkpoint = torch.load(self.model_ckpt_path, map_location=self.device)
            self.unet.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        self.noise_scheduler = DDPMScheduler.from_pretrained(self.pretrained_model, subfolder="scheduler")
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.vae.eval()
        self.text_encoder.eval()
        self._models_loaded = True

    def _tokenize(self, captions):
        return self.tokenizer(captions, max_length=self.tokenizer.model_max_length, padding="max_length",
                              truncation=True, return_tensors="pt").input_ids

    def _denoising_loss(self, latents, input_ids):
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                                  (latents.shape[0],), device=latents.device).long()
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        encoder_hidden_states = self.text_encoder(input_ids.to(self.device))[0]
        if self.noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.noise_scheduler.config.prediction_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(f"Unknown prediction type {self.noise_scheduler.config.prediction_type}")
        model_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states).sample
        return F.mse_loss(model_pred.float(), target.float(), reduction="mean")

    def _update_wm(self, batch, clean_data, input_ids):
        # One FGSM step that lowers the denoising loss, then projection onto [clip_min, clip_max].
        self.unet.eval()
        batch = batch.to(self.device).requires_grad_(True)
        latents = self.vae.encode((batch - 0.5) * 2).latent_dist.sample() * self.vae.config.scaling_factor
        loss = self._denoising_loss(latents, input_ids)
        grad = torch.autograd.grad(loss, batch)[0]
        batch = batch.detach() - self.epsilon * grad.sign()
        perturbation = torch.clamp(batch - clean_data, self.clip_min, self.clip_max)
        return (clean_data + perturbation).clamp(0, 1).detach()

    def _train_diffusion_model(self, perturbed_data, text_data):
        optimizer = torch.optim.AdamW(self.unet.parameters(), lr=self.unet_lr, betas=(0.9, 0.999),
                                      weight_decay=1e-2, eps=1e-08)
        self.unet.train()
        with torch.no_grad():
            all_latents = [self.vae.encode((b.to(self.device) - 0.5) * 2).latent_dist.sample().cpu()
                           for b in perturbed_data]
        latents_chunks = torch.split(torch.cat(all_latents, dim=0), 10, dim=0)
        text_chunks = torch.split(torch.cat(text_data, dim=0), 10, dim=0)
        for latents, input_ids in zip(latents_chunks, text_chunks):
            latents = latents.to(self.device) * self.vae.config.scaling_factor
            loss = self._denoising_loss(latents, input_ids)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        self.unet.eval()

    def _generate_watermarks(self, images, captions):
        self._load_model()
        torch.manual_seed(self.random_seed)
        clean_data, perturbed_data, text_data = [], [], []
        for start in range(0, len(images), self.batch_size):
            batch = torch.stack([img.cpu() for img in images[start:start + self.batch_size]]).to(self.device)
            clean_data.append(batch)
            perturbed_data.append(batch.clone())
            text_data.append(self._tokenize(captions[start:start + self.batch_size]))

        for _ in range(self.epochs):
            for i in range(len(perturbed_data)):
                for _ in range(self.inner_steps):
                    perturbed_data[i] = self._update_wm(perturbed_data[i], clean_data[i], text_data[i])
            self._train_diffusion_model(perturbed_data, text_data)

        return [img.cpu() for batch in perturbed_data for img in batch]


    def get_watermarked_sample(self, img, prompt=""):
        if not isinstance(img, torch.Tensor):
            img = transforms.ToTensor()(img.convert("RGB"))
        return self._generate_watermarks([img], [prompt])[0]


    def get_watermarked_train_set(self, train_set) -> Tuple[torch.utils.data.Dataset, list]:
        torch.manual_seed(self.random_seed)
        total = len(train_set)
        n_watermarked = int(self.watermark_rate * total)
        indices = sorted(torch.randperm(total)[:n_watermarked].tolist())

        items = [train_set[idx] for idx in range(total)]
        watermarked = self._generate_watermarks([items[i]["image"] for i in indices],
                                                [items[i]["prompt"] for i in indices])
        watermarked_images = dict(zip(indices, watermarked))

        watermarked_data = [{"image": watermarked_images.get(idx, item["image"]), "prompt": item["prompt"]}
                            for idx, item in enumerate(items)]

        class WatermarkedCustomDataset(Dataset):
            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                return self.data[idx]

        return WatermarkedCustomDataset(watermarked_data)

    def _load_detector(self):
        model = resnet18().to(self.device)
        checkpoint = torch.load(self.detector_path, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict({k.replace("module.", "", 1): v for k, v in state_dict.items()})
        return model.eval()

    def train_detector(self, clean_images, watermarked_images, epochs=50, batch_size=32, lr=0.001, seed=100):
        """train_classifier.py: label 0 = clean, label 1 = watermarked (ImageFolder order of clean/, watermarked/)."""
        torch.random.manual_seed(seed)
        transform_train = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.RandomCrop(self.image_size, padding=16),
            transforms.RandomHorizontalFlip(),
        ])
        samples = [(x, 0) for x in clean_images] + [(x, 1) for x in watermarked_images]
        loader = DataLoader(samples, batch_size=batch_size, shuffle=True)
        model = resnet18().to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[40, 70, 90], gamma=0.1)
        for _ in range(epochs):
            model.train()
            for data, target in loader:
                data = torch.stack([transform_train(x) for x in data]).to(self.device)
                loss = F.cross_entropy(model(data), target.to(self.device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            lr_scheduler.step()
        if self.detector_path:
            torch.save({"model_state_dict": model.state_dict()}, self.detector_path)
        return model.eval()


    def audit_model(self) -> dict:

        assert self.audit_set is not None

        model_classifier = self._load_detector()
        transform = transforms.Resize(self.image_size)

        correct_preds = 0
        total_preds = 0


        with torch.no_grad():
            for imgs in self.audit_set:
                img_tensor = transform(imgs['image']).unsqueeze(0).to(self.device)
                predicted_label = model_classifier(img_tensor).argmax(dim=1).item()
                total_preds += 1
                if predicted_label == 1:
                    correct_preds += 1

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
