from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import torchvision.transforms as T
import torch

class RegenerationAttack:
    def __init__(self, model_id="CompVis/stable-diffusion-v1-4", device="cuda"):
        self.device = device
        from diffusers import StableDiffusionImg2ImgPipeline
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
        self.pipe.to(device)

        def dummy_safety_checker(images, **kwargs):
            return images, [False] * len(images)
        self.pipe.safety_checker = dummy_safety_checker

        self.vae = self.pipe.vae

    def regen_diff(self, img: Image.Image, prompt="", steps=30, noise_strength=0.5):

        img = img.convert("RGB").resize((512, 512))
        return self.pipe(
            prompt=prompt,
            image=img,
            strength=noise_strength,
            num_inference_steps=steps
        ).images[0]


    def regen_vae(self, img: Image.Image):
        img_tensor = T.ToTensor()(img).unsqueeze(0) * 2 - 1
        img_tensor = img_tensor.to(self.device, dtype=torch.float16)
        with torch.no_grad():
            latents = self.vae.encode(img_tensor).latent_dist.sample() * 0.18215
            decoded = self.vae.decode(latents).sample
        decoded = (decoded / 2 + 0.5).clamp(0, 1)
        return T.ToPILImage()(decoded.squeeze().cpu())
