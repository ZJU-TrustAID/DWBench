import torch
from tqdm import tqdm
import logging
import random
import numpy as np


class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, img_size=256, device="cuda"):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.device = device

        self.beta = self.prepare_noise_schedule().to(device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        Ɛ = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * Ɛ, Ɛ

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,))

    def sample(self, model, n, batch_size):


        logging.info(f"Sampling {n} new images....")


        seed = 42
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        np.random.seed(seed)

        model.eval()
        with torch.no_grad():
            total_batches = (n + batch_size - 1) // batch_size

            generated_images = []

            for batch_idx in tqdm(range(total_batches), desc="Generating images"):
                batch_n = min(batch_size, n - batch_idx * batch_size)
                x = torch.randn((batch_n, 3, self.img_size, self.img_size)).to(self.device)

                for i in reversed(range(1, self.noise_steps)):
                    t = (torch.ones(batch_n) * i).long().to(self.device)
                    predicted_noise = model(x, t)

                    alpha = self.alpha[t][:, None, None, None]
                    alpha_hat = self.alpha_hat[t][:, None, None, None]
                    beta = self.beta[t][:, None, None, None]

                    if i > 1:
                        noise = torch.randn_like(x)
                    else:
                        noise = torch.zeros_like(x)

                    x = 1 / torch.sqrt(alpha) * (
                                x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(
                        beta) * noise


                x = (x.clamp(-1, 1) + 1) / 2
                x = (x * 255).type(torch.uint8)
                generated_images.append(x.cpu())


            generated_images = torch.cat(generated_images, dim=0)

        model.train()
        return generated_images