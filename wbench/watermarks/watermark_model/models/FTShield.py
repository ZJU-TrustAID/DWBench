
import torch
from torchvision import models
class FTShieldModel(torch.nn.Module):
    def __init__(self, unet, vae, text_encoder):
        super().__init__()
        self.unet = unet
        self.vae = vae
        self.text_encoder = text_encoder

    def encode_prompt(self, input_ids, attention_mask):
        return self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def encode_images(self, pixel_values):
        with torch.no_grad():
            return self.vae.encode(pixel_values).latent_dist.sample() * 0.18215

    def decode_latents(self, latents):
        latents = latents / 0.18215
        with torch.no_grad():
            images = self.vae.decode(latents).sample
        return images

    def forward(self, latents, timesteps, encoder_hidden_states):
        return self.unet(latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample

class FTShieldClassifier(torch.nn.Module):
    def __init__(self):
        super(FTShieldClassifier, self).__init__()
        self.resnet = models.resnet34(pretrained=True)
        self.resnet.fc = torch.nn.Linear(self.resnet.fc.in_features, 2)

    def forward(self, x):
        return self.resnet(x)