import lpips
import torch
from torchvision import transforms
import numpy as np

def get_lpips(original_images, generated_images):
    lpips_values = []

    to_tensor = transforms.ToTensor()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lpips_model = lpips.LPIPS(net='alex').to(device)

    for original, generated in zip(original_images, generated_images):

        if isinstance(original, dict):
            original = original['image']
        if isinstance(generated, dict):
            generated = generated['image']

        original = np.array(original) if not isinstance(original, (np.ndarray, torch.Tensor)) else original
        generated = np.array(generated) if not isinstance(generated, (np.ndarray, torch.Tensor)) else generated

        if isinstance(original, torch.Tensor):
            original_tensor = original.unsqueeze(0) * 2 - 1
        else:
            original_tensor = to_tensor(original).unsqueeze(0) * 2 - 1

        if isinstance(generated, torch.Tensor):
            generated_tensor = generated.unsqueeze(0) * 2 - 1
        else:
            generated_tensor = to_tensor(generated).unsqueeze(0) * 2 - 1

        original_tensor = original_tensor.to(device)
        generated_tensor = generated_tensor.to(device)

        lpips_value = lpips_model(original_tensor, generated_tensor)
        lpips_values.append(lpips_value.item())
    return np.mean(lpips_values)

