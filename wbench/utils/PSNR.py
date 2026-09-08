import cv2
import numpy as np

import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

def get_psnr(original_images, generated_images):
    psnr_values = []

    for original, generated in zip(original_images, generated_images):
        if isinstance(original, dict):
            original = original['image']
        if isinstance(generated, dict):
            generated = generated['image']

        original = np.array(original) if not isinstance(original, np.ndarray) else original
        generated = np.array(generated) if not isinstance(generated, np.ndarray) else generated

        if original.shape != generated.shape:
            raise ValueError(f"Image shapes do not match: {original.shape} vs {generated.shape}")

        data_range = original.max() - original.min()
        psnr_value = psnr(original, generated, data_range=data_range)
        psnr_values.append(psnr_value)

    return np.mean(psnr_values)
