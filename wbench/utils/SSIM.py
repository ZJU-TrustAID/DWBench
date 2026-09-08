from skimage.metrics import structural_similarity as ssim
import numpy as np

def get_ssim(original_images, generated_images):
    ssim_values = []

    for original, generated in zip(original_images, generated_images):
        if isinstance(original, dict):
            original = original['image']
        if isinstance(generated, dict):
            generated = generated['image']

        original = np.array(original)
        generated = np.array(generated)

        if original.shape != generated.shape:
            raise ValueError(f"Image shapes do not match: {original.shape} vs {generated.shape}")

        data_range = original.max() - original.min() if np.issubdtype(original.dtype, np.floating) else 255

        multichannel = len(original.shape) == 3 and original.shape[2] in [3, 4]
        min_dim = min(original.shape[0], original.shape[1])
        win_size = 7 if min_dim >= 7 else (min_dim if min_dim % 2 == 1 else min_dim - 1)

        ssim_value = ssim(original, generated, data_range=data_range,
                          channel_axis=-1 if multichannel else None,
                          win_size=win_size)
        ssim_values.append(ssim_value)

    return np.mean(ssim_values)
