"""
Universal conversion between:

- PIL Image
- PyTorch Tensor
- NumPy ndarray

using metadata.
"""

import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as F
from typing import Dict, Tuple, Union, Any


def convert_to_pil_image(img: Union[Image.Image, np.ndarray, torch.Tensor]) -> Tuple[Image.Image, Dict[str, Any]]:
    metadata = {
        "original_type": type(img).__name__
    }

    if isinstance(img, Image.Image):
        metadata["mode"] = img.mode
        metadata["size"] = img.size
        return img, metadata

    elif isinstance(img, np.ndarray):
        metadata["dtype"] = str(img.dtype)
        metadata["shape"] = img.shape
        metadata["ndim"] = img.ndim

        if img.dtype == np.uint8:
            metadata["range"] = "[0, 255]"
        else:
            if img.max() > 1.1:
                metadata["range"] = "[0, 255]"
            else:
                metadata["range"] = "[0, 1]"

        if img.ndim == 2:
            mode = "L"
            if metadata["range"] == "[0, 1]":
                img = (img * 255).astype(np.uint8)
            return Image.fromarray(img, mode=mode), metadata

        elif img.ndim == 3:
            if img.shape[2] == 1:
                metadata["format"] = "HWC"
                mode = "L"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).astype(np.uint8)
                return Image.fromarray(img.squeeze(2), mode=mode), metadata

            elif img.shape[2] == 3:
                metadata["format"] = "HWC"
                mode = "RGB"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).astype(np.uint8)
                return Image.fromarray(img, mode=mode), metadata

            elif img.shape[2] == 4:
                metadata["format"] = "HWC"
                mode = "RGBA"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).astype(np.uint8)
                return Image.fromarray(img, mode=mode), metadata

            elif img.shape[0] == 1:
                metadata["format"] = "CHW"
                mode = "L"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).astype(np.uint8)
                return Image.fromarray(img.squeeze(0), mode=mode), metadata

            elif img.shape[0] == 3:
                metadata["format"] = "CHW"
                mode = "RGB"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).astype(np.uint8)
                img = np.transpose(img, (1, 2, 0))
                return Image.fromarray(img, mode=mode), metadata

            elif img.shape[0] == 4:
                metadata["format"] = "CHW"
                mode = "RGBA"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).astype(np.uint8)
                img = np.transpose(img, (1, 2, 0))
                return Image.fromarray(img, mode=mode), metadata

            else:
                raise ValueError(f"Unsupported numpy array shape: {img.shape}")
        else:
            raise ValueError(f"Unsupported numpy array dimensions: {img.ndim}")

    elif isinstance(img, torch.Tensor):
        metadata["dtype"] = str(img.dtype)
        metadata["shape"] = tuple(img.shape)
        metadata["device"] = str(img.device)

        if img.dtype == torch.uint8:
            metadata["range"] = "[0, 255]"
        else:
            if img.max() > 1.1:
                metadata["range"] = "[0, 255]"
            else:
                metadata["range"] = "[0, 1]"

        img = img.detach().cpu()

        if img.ndim == 2:
            if metadata["range"] == "[0, 1]":
                img = (img * 255).to(torch.uint8)
            return F.to_pil_image(img, mode="L"), metadata

        elif img.ndim == 3:
            if img.shape[0] == 1:
                metadata["format"] = "CHW"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).to(torch.uint8)
                return F.to_pil_image(img, mode="L"), metadata

            elif img.shape[0] == 3:
                metadata["format"] = "CHW"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).to(torch.uint8)
                return F.to_pil_image(img, mode="RGB"), metadata

            elif img.shape[0] == 4:
                metadata["format"] = "CHW"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).to(torch.uint8)
                return F.to_pil_image(img, mode="RGBA"), metadata

            elif img.shape[2] == 1:
                metadata["format"] = "HWC"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).to(torch.uint8)
                img = img.permute(2, 0, 1)
                return F.to_pil_image(img, mode="L"), metadata

            elif img.shape[2] == 3:
                metadata["format"] = "HWC"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).to(torch.uint8)
                img = img.permute(2, 0, 1)
                return F.to_pil_image(img, mode="RGB"), metadata

            elif img.shape[2] == 4:
                metadata["format"] = "HWC"
                if metadata["range"] == "[0, 1]":
                    img = (img * 255).to(torch.uint8)
                img = img.permute(2, 0, 1)
                return F.to_pil_image(img, mode="RGBA"), metadata

            else:
                raise ValueError(f"Unsupported tensor shape: {img.shape}")
        else:
            raise ValueError(f"Unsupported tensor dimensions: {img.ndim}")

    else:
        raise TypeError(f"Unsupported image type: {type(img)}")


def convert_to_tensor(img: Union[Image.Image, np.ndarray, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, Any]]:
    metadata = {
        "original_type": type(img).__name__
    }

    if isinstance(img, Image.Image):
        metadata["mode"] = img.mode
        metadata["size"] = img.size
        metadata["range"] = "[0, 255]"

        tensor = F.pil_to_tensor(img).float()
        tensor = tensor / 255.0
        return tensor, metadata

    elif isinstance(img, np.ndarray):
        metadata["dtype"] = str(img.dtype)
        metadata["shape"] = img.shape
        metadata["ndim"] = img.ndim

        if img.dtype == np.uint8:
            metadata["range"] = "[0, 255]"
        else:
            if img.max() > 1.1:
                metadata["range"] = "[0, 255]"
            else:
                metadata["range"] = "[0, 1]"

        if img.ndim == 2:
            tensor = torch.from_numpy(img).float().unsqueeze(0)
            if metadata["range"] == "[0, 255]":
                tensor = tensor / 255.0
            return tensor, metadata

        elif img.ndim == 3:
            if img.shape[2] in [1, 3, 4]:
                metadata["format"] = "HWC"
                tensor = torch.from_numpy(img).float().permute(2, 0, 1)
            elif img.shape[0] in [1, 3, 4]:
                metadata["format"] = "CHW"
                tensor = torch.from_numpy(img).float()
            else:
                raise ValueError(f"Unsupported numpy array shape: {img.shape}")

            if metadata["range"] == "[0, 255]":
                tensor = tensor / 255.0
            return tensor, metadata

        else:
            raise ValueError(f"Unsupported numpy array dimensions: {img.ndim}")

    elif isinstance(img, torch.Tensor):
        metadata["dtype"] = str(img.dtype)
        metadata["shape"] = tuple(img.shape)
        metadata["device"] = str(img.device)

        if img.dtype == torch.uint8:
            metadata["range"] = "[0, 255]"
        else:
            if img.max() > 1.1:
                metadata["range"] = "[0, 255]"
            else:
                metadata["range"] = "[0, 1]"

        if img.ndim == 2:
            tensor = img.float().unsqueeze(0)
            if metadata["range"] == "[0, 255]":
                tensor = tensor / 255.0
            return tensor, metadata

        elif img.ndim == 3:
            if img.shape[0] in [1, 3, 4]:
                metadata["format"] = "CHW"
                tensor = img.float()
            elif img.shape[2] in [1, 3, 4]:
                metadata["format"] = "HWC"
                tensor = img.float().permute(2, 0, 1)
            else:
                raise ValueError(f"Unsupported tensor shape: {img.shape}")

            if metadata["range"] == "[0, 255]":
                tensor = tensor / 255.0
            return tensor, metadata

        else:
            raise ValueError(f"Unsupported tensor dimensions: {img.ndim}")

    else:
        raise TypeError(f"Unsupported image type: {type(img)}")


def convert_to_original(img: Union[Image.Image, np.ndarray, torch.Tensor],
                        metadata: Dict[str, Any]) -> Union[Image.Image, np.ndarray, torch.Tensor]:
    original_type = metadata.get("original_type")

    if original_type == "Image":
        if not isinstance(img, Image.Image):
            pil_img, _ = convert_to_pil_image(img)
            img = pil_img

        if "mode" in metadata and img.mode != metadata["mode"]:
            img = img.convert(metadata["mode"])

        return img

    elif original_type == "ndarray":
        if not isinstance(img, np.ndarray):
            if isinstance(img, Image.Image):
                img = np.array(img)
            elif isinstance(img, torch.Tensor):
                img = img.detach().cpu().numpy()

        ndim = metadata.get("ndim")
        shape = metadata.get("shape")
        img_format = metadata.get("format")
        value_range = metadata.get("range")

        if value_range == "[0, 255]" and img.max() <= 1.0:
            img = img * 255
        elif value_range == "[0, 1]" and img.max() > 1.0:
            img = img / 255

        if ndim == 2:
            if img.ndim == 3 and img.shape[0] == 1:
                img = img.squeeze(0)
            elif img.ndim == 3 and img.shape[2] == 1:
                img = img.squeeze(2)

        elif ndim == 3:
            if img_format == "CHW" and img.ndim == 3 and img.shape[2] in [1, 3, 4]:
                img = np.transpose(img, (2, 0, 1))
            elif img_format == "HWC" and img.ndim == 3 and img.shape[0] in [1, 3, 4]:
                img = np.transpose(img, (1, 2, 0))

        if "dtype" in metadata:
            dtype_str = metadata["dtype"]
            if dtype_str.startswith("float"):
                img = img.astype(np.float32)
            elif dtype_str.startswith("uint8"):
                img = img.astype(np.uint8)
            elif dtype_str.startswith("int"):
                img = img.astype(np.int32)

        return img

    elif original_type == "Tensor":
        if not isinstance(img, torch.Tensor):
            if isinstance(img, Image.Image):
                img = F.pil_to_tensor(img)
            elif isinstance(img, np.ndarray):
                img = torch.from_numpy(img)

        shape = metadata.get("shape")
        img_format = metadata.get("format")
        value_range = metadata.get("range")
        device = metadata.get("device", "cpu")

        if value_range == "[0, 255]" and img.max() <= 1.0:
            img = img * 255
        elif value_range == "[0, 1]" and img.max() > 1.0:
            img = img / 255

        if len(shape) == 2:
            if img.ndim == 3 and img.shape[0] == 1:
                img = img.squeeze(0)

        elif len(shape) == 3:
            if img_format == "CHW" and img.ndim == 3 and img.shape[2] in [1, 3, 4]:
                img = img.permute(2, 0, 1)
            elif img_format == "HWC" and img.ndim == 3 and img.shape[0] in [1, 3, 4]:
                img = img.permute(1, 2, 0)

        if "dtype" in metadata:
            dtype_str = metadata["dtype"]
            if dtype_str == "torch.uint8":
                img = img.to(torch.uint8)
            elif dtype_str == "torch.float32":
                img = img.float()
            elif dtype_str == "torch.float64":
                img = img.double()
            elif dtype_str == "torch.int32":
                img = img.to(torch.int32)
            elif dtype_str == "torch.int64":
                img = img.to(torch.int64)

        if device != "cpu":
            try:
                img = img.to(device)
            except RuntimeError:
                pass

        return img

    else:
        raise TypeError(f"Unsupported original image type: {original_type}")
