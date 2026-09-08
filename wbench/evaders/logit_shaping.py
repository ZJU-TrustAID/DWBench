import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import TypeVar

from ..evaders import PostEvader

torchDatasetType = TypeVar('torchDatasetType', bound=Dataset)
torchModuleType = TypeVar('torchModuleType', bound=nn.Module)


class PerturbationWrapper(nn.Module):
    """
    A wrapper module that applies random perturbation to logits after the original model pass.
    Identifies the max logit and only adds noise to all other logits.
    """
    def __init__(self, model: torchModuleType, scale: float = 1.0):
        """
        Initializes the wrapper.
        
        Args:
            model (torchModuleType): The original model to be wrapped.
            scale (float): The scaling factor for the noise (std dev).
        """
        super().__init__()
        self.original_model = model
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        logits = self.original_model(x)

        if not self.training and self.scale == 0:
            return logits

        max_indices = torch.argmax(logits, dim=1, keepdim=True)
        mask = torch.ones_like(logits, dtype=torch.bool)
        mask.scatter_(1, max_indices, False)
        noise = torch.randn_like(logits) * self.scale
        perturbed_logits = torch.where(mask, logits + noise, logits)

        return perturbed_logits

class FullPerturbationWrapper(nn.Module):
    """
    Wraps a model to apply adaptive random perturbation to all logits.
    
    Noise is scaled by the dynamic range (max - min) of the logits for each sample,
    ensuring the perturbation is proportional to the output magnitude.
    """
    def __init__(self, model: torchModuleType, scale: float = 1.0):
        super().__init__()
        self.original_model = model
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.original_model(x)

        if self.scale == 0:
            return logits

        max_vals = torch.max(logits, dim=1, keepdim=True)[0]
        min_vals = torch.min(logits, dim=1, keepdim=True)[0]

        logit_range = max_vals - min_vals + 1e-6
        adaptive_scale = logit_range * self.scale


        noise = torch.randn_like(logits) * adaptive_scale
        perturbed_logits = logits + noise

        return perturbed_logits


class LogitPerturbation(PostEvader):
    """
    Evader: Applies adaptive random perturbation to all logits.
    
    The noise is drawn from a Gaussian distribution where the standard deviation
    is dynamically scaled by the logit range for each prediction.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.perturb_scale = self.params.get('perturb_scale', 0.1)

    def get_dewatermarked_model(self, watermarked_train_set: torchDatasetType, raw_train_set: torchDatasetType, watermarked_model: torchModuleType) -> torchModuleType:

        return FullPerturbationWrapper(watermarked_model, scale=self.perturb_scale)


class MaskingWrapper(nn.Module):
    """
    A wrapper module that applies a mask to logits after the original model pass.
    It preserves the maximum logit value and sets all others to zero.
    """
    def __init__(self, model: torchModuleType):
        super().__init__()
        self.original_model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.original_model(x)
        max_values, max_indices = torch.max(logits, dim=1, keepdim=True)
        masked_logits = torch.zeros_like(logits)
        masked_logits.scatter_(1, max_indices, max_values)

        return masked_logits


class LogitMasking(PostEvader):
    """
    Evader: Sets all logits to zero except for the highest one.
    Removes all soft-label information.
    """
    def get_dewatermarked_model(self, watermarked_train_set: torchDatasetType, raw_train_set: torchDatasetType, watermarked_model: torchModuleType) -> torchModuleType:
        return MaskingWrapper(watermarked_model)