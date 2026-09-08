import torch
from torch import Tensor
import numpy as np
from .Watermark import Watermark

class NoWatermark(Watermark):
    def __init__(self):
        super().__init__()

    def get_watermarked_train_set(self, train_set):
        return train_set, train_set

    def get_watermarked_test_set(self, test_set):
        return test_set, test_set

    def get_watermarked_sample(self, img):
        return img

    def audit_model(self, model) -> dict:
        """
        Audit the model to determine if it was trained with watermarked data.
        
        Args:
            model: The model to be audited
            
        Returns:
            dict: Audit results containing:
                - p_value (float): Statistical significance p-value
                - judgement (int): 0 for benign, 1 for watermarked
                - additional_stats (dict, optional): Detailed statistical information
        """
        return {
            "p_value": 1.0,
            "judgement": 0,
            "additional_stats": {}
        }

    def get_model_score(self, model):
        return np.array([0, 0, 0, 0, 0]), np.array([0, 0, 0, 0, 0])
