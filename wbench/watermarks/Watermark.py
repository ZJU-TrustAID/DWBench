from abc import ABC, abstractmethod
from typing import Tuple
import torch
from torch import Tensor

class Watermark(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def get_watermarked_train_set(self, train_set):
        pass

    @abstractmethod
    def get_watermarked_test_set(self, test_set):
        pass

    @abstractmethod

    def get_watermarked_sample(self, img):
        pass

    @abstractmethod
    def audit_model(self, model) -> dict:
        """
        Audit the model to determine if it was trained with watermarked data.
        
        Args:
            model: The model to be audited
            
        Returns:
            dict: Audit results containing:
                - judgement (str): 'benign' or 'watermarked'
                - additional_stats (dict, optional): Detailed statistical information
        """
        pass
