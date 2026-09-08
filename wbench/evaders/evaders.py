from abc import ABC, abstractmethod
from typing import TypeVar, Generic

import torch
from torch.utils.data import Dataset
from torch.nn import Module

torchDatasetType = TypeVar('torchDatasetType', bound=Dataset)
torchModuleType = TypeVar('torchModuleType', bound=Module)

class Evaders(ABC, Generic[torchDatasetType, torchModuleType]):
    CATEGORY = None

    def __init__(self, **kwargs):
        self.params = kwargs


class PreEvader(Evaders[torchDatasetType, torchModuleType]):
    CATEGORY = "pre"

    @abstractmethod
    def get_dewatermarked_dataset(self, watermarked_train_set: torchDatasetType) -> torchDatasetType:
        pass


class MidEvader(Evaders[torchDatasetType, torchModuleType]):
    CATEGORY = "mid"

    @abstractmethod
    def process_and_train(self, watermarked_train_set: torchDatasetType, model: torchModuleType):
        pass


class PostEvader(Evaders[torchDatasetType, torchModuleType]):
    CATEGORY = "post"

    @abstractmethod
    def get_dewatermarked_model(self, watermarked_train_set: torchDatasetType, raw_train_set: torchDatasetType, watermarked_model: torchModuleType) -> torchModuleType:
        pass
