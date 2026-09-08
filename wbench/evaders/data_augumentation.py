import torchvision.transforms as T
from torch.utils.data import Dataset
from abc import ABC, abstractmethod
from typing import TypeVar

from .evaders import *

class CIFAR10DataAugmentation(PreEvader):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data_img_size = kwargs.get("data_img_size", 32)
        self.test_img_size = kwargs.get("test_img_size", 32)
        self.random_crop = kwargs.get("random_crop", False)
        self.random_horizontal_flip = kwargs.get("random_horizontal_flip", False)
        self.normalize_mean = kwargs.get("normalize_mean", (0.4914, 0.4822, 0.4465))
        self.normalize_std = kwargs.get("normalize_std", (0.2023, 0.1994, 0.2010))

        self.transform = self.build_transforms(is_train=True)

    def build_transforms(self, is_train=True):
        list_transforms = list()


        if is_train and self.data_img_size != 32:
            list_transforms.append(
                T.Resize((self.data_img_size, self.data_img_size))
            )
        elif not is_train and self.test_img_size != 32:
            list_transforms.append(
                T.Resize((self.data_img_size, self.data_img_size))
            )


        if is_train:
            if self.random_crop:
                list_transforms.append(
                    T.RandomCrop(self.data_img_size, padding=4)
                )
            if self.random_horizontal_flip:
                list_transforms.append(T.RandomHorizontalFlip())


        list_transforms.extend([
            T.Normalize(self.normalize_mean, self.normalize_std),
        ])

        return T.Compose(list_transforms)

    def get_dewatermarked_dataset(self, watermarked_train_set: torchDatasetType) -> torchDatasetType:
        class AugmentedDataset(Dataset):
            def __init__(self, original_dataset, transform):
                self.original_dataset = original_dataset
                self.transform = transform

            def __len__(self):
                return len(self.original_dataset)

            def __getitem__(self, idx):
                img, label = self.original_dataset[idx]
                img = self.transform(img)
                return img, label

        augmented_dataset = AugmentedDataset(watermarked_train_set, self.transform)
        return augmented_dataset


class CIFAR10DataAugmentationWithoutNormalize(PreEvader):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data_img_size = kwargs.get("data_img_size", 32)
        self.test_img_size = kwargs.get("test_img_size", 32)
        self.random_crop = kwargs.get("random_crop", False)
        self.random_horizontal_flip = kwargs.get("random_horizontal_flip", False)

        self.transform = self.build_transforms(is_train=True)

    def build_transforms(self, is_train=True):
        list_transforms = list()


        if is_train and self.data_img_size != 32:
            list_transforms.append(
                T.Resize((self.data_img_size, self.data_img_size))
            )
        elif not is_train and self.test_img_size != 32:
            list_transforms.append(
                T.Resize((self.data_img_size, self.data_img_size))
            )


        if is_train:
            if self.random_crop:
                list_transforms.append(
                    T.RandomCrop(self.data_img_size, padding=4)
                )
            if self.random_horizontal_flip:
                list_transforms.append(T.RandomHorizontalFlip())

        return T.Compose(list_transforms)

    def get_dewatermarked_dataset(self, watermarked_train_set: torchDatasetType) -> torchDatasetType:
        class AugmentedDataset(Dataset):
            def __init__(self, original_dataset, transform):
                self.original_dataset = original_dataset
                self.transform = transform

            def __len__(self):
                return len(self.original_dataset)

            def __getitem__(self, idx):
                img, label = self.original_dataset[idx]
                img = self.transform(img)
                return img, label

        augmented_dataset = AugmentedDataset(watermarked_train_set, self.transform)
        return augmented_dataset

class CIFAR10DAforUBWP(PreEvader):
    def __init__(self, **kwargs):
        """
        Follow the settings in UBWP code.
        """
        super().__init__(**kwargs)
        self.transform = T.Compose([
            T.RandomHorizontalFlip()
        ])

    def get_dewatermarked_dataset(self, watermarked_train_set):
        class AugmentedDataset(Dataset):
            def __init__(self, original_dataset, transform):
                self.original_dataset = original_dataset
                self.transform = transform

            def __len__(self):
                return len(self.original_dataset)

            def __getitem__(self, idx):
                img, label = self.original_dataset[idx]
                img = self.transform(img)
                return img, label

        augmented_dataset = AugmentedDataset(watermarked_train_set, self.transform)
        return augmented_dataset