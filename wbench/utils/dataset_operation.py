import os
import random
import shutil
import argparse
from typing import List
from pathlib import Path
from PIL import Image
import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset, Subset, ConcatDataset, random_split
import jsonlines

def split_train_val(dataset, val_split):
    """
    Splits a given dataset into training and validation sets based on the val_split ratio.

    Args:
        dataset (torch.utils.data.Dataset): The dataset to be split.
        val_split (float): The ratio of the validation set size to the total dataset size (0.0 < val_split < 1.0).

    Returns:
        train_dataset (torch.utils.data.Dataset): The training subset.
        val_dataset (torch.utils.data.Dataset): The validation subset.
    """
    if not (0.0 <= val_split < 1.0):
        raise ValueError(f"val_split must be in the range [0.0, 1.0), got {val_split}")

    if val_split == 0.0:
        return dataset, None


    total_size = len(dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size


    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    return train_dataset, val_dataset

def split_dataset(dataset, num_splits) -> List[Subset]:
    """
    equally splits a dataset into num_splits subsets.

    Args:
    dataset (VisionDataset)
    num_splits (int)

    Returns:
    List[Subset]
    """
    if num_splits <= 0 or not isinstance(num_splits, int):
        raise ValueError("num_splits must be a positive integer.")
    if len(dataset) < num_splits:
        raise ValueError("The dataset size must be larger than the number of splits.")

    total_size = len(dataset)
    split_size = total_size // num_splits
    remainder = total_size % num_splits

    splits = []
    start_idx = 0

    for i in range(num_splits):
        end_idx = start_idx + split_size + (1 if i < remainder else 0)
        splits.append(Subset(dataset, range(start_idx, end_idx)))
        start_idx = end_idx

    return splits

def merge_datasets(datasets: List[Dataset]) -> Dataset:
    """
    merge subsets

    Args:
    datasets (List[Vision])

    Returns:
    Dataset
    """
    if not datasets:
        raise ValueError("datasets list is empty.")

    classes = datasets[0].classes
    class_to_idx = datasets[0].class_to_idx

    for dataset in datasets:
        if dataset.classes != classes or dataset.class_to_idx != class_to_idx:
            raise ValueError("All datasets must have the same class information.")

    merged_dataset = ConcatDataset(datasets)
    merged_dataset.classes = classes
    merged_dataset.class_to_idx = class_to_idx

    return merged_dataset

def split_dataset_by_class(source_dir, train_dir, test_dir, split_ratio=0.8):
    """
    divide torchvision.dataset to train and val
    """

    dataset = ImageFolder(root=source_dir)
    classes = dataset.classes

    for cls in classes:
        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(test_dir, cls), exist_ok=True)

    for cls in classes:
        class_samples = [img for img, label in dataset.samples if label == dataset.class_to_idx[cls]]
        random.shuffle(class_samples)

        total_samples = len(class_samples)
        train_size = int(total_samples * split_ratio)

        train_files = class_samples[:train_size]
        test_files = class_samples[train_size:]

        for file in train_files:
            src = file
            dst = os.path.join(train_dir, cls, os.path.basename(src))
            if os.path.isfile(src):
                shutil.copyfile(src, dst)
            else:
                print(f"Warning: {src} is not a file.")


        for file in test_files:
            src = file
            dst = os.path.join(test_dir, cls, os.path.basename(src))
            if os.path.isfile(src):
                shutil.copyfile(src, dst)
            else:
                print(f"Warning: {src} is not a file.")


class CustomDataset(Dataset):
    def __init__(self, data_dir, jsonl_file, transform=None, prompt_key="prompt"):
        self.data_dir = Path(data_dir)
        self.jsonl_file = jsonl_file
        self.transform = transform
        self.prompt_key = prompt_key
        self.data = self._load_jsonl()

    def _load_jsonl(self):
        data = []
        with jsonlines.open(self.jsonl_file) as reader:
            for line in reader:
                file_name = line["file_name"]
                prompt = line[self.prompt_key]
                data.append((file_name, prompt))
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        file_name, caption = self.data[idx]
        img_path = self.data_dir / file_name
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return {
            "image": img,
            "prompt": caption
        }

class HFDatasetWrapper(Dataset):
    def __init__(self, hf_dataset,transform = None):
        self.hf_dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        image = item["image"]
        prompt = item["prompt"]


        image = self.transform(image)

        return {"image": image, "prompt": prompt}

class InMemoryCustomDataset(Dataset):
    def __init__(self, images, prompts, transform=None):
        assert len(images) == len(prompts), "Mismatch between images and prompts"
        self.images = images
        self.prompts = prompts
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx].convert("RGB")
        prompt = self.prompts[idx]
        if self.transform:
            image = self.transform(image)
        return {
            "image": image,
            "prompt": prompt
        }

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Split dataset into train and test sets')
    parser.add_argument('--source_dir', type=str, required=True, help='Path to the source dataset')
    parser.add_argument('--train_dir', type=str, required=True, help='Path to the train directory')
    parser.add_argument('--test_dir', type=str, required=True, help='Path to the test directory')
    parser.add_argument('--split_ratio', type=float, default=0.8, help='Ratio of training set')
    args = parser.parse_args()

    split_dataset_by_class(args.source_dir, args.train_dir, args.test_dir, args.split_ratio)
