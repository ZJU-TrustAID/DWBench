import os
import torch
import torchvision.datasets as datasets
from pathlib import Path
from PIL import Image
from tqdm import tqdm

def save_as_imagefolder(dataset, target_root_path: str, split_name: str):
    """
    Loads a torchvision dataset (like CIFAR10) and saves it in ImageFolder format.

    Args:
        dataset: The loaded dataset object (e.g., CIFAR10(train=True)).
        target_root_path: The root directory to save the ImageFolder 
                          (e.g., ".../cifar10-imagefolder")
        split_name: The name of the split (e.g., "train" or "test").
    """


    split_path = os.path.join(target_root_path, split_name)
    print(f"Saving {split_name} set to: {split_path}")


    os.makedirs(split_path, exist_ok=True)


    class_names = dataset.classes


    for class_name in class_names:
        class_dir = os.path.join(split_path, class_name)
        os.makedirs(class_dir, exist_ok=True)


    for i in tqdm(range(len(dataset)), desc=f"Processing {split_name}"):


        image_array, label_index = dataset.data[i], dataset.targets[i]


        image_pil = Image.fromarray(image_array)


        class_name = class_names[label_index]


        file_path = os.path.join(split_path, class_name, f"{i}.png")


        image_pil.save(file_path, "PNG")

    print(f"Successfully saved {split_name} set.")


if __name__ == "__main__":


    project_root = Path(__file__).resolve().parents[1]
    DATA_ROOT = os.environ.get("DWBENCH_DATA_ROOT", str(project_root / "data"))


    cifar10_imagefolder_path = os.path.join(DATA_ROOT, "cifar10-imagefolder")
    cifar100_imagefolder_path = os.path.join(DATA_ROOT, "cifar100-imagefolder")

    print("="*80)
    print("Processing CIFAR-10")


    c10_train = datasets.CIFAR10(root=DATA_ROOT, train=True, download=True)
    save_as_imagefolder(c10_train, cifar10_imagefolder_path, "train")


    c10_test = datasets.CIFAR10(root=DATA_ROOT, train=False, download=True)
    save_as_imagefolder(c10_test, cifar10_imagefolder_path, "test")

    print("CIFAR-10 conversion complete.")
    print("="*80)

    print("="*80)
    print("Processing CIFAR-100")


    c100_train = datasets.CIFAR100(root=DATA_ROOT, train=True, download=True)
    save_as_imagefolder(c100_train, cifar100_imagefolder_path, "train")


    c100_test = datasets.CIFAR100(root=DATA_ROOT, train=False, download=True)
    save_as_imagefolder(c100_test, cifar100_imagefolder_path, "test")

    print("CIFAR-100 conversion complete.")
    print("="*80)
