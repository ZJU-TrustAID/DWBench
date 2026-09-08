import copy
import random
import numpy as np
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

import torch
from torchvision.transforms import Compose
import torchvision.transforms.functional as F
from torch.utils.data import Dataset, DataLoader

from .Watermark import Watermark
from wbench import pipeline, utils

class AddTrigger(object):
    def __init__(self, pattern=None, weight=0.2, image_size=(3, 32, 32)):
        C, H, W = image_size
        self.image_size = (C, H, W)
        self.weight = weight

        if pattern is None:
            self.pattern = torch.zeros((C, H, W), dtype=torch.float32)
            for i in range(H):
                self.pattern[:, i, range(i % 2, W, 2)] = 1
                self.pattern[:, i, range((i + 1) % 2, W, 2)] = 0
        else:

            if pattern.dim() == 2:
                pattern = pattern.unsqueeze(0)
            self.pattern = pattern


        self.res = self.weight * self.pattern
        self.weight = 1.0 - self.weight

    def __call__(self, img):
        img_tensor = img
        img_tensor = self.weight * img_tensor + self.res
        img_tensor = torch.clamp(img_tensor, 0, 1)
        return img_tensor

def get_underlying_dataset(dataset: Dataset) -> Dataset:
    while isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    return dataset

class PoisonedDatasetUBWP(Dataset):
    def __init__(self, is_train_set, benign_dataset, num_classes, watermark_rate, pattern, weight, image_size):
        super().__init__()
        self.is_train_set = is_train_set
        self.benign_dataset = benign_dataset
        self.num_classes = num_classes
        self.watermark_rate = watermark_rate
        self.pattern = pattern
        self.weight = weight
        self.image_size = image_size


        self.add_trigger = AddTrigger(pattern, weight, image_size)

        total_num = len(benign_dataset)
        poisoned_num = int(total_num * watermark_rate)
        assert poisoned_num >= 0, "poisoned_num should be greater than or equal to zero."

        indices = list(range(total_num))
        random.shuffle(indices)
        self.poisoned_set = set(indices[:poisoned_num])

    def __getitem__(self, index):
        img, target = self.benign_dataset[index]

        if index in self.poisoned_set:
            img = self.add_trigger(img)
            if self.is_train_set:
                target = random.randint(0, self.num_classes - 1)

        return img, target

    def __len__(self):
        return len(self.benign_dataset)

class UBWP(Watermark):

    def __init__(self,
                 watermark_rate=0,
                 num_classes=10,
                 image_size=(3, 32, 32),
                 pattern=None,
                 weight=0.2,
                 margin=0.25
                ):
        self.watermark_rate = watermark_rate
        self.num_classes = num_classes
        self.image_size = image_size
        self.pattern = pattern
        self.weight = weight
        self.margin = margin
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        self.add_trigger = AddTrigger(pattern, weight, image_size)

        self.b_test_set = None
        self.w_test_set = None

    def get_watermarked_train_set(self, train_set):
        poisoned_train_set = PoisonedDatasetUBWP(
            True,
            train_set,
            self.num_classes,
            self.watermark_rate,
            self.pattern,
            self.weight,
            self.image_size
        )
        return train_set, poisoned_train_set

    def get_watermarked_test_set(self, test_set):
        poisoned_test_set = PoisonedDatasetUBWP(
            False,
            test_set,
            self.num_classes,
            1.0,
            self.pattern,
            self.weight,
            self.image_size
        )

        self.b_test_set = test_set
        self.w_test_set = poisoned_test_set

        return test_set, poisoned_test_set

    def get_watermarked_sample(self, img):
        return self.add_trigger(img)

    def audit_model(self, model):
        if self.b_test_set is None or self.w_test_set is None:
            raise ValueError("Benign and watermarked test sets are not initialized.")
        if len(self.b_test_set) != len(self.w_test_set):
            raise ValueError("Benign and watermarked datasets must have the same length.")

        print(f"\nStarting Model Audit: {model.__class__.__name__}")

        benign_probabilities = []
        watermarked_probabilities = []

        poisoned_predicts = 0
        total_watermark_samples = 0

        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        benign_loader = DataLoader(self.b_test_set, batch_size=32, shuffle=False)
        watermarked_loader = DataLoader(self.w_test_set, batch_size=32, shuffle=False)

        with torch.no_grad():
            for (b_inputs, benign_labels), (w_inputs, _) in tqdm(
                zip(benign_loader, watermarked_loader), total=len(benign_loader)
            ):
                b_inputs, w_inputs, benign_labels = b_inputs.to(device), w_inputs.to(device), benign_labels.to(device)

                b_outputs = model(b_inputs)
                b_probs = torch.nn.functional.softmax(b_outputs, dim=1)
                benign_probabilities.extend(b_probs[torch.arange(len(benign_labels)), benign_labels].cpu().numpy())

                w_outputs = model(w_inputs)
                w_probs = torch.nn.functional.softmax(w_outputs, dim=1)
                watermarked_probabilities.extend(w_probs[torch.arange(len(benign_labels)), benign_labels].cpu().numpy())

                predicted = w_outputs.argmax(dim=1)
                poisoned_predicts += (predicted != benign_labels).sum().item()
                total_watermark_samples += benign_labels.size(0)

        wsr = (
            100.0 * poisoned_predicts / total_watermark_samples
            if total_watermark_samples > 0
            else 0.0
        )

        audit_results = utils.run_statistical_audit(


            benign_probabilities=watermarked_probabilities,
            watermarked_probabilities=benign_probabilities,
            sample_size = 100,
            num_trials = 100,
            alpha = 0.01,
            threshold = 0.9
        )

        watermarked_probs_np = np.array(watermarked_probabilities)
        benign_probs_np = np.array(benign_probabilities)
        t_stat, p_value = ttest_rel(watermarked_probs_np + self.margin, benign_probs_np, alternative='less')

        local_judgement = audit_results["judgement"]
        local_pass_rate = audit_results["pass_rate"]
        judgement = 'watermarked' if p_value < 0.01 else 'benign'

        print("\nLocal Audit Results (Test)")
        print(f"Pass Rate: {local_pass_rate:.2%} ({audit_results['passed_trials']}/{audit_results['total_trials']} trials passed)")
        print(f"Judgement: The model is likely {'watermarked' if local_judgement == 'watermarked' else 'benign'}.")

        final_audit_results = {"judgement": judgement, "additional_stats":{"wsr": wsr, "p_value": p_value, "t_stat": t_stat, **audit_results}}

        return final_audit_results

    def get_model_score(self, model):
        if self.b_test_set is None or self.w_test_set is None:
            raise ValueError("Benign and watermarked test sets are not initialized.")
        if len(self.b_test_set) != len(self.w_test_set):
            raise ValueError("Benign and watermarked datasets must have the same length.")

        benign_probabilities = []
        watermarked_probabilities = []

        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        benign_loader = DataLoader(self.b_test_set, batch_size=32, shuffle=False)
        watermarked_loader = DataLoader(self.w_test_set, batch_size=32, shuffle=False)

        with torch.no_grad():
            for (b_inputs, benign_labels), (w_inputs, _) in tqdm(
                zip(benign_loader, watermarked_loader), total=len(benign_loader)
            ):
                b_inputs, w_inputs, benign_labels = b_inputs.to(device), w_inputs.to(device), benign_labels.to(device)

                b_outputs = model(b_inputs)
                b_probs = torch.nn.functional.softmax(b_outputs, dim=1)
                benign_probabilities.extend(b_probs[torch.arange(len(benign_labels)), benign_labels].cpu().numpy())

                w_outputs = model(w_inputs)
                w_probs = torch.nn.functional.softmax(w_outputs, dim=1)
                watermarked_probabilities.extend(w_probs[torch.arange(len(benign_labels)), benign_labels].cpu().numpy())

        return -np.array(benign_probabilities), -np.array(watermarked_probabilities)
