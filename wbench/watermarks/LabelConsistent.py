import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.datasets import DatasetFolder, MNIST, CIFAR10
from torchmetrics.image import PeakSignalNoiseRatio

import random
import math
import shutil
import importlib
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from scipy.stats import ttest_rel
from copy import deepcopy
import time
import os.path as osp
from skimage.metrics import peak_signal_noise_ratio
from torchvision.datasets.folder import default_loader

from wbench import utils, models
from wbench.watermarks import Watermark


class AddTriggerLC:
    def __init__(self, pattern=None, amplitude=64.0/256.0):
        if pattern is None:
            print("Using default pattern")
            default_pattern = torch.zeros((3, 32, 32), dtype=torch.float32)
            default_pattern[:, -3:, -3:] = amplitude
            self.perturbation = default_pattern
        else:
            self.perturbation = pattern
            if self.perturbation.dim() == 2:
                self.perturbation = self.perturbation.unsqueeze(0)
            self.perturbation = (self.perturbation * amplitude).clamp(-1, 1)

    def __call__(self, img):
        img = img + self.perturbation
        img = torch.clamp(img, -1, 1)
        return img

class PoisonedDatasetLC(Dataset):
    def __init__(self, image_list, label_list, poisoned_list, pattern, amplitude, transform=None):
        assert len(image_list) == len(label_list), "Images and labels must have the same length."

        self.images = image_list
        self.labels = label_list
        self.poisoned_list = poisoned_list
        self.transform = transform
        self.add_trigger = AddTriggerLC(pattern, amplitude)

        print(f"LC Dataset initialized with {len(self.images)} samples.")
        print(f"Poisoned List Length: {len(self.poisoned_list)}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        sample = self.images[index]
        target = self.labels[index]

        if index in self.poisoned_list:
            sample = self.add_trigger(sample)

        if self.transform:
            sample = self.transform(sample)

        return sample, target


class PoisonedTestDatasetLC(Dataset):
    def __init__(self, test_dataset, y_target, pattern):
        self.test_dataset = test_dataset
        self.y_target = y_target
        self.add_trigger = AddTriggerLC(pattern, amplitude=1.0)

        self.transform = getattr(test_dataset, "transform", None)
        self.target_transform = getattr(test_dataset, "target_transform", None)


        if hasattr(test_dataset, "samples"):
            self.samples = test_dataset.samples
            self.loader = test_dataset.loader
            self.extensions = test_dataset.extensions


        if hasattr(test_dataset, "data"):
            self.data = test_dataset.data
        if hasattr(test_dataset, "targets"):
            self.targets = test_dataset.targets

    def __getitem__(self, index):
        sample, target = self.test_dataset[index]
        sample = self.add_trigger(sample)
        target = self.y_target
        return sample, target

    def __len__(self):
        return len(self.test_dataset)


class LabelConsistent(Watermark):
    def __init__(self,
                 y_target=0,
                 watermark_rate=0.1,
                 whole_adv_dataset_path = None,
                 adv_model_name="resnet18",
                 adv_model_params=None,
                 adv_model_path=None,
                 pattern=None,
                 amplitude=64.0/256.0,
                 eps=8.0,
                 norm = "Linf",
                 alpha=1.5,
                 steps=100,
                 adv_transform=None):
        super().__init__()
        self.y_target = y_target
        self.watermark_rate = watermark_rate
        self.whole_adv_dataset_path = whole_adv_dataset_path
        self.adv_model_name = adv_model_name
        self.adv_model_params = adv_model_params if adv_model_params else {}
        self.adv_model_path = adv_model_path
        self.pattern = pattern
        self.amplitude = amplitude
        self.eps = eps
        self.norm = norm
        self.alpha = alpha
        self.steps = steps

        self.adv_transform = adv_transform
        self.adv_model = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.b_test_set = None
        self.w_test_set = None

    def get_watermarked_train_set(self, train_set):

        if self.watermark_rate <= 0:
            return train_set, train_set

        if self.adv_model is None:
            self._initiate_adv_model(self.adv_model_name, self.adv_model_params, self.adv_model_path)
        self.adv_model = self.adv_model.to(self.device)

        target_adv_tensors, labels_list, poisoned_set = self._get_adv_dataset(
            train_set,
            adv_model=self.adv_model,
            adv_transform=self.adv_transform,
            eps=self.eps,
            norm = self.norm,
            alpha=self.alpha,
            steps=self.steps,
            y_target=self.y_target,
            watermark_rate=self.watermark_rate
        )

        watermarked_train_set = PoisonedDatasetLC(
            image_list=target_adv_tensors,
            label_list=labels_list,
            poisoned_list=poisoned_set,
            pattern=self.pattern,
            amplitude=self.amplitude,
        )

        return train_set, watermarked_train_set

    def get_watermarked_test_set(self, test_set):
        filtered_indices = [i for i, (_, target) in enumerate(test_set) if target != self.y_target]
        self.b_test_set = Subset(test_set, filtered_indices)

        self.w_test_set = PoisonedTestDatasetLC(
            self.b_test_set,
            self.y_target,
            self.pattern
        )

        return self.b_test_set, self.w_test_set

    def get_watermarked_sample(self, img):
        add_trigger = AddTriggerLC(self.pattern, self.amplitude)
        return add_trigger(img)

    def _initiate_adv_model(self, adv_model_name, adv_model_params, adv_model_path):

        model_class = None

        try:
            module_path = "wbench.models"
            module = importlib.import_module(module_path)
            model_class = getattr(module, adv_model_name)
        except (ImportError, AttributeError):

            try:
                module_path = "torchvision.models"
                module = importlib.import_module(module_path)
                model_class = getattr(module, adv_model_name)
            except (ImportError, AttributeError) as e:
                raise ImportError(
                    f"Failed to import model '{adv_model_name}' from either 'wbench.models' or 'torchvision.models'. "
                    f"Please ensure the model name is correct and the module is installed.\n"
                    f"Original error: {e}"
                )


        if not model_class:
            raise AttributeError(f"Model '{adv_model_name}' could not be instantiated.")

        self.adv_model = model_class(**adv_model_params)
        if adv_model_path:
            if os.path.exists(adv_model_path):
                print(f"Loading pre-trained model from {adv_model_path}")
                checkpoint = torch.load(adv_model_path, map_location=self.device)
                self.adv_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                raise FileNotFoundError(f"Pre-trained model path '{adv_model_path}' does not exist.")
        else:
            print("No pre-trained model path provided. Using randomly initialized model.")

    def _get_adv_dataset(self, dataset, adv_model, adv_transform, eps, norm, alpha, steps, y_target, watermark_rate):
        data_loader = DataLoader(
            dataset,
            batch_size=256,
            shuffle=False,
            num_workers=0,
            drop_last=False,
            pin_memory=True
        )


        attacker = utils.PGD(adv_model, eps, norm, alpha, steps, random_start=False)

        attacker.set_return_type("float")

        original_imgs_list = []
        perturbed_imgs_list = []
        targets_list = []

        for batch_img, batch_label in tqdm(data_loader, desc="Generating adversarial examples"):
            processed_imgs = batch_img
            processed_imgs = processed_imgs.to(self.device)
            batch_label = batch_label.to(self.device)


            adv_img = attacker(processed_imgs, batch_label)

            original_imgs_list.append(processed_imgs.cpu())
            perturbed_imgs_list.append(adv_img.cpu())
            targets_list.append(batch_label.cpu())

        original_tensors = torch.cat(original_imgs_list, dim=0)
        perturbed_tensors = torch.cat(perturbed_imgs_list, dim=0)
        target_tensors = torch.cat(targets_list, dim=0)

        psnr_metric = PeakSignalNoiseRatio(data_range=1.0)
        average_psnr = psnr_metric(perturbed_tensors, original_tensors)

        print(f"Average PSNR of perturbed images vs. original by Torch: {average_psnr.item():.2f} dB")

        y_target_index_list = torch.where(target_tensors == y_target)[0].tolist()

        total_target_num = len(y_target_index_list)
        poisoned_num = int(total_target_num * watermark_rate)
        assert poisoned_num >= 0, 'poisoned_num must be non-negative.'

        print(f"Total samples in target class ({y_target}): {total_target_num}")
        print(f"Number of samples to poison: {poisoned_num}")

        random.shuffle(y_target_index_list)
        poisoned_indices = y_target_index_list[:poisoned_num]
        poisoned_set = frozenset(poisoned_indices)

        def tensors_to_pil_list(tensors):
            tensors = tensors.mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
            return [Image.fromarray(img) for img in tensors]

        original_pil_list = tensors_to_pil_list(original_tensors)
        perturbed_pil_list = tensors_to_pil_list(perturbed_tensors)
        labels_list = target_tensors.cpu().tolist()


        psnr_values = [
            peak_signal_noise_ratio(
                np.array(orig_img),
                np.array(pert_img),
                data_range=255
            )
            for orig_img, pert_img in zip(original_pil_list, perturbed_pil_list)
        ]

        average_psnr = np.mean(psnr_values)
        print(f"Average PSNR of perturbed images vs. original by sklearn: {average_psnr:.2f} dB")

        target_adv_pil_list = original_pil_list[:]
        if len(poisoned_set) > 0:
            for idx in poisoned_set:
                target_adv_pil_list[idx] = perturbed_pil_list[idx]

        target_adv_tensors = original_tensors.clone()
        if len(poisoned_set) > 0:
            for idx in poisoned_set:
                target_adv_tensors[idx] = perturbed_tensors[idx]

        return target_adv_tensors, labels_list, poisoned_set

    def audit_model(self, model):
        if self.b_test_set is None or self.w_test_set is None:
            raise ValueError("Benign and watermarked test sets are not initialized.")
        if len(self.b_test_set) != len(self.w_test_set):
            raise ValueError("Benign and watermarked datasets must have the same length.")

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
            for (b_inputs, _), (w_inputs, target_labels) in tqdm(
                zip(benign_loader, watermarked_loader), total=len(benign_loader)
            ):
                b_inputs, w_inputs, target_labels = b_inputs.to(device), w_inputs.to(device), target_labels.to(device)

                b_outputs = model(b_inputs)
                b_probs = torch.nn.functional.softmax(b_outputs, dim=1)
                benign_probabilities.extend(b_probs[torch.arange(len(target_labels)), target_labels].cpu().numpy())
                w_outputs = model(w_inputs)
                w_probs = torch.nn.functional.softmax(w_outputs, dim=1)
                watermarked_probabilities.extend(w_probs[torch.arange(len(target_labels)), target_labels].cpu().numpy())

                predicted = w_outputs.argmax(dim=1)
                poisoned_predicts += (predicted == target_labels).sum().item()
                total_watermark_samples += target_labels.size(0)

        wsr = (
            100.0 * poisoned_predicts / total_watermark_samples
            if total_watermark_samples > 0
            else 0.0
        )

        audit_results = utils.run_statistical_audit(
            benign_probabilities=benign_probabilities,
            watermarked_probabilities=watermarked_probabilities,
            sample_size = 100,
            num_trials = 100,
            alpha = 0.01,
            threshold = 0.9
        )

        judgement = audit_results["judgement"]
        pass_rate = audit_results["pass_rate"]

        print(f"Pass Rate: {pass_rate:.2%} ({audit_results['passed_trials']}/{audit_results['total_trials']} trials passed)")
        print(f"Judgement: The model is likely {'watermarked' if judgement == 'watermarked' else 'benign'}.")

        final_audit_results = {"wsr": wsr, **audit_results}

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
            for (b_inputs, _), (w_inputs, target_labels) in tqdm(
                zip(benign_loader, watermarked_loader), total=len(benign_loader)
            ):
                b_inputs, w_inputs, target_labels = b_inputs.to(device), w_inputs.to(device), target_labels.to(device)

                b_outputs = model(b_inputs)
                b_probs = torch.nn.functional.softmax(b_outputs, dim=1)
                w_outputs = model(w_inputs)
                w_probs = torch.nn.functional.softmax(w_outputs, dim=1)

                benign_probabilities.extend(b_probs[torch.arange(len(target_labels)), target_labels].cpu().numpy())
                watermarked_probabilities.extend(w_probs[torch.arange(len(target_labels)), target_labels].cpu().numpy())

        return np.array(benign_probabilities), np.array(watermarked_probabilities)

    def audit_output(self, b_output, w_output):
        if "sample_results" not in b_output or "sample_results" not in w_output:
            raise ValueError("Inputs must be dictionaries with a 'sample_results' key.")

        b_samples = b_output["sample_results"]
        w_samples = w_output["sample_results"]

        if len(b_samples) != len(w_samples):
            raise ValueError("Benign and watermarked outputs must contain the same number of samples.")

        benign_probabilities = []
        watermarked_probabilities = []
        poisoned_predicts = 0
        total_samples = 0

        for b_sample, w_sample in tqdm(zip(b_samples, w_samples), total=len(b_samples)):
            target_label = w_sample["ground_truth"]
            b_probs = b_sample["probabilities"]
            benign_probabilities.append(b_probs[target_label])
            w_probs = w_sample["probabilities"]
            watermarked_probabilities.append(w_probs[target_label])

            predicted_label = int(np.argmax(w_probs))
            poisoned_predicts += int(predicted_label == target_label)
            total_samples += 1

        wsr = 100.0 * poisoned_predicts / total_samples if total_samples else 0.0

        audit_results = utils.run_statistical_audit(
            benign_probabilities=benign_probabilities,
            watermarked_probabilities=watermarked_probabilities,
            sample_size = 100,
            num_trials = 100,
            alpha = 0.01,
            threshold = 0.9
        )

        judgement = audit_results["judgement"]
        pass_rate = audit_results["pass_rate"]

        print(f"Pass Rate: {pass_rate:.2%} ({audit_results['passed_trials']}/{audit_results['total_trials']} trials passed)")
        print(f"Judgement: The output is likely {'watermarked' if judgement == 'watermarked' else 'benign'}.")

        final_audit_results = {"wsr": wsr, **audit_results}

        return final_audit_results
