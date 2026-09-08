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

import importlib
import os

from .Watermark import Watermark
from wbench import utils

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def pgd_attack(model, images, ground_label, eps=16/255, alpha=4/255, iters=40):
    model.eval()
    loss = torch.nn.CrossEntropyLoss()
    images = images.to(device)
    ori_image = images
    ground_label = ground_label.to(device).type(torch.long)
    ori_images = images.data
    for i in range(iters):
        images.requires_grad = True
        outputs = model(images)

        model.zero_grad()
        cost = loss(outputs, ground_label)
        cost.backward()

        adv_images = images + alpha * images.grad.sign()
        eta = torch.clamp(adv_images - ori_images, min=-eps, max=eps)
        images = torch.clamp(ori_images + eta, min=0, max=1).detach_()
    return images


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
        self.res = self.res.to(device)


    def __call__(self, img_tensor):
        img_tensor = img_tensor.to(device)
        img_tensor = self.weight * img_tensor + self.res
        img_tensor = torch.clamp(img_tensor, 0, 1)
        return img_tensor.to('cpu')

class PoisonedDataset(Dataset):
    def __init__(self, benign_dataset, poisoned_indices, pgd_dataset, pattern, weight, image_size):
        super().__init__()
        self.poisoned_indices_set = set(poisoned_indices)
        self.benign_dataset = benign_dataset
        self.pgd_dataset = pgd_dataset
        self.pattern = pattern
        self.weight = weight
        self.image_size = image_size


        self.add_trigger = AddTrigger(pattern, weight, image_size)


        self.index_mapping = {}
        for pgd_counter, original_index in enumerate(poisoned_indices):
            self.index_mapping[original_index] = pgd_counter

    def __getitem__(self, index):
        img, target = self.benign_dataset[index]

        if index in self.poisoned_indices_set:
            pgd_index = self.index_mapping[index]
            adv_img = self.pgd_dataset[pgd_index]
            img = self.add_trigger(adv_img)

            if target != self.y_target:
                print("Warning: target label does not match y_target in poisoned dataset.")

        return img, target

    def __len__(self):
        return len(self.benign_dataset)

class PatchedDataset(Dataset):
    def __init__(self, y_target, benign_dataset, pattern, weight, image_size):
        super().__init__()
        self.y_target = y_target
        self.benign_dataset = benign_dataset
        self.pattern = pattern
        self.weight = weight
        self.image_size = image_size


        self.add_trigger = AddTrigger(pattern, weight, image_size)

    def __getitem__(self, index):
        img, _ = self.benign_dataset[index]
        img = self.add_trigger(img)
        target = self.y_target

        return img, target

    def __len__(self):
        return len(self.benign_dataset)

class DYTMark(Watermark):
    def __init__(self,
                 y_target=0,
                 watermark_rate=0.1,
                 adv_model_name="resnet18",
                 adv_model_params={ "num_classes": 10 },
                 adv_model_path=None,
                 pgd_steps=40,
                 pgd_eps=16./255,
                 image_size = (3, 32, 32),
                 pattern = None,
                 weight = 0.2,
                 ):
        self.y_target = y_target
        self.watermark_rate = watermark_rate
        self.adv_model_name = adv_model_name
        self.adv_model_params = adv_model_params
        self.adv_model_path = adv_model_path
        self.pgd_steps = pgd_steps
        self.pgd_eps=pgd_eps
        self.image_size = image_size
        self.pattern = pattern
        self.weight = weight

        self.add_trigger = AddTrigger(pattern, weight, image_size)

        self.b_test_set = None
        self.w_test_set = None

        self._initiate_adv_model(self.adv_model_name, self.adv_model_params, self.adv_model_path)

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

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.adv_model = model_class(**adv_model_params)
        self.adv_model.to(self.device)


        if adv_model_path:
            if os.path.exists(adv_model_path):
                print(f"Loading pre-trained model from {adv_model_path}")
                checkpoint = torch.load(adv_model_path, map_location=self.device)
                self.adv_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                raise FileNotFoundError(f"Pre-trained model path '{adv_model_path}' does not exist.")
        else:
            print("No pre-trained model path provided. Using randomly initialized model.")


    def get_watermarked_train_set(self, train_set):
        total_num = len(train_set)
        target_class_indices = [i for i, (_, label) in enumerate(train_set) if label == self.y_target]
        target_class_num = len(target_class_indices)
        poisoned_num = int(total_num * self.watermark_rate)

        if poisoned_num > target_class_num:
            poisoned_num = target_class_num
            print(f"Warning: poisoned num is larger than target class num, set poisoned num to {target_class_num}")

        poisoned_indices = random.sample(target_class_indices, poisoned_num)

        poison_subset = torch.utils.data.Subset(train_set, poisoned_indices)

        batch_size = 512
        poison_loader = DataLoader(poison_subset, batch_size=batch_size, shuffle=False)
        pgd_dataset = []

        print("Generating adversarial examples for poisoned samples")
        for imgs, labels in tqdm(poison_loader):
            imgs = imgs.to(self.device)
            labels = labels.to(self.device)
            adv_imgs_batch = pgd_attack(self.adv_model, imgs, labels, eps=self.pgd_eps, alpha=4/255, iters=self.pgd_steps)
            pgd_dataset.extend(list(torch.unbind(adv_imgs_batch.cpu(), dim=0)))

        poisoned_dataset = PoisonedDataset(train_set, poisoned_indices, pgd_dataset,
                                          self.pattern, self.weight, self.image_size)
        poisoned_dataset.y_target = self.y_target

        return train_set, poisoned_dataset

    def get_watermarked_test_set(self, test_set):
        patched_dataset = PatchedDataset(self.y_target, test_set, self.pattern, self.weight, self.image_size)

        self.b_test_set = test_set
        self.w_test_set = patched_dataset

        return test_set, patched_dataset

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

        print("Collecting model predictions...")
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

        watermarked_probs_np = np.array(watermarked_probabilities)
        benign_probs_np = np.array(benign_probabilities)
        t_stat, p_value = ttest_rel(benign_probs_np, watermarked_probs_np, alternative='less')

        local_judgement = audit_results["judgement"]
        local_pass_rate = audit_results["pass_rate"]
        judgement = 'watermarked' if p_value < 0.01 else 'benign'

        print("\nLocal Audit Results (Test)")
        print(f"Pass Rate: {local_pass_rate:.2%} ({audit_results['passed_trials']}/{audit_results['total_trials']} trials passed)")
        print(f"Judgement: The model is likely {'watermarked' if local_judgement == 'watermarked' else 'benign'}.")

        final_audit_results = {"judgement": judgement, "additional_stats":{"wsr": float(wsr), "p_value": float(p_value), "t_stat": float(t_stat), **audit_results}}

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

        print("Collecting model predictions...")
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

    def get_watermarked_sample(self, img):
        pass

