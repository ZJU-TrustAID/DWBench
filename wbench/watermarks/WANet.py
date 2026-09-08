import os
import sys
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

import copy
import random
import numpy as np
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from scipy.stats import ttest_rel

from wbench import utils
from wbench.watermarks import Watermark

class AddTriggerWANet(object):
    def __init__(self, trigger_params):
        self.deform_strength = trigger_params.get('deform_strength', 0.5)
        self.grid_rescale = trigger_params.get('grid_rescale', 1)
        self.noise_grid = trigger_params.get('noise_grid')
        self.identity_grid = trigger_params.get('identity_grid')
        self.mode = trigger_params.get('mode', 'attack')

        if self.noise_grid is None or self.identity_grid is None:
            raise ValueError("Missing required parameters in trigger_params")

        self.device = self.noise_grid.device

    def __call__(self, img):
        return self.add_trigger(img)

    def add_trigger(self, img):

        img_tensor = img.unsqueeze(0).to(self.device)
        input_height = img_tensor.shape[2]

        noise_grid_resized = self._resize_grid(self.noise_grid, input_height)
        identity_grid_resized = self._resize_identity_grid(self.identity_grid, input_height)

        grid_temps = (identity_grid_resized + self.deform_strength * noise_grid_resized / input_height) * self.grid_rescale
        grid_temps = torch.clamp(grid_temps, -1, 1)

        if self.mode == 'noise':
            ins = torch.rand(1, input_height, input_height, 2) * 2 - 1
            ins = ins.to(self.device)
            grid_temps = grid_temps + ins / input_height
            grid_temps = torch.clamp(grid_temps, -1, 1)

        img_warped = F.grid_sample(img_tensor, grid_temps, align_corners=True)
        img_warped = torch.clamp(img_warped, 0.0, 1.0)
        img_warped = img_warped.squeeze(0).cpu()

        return img_warped

    def _resize_grid(self, grid, target_height):

        if grid.shape[1] != target_height or grid.shape[2] != target_height:
            resized = F.interpolate(
                grid.permute(0, 3, 1, 2),
                size=(target_height, target_height),
                mode='bicubic',
                align_corners=True
            ).permute(0, 2, 3, 1)
            return resized
        return grid

    def _resize_identity_grid(self, identity_grid, target_height):

        if identity_grid.shape[1] != target_height or identity_grid.shape[2] != target_height:
            array1d = torch.linspace(-1, 1, steps=target_height)
            x, y = torch.meshgrid(array1d, array1d)
            identity_grid_resized = torch.stack((y, x), 2).unsqueeze(0).to(self.device)
            return identity_grid_resized
        return identity_grid


def get_underlying_dataset(dataset: Dataset) -> Dataset:
    while isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    return dataset


class PoisonedDatasetWANet(Dataset):
    def __init__(self, benign_dataset: Dataset, y_target: int, watermark_rate: float, noise_rate: float, trigger_params: dict):
        super().__init__()
        self.benign_dataset = benign_dataset
        self.y_target = y_target

        attack_params = trigger_params.copy()
        attack_params['mode'] = 'attack'
        self.add_trigger_attack = AddTriggerWANet(attack_params)

        noise_params = trigger_params.copy()
        noise_params['mode'] = 'noise'
        self.add_trigger_noise = AddTriggerWANet(noise_params)

        total_num = len(self.benign_dataset)
        attack_num = int(total_num * watermark_rate)
        noise_num = int(total_num * noise_rate)

        if not (attack_num >= 0 and noise_num >= 0):
            raise ValueError("Number of poisoned samples must be non-negative.")
        if not (attack_num + noise_num <= total_num):
            raise ValueError("Total number of poisoned samples cannot exceed dataset size.")

        indices = list(range(total_num))
        random.shuffle(indices)

        self.attack_indices = set(indices[:attack_num])
        self.noise_indices = set(indices[attack_num : attack_num + noise_num])

    def __getitem__(self, index: int) -> tuple:
        img, target = self.benign_dataset[index]

        if index in self.attack_indices:
            img = self.add_trigger_attack(img)
            target = self.y_target
        elif index in self.noise_indices:
            img = self.add_trigger_noise(img)

        return img, target

    def __len__(self) -> int:
        return len(self.benign_dataset)


class WANet(Watermark):
    def __init__(self, watermark_rate=0.1, y_target=0, noise_rate=0.05,
                 deform_strength=0.5, noise_grid_size=4, grid_rescale=1,
                 image_size=(3, 32, 32),
                 save_ins_path=None,
                 load_ins_path=None,
                ):
        self.watermark_rate = watermark_rate
        self.noise_rate = noise_rate
        self.y_target = y_target
        self.deform_strength = deform_strength
        self.noise_grid_size = noise_grid_size
        self.grid_rescale = grid_rescale
        self.image_size = image_size
        self.save_ins_path = save_ins_path
        self.load_ins_path = load_ins_path

        self.input_height = image_size[1] if len(image_size) > 1 else 32
        self.input_width = image_size[2] if len(image_size) > 2 else 32

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._init_grids()

        self.trigger_params = {
            'deform_strength': self.deform_strength,
            'grid_rescale': self.grid_rescale,
            'noise_grid': self.noise_grid,
            'identity_grid': self.identity_grid
        }

        self.add_trigger = AddTriggerWANet(self.trigger_params)

        self.b_test_set = None
        self.w_test_set = None

    def _init_grids(self):
        if self.load_ins_path is not None:
            print(f"Loading pre-saved 'ins' tensor from: {self.load_ins_path}")
            try:

                ins = torch.load(self.load_ins_path, map_location=self.device)
            except FileNotFoundError:
                raise FileNotFoundError(f"Error: The file at {self.load_ins_path} was not found. Please check the path.")
            except Exception as e:
                raise RuntimeError(f"An error occurred while loading the tensor: {e}")
        else:

            print("Generating a new random 'ins' tensor.")
            ins = torch.rand(1, 2, self.noise_grid_size, self.noise_grid_size, device=self.device) * 2 - 1
            ins = ins / torch.mean(torch.abs(ins))


            if self.save_ins_path is not None:
                save_dir = Path(self.save_ins_path).parent
                save_dir.mkdir(parents=True, exist_ok=True)
                print(f"Saving the newly generated 'ins' tensor to: {self.save_ins_path}")
                torch.save(ins, self.save_ins_path)

        self.noise_grid = (
            F.interpolate(ins, size=self.input_height, mode='bicubic', align_corners=True)
            .permute(0, 2, 3, 1)
            .to(self.device)
        )
        array1d = torch.linspace(-1, 1, steps=self.input_height, device=self.device)
        x, y = torch.meshgrid(array1d, array1d, indexing='ij')
        self.identity_grid = torch.stack((y, x), 2).unsqueeze(0)

    def get_watermarked_train_set(self, train_set):
        return train_set, PoisonedDatasetWANet(
            train_set,
            self.y_target,
            self.watermark_rate,
            self.noise_rate,
            self.trigger_params
        )

    def get_watermarked_test_set(self, test_set):
        filtered_indices = [i for i, (_, target) in enumerate(test_set) if target != self.y_target]
        base_test_set = torch.utils.data.Subset(test_set, filtered_indices)
        self.b_test_set = base_test_set
        self.w_test_set = PoisonedDatasetWANet(
            base_test_set,
            self.y_target,
            1.0,
            0.0,
            self.trigger_params
        )
        return self.b_test_set, self.w_test_set

    def get_watermarked_sample(self, img):
        return self.add_trigger(img)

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
                benign_probabilities.extend(b_probs[torch.arange(len(target_labels)), target_labels].cpu().numpy())

                w_outputs = model(w_inputs)
                w_probs = torch.nn.functional.softmax(w_outputs, dim=1)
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
