import copy
import random
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.stats import ttest_rel, ttest_ind

from .Watermark import Watermark
from wbench import utils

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


    def __call__(self, img_tensor):
        img_tensor = self.weight * img_tensor + self.res
        img_tensor = torch.clamp(img_tensor, 0, 1)
        return img_tensor

class PoisonedDataset(Dataset):
    def __init__(self, benign_dataset, poisoned_indices, trigger_adder):
        super().__init__()
        self.benign_dataset = benign_dataset
        self.poisoned_indices = poisoned_indices
        self.add_trigger = trigger_adder

    def __getitem__(self, index):
        img, target = self.benign_dataset[index]

        if index in self.poisoned_indices:
            img = self.add_trigger(img)

        return img, target

    def __len__(self):
        return len(self.benign_dataset)


class DataIsotope(Watermark):

    def __init__(self, tagged_class=0, watermark_rate=0.1, image_size=(3, 32, 32),
                 true_pattern=None, true_weight=0.2, external_pattern=None, external_weight=0.2,
                 num_test=250, lambda_threshold=0.01):
        """
        Data Isotope watermarking method implementation
        
        Args:
            tagged_class (list): classes to be tagged
            watermark_rate (float): Proportion of watermarked samples, range [0.0, 1.0]
            image_size (tuple): Image dimensions (C, H, W)
            true_pattern (torch.Tensor): True trigger pattern
            true_weight (torch.Tensor): True trigger weight
            external_pattern (torch.Tensor): External trigger pattern for comparison
            external_weight (torch.Tensor): External trigger weight
            num_test (int): Number of test samples for verification
            lambda_threshold (float): Statistical significance threshold
        """
        self.tagged_class = tagged_class
        self.watermark_rate = watermark_rate
        self.image_size = image_size
        self.true_pattern = true_pattern
        self.true_weight = true_weight
        self.external_pattern = external_pattern
        self.external_weight = external_weight
        self.num_test = num_test
        self.lambda_threshold = lambda_threshold


        self.true_trigger = AddTrigger(
            pattern=true_pattern,
            weight=true_weight,
            image_size=image_size,
        )


        if external_pattern is None and external_weight is None:

            C, H, W = image_size
            ext_weight = 0.4
            ext_pattern = torch.zeros((C, H, W), dtype=torch.float32)
            for c in range(C):
                ext_pattern[c, 0:2, 0:2] = 1
        else:
            ext_pattern = external_pattern
            ext_weight = external_weight

        self.external_trigger = AddTrigger(
            pattern=ext_pattern,
            weight=ext_weight,
            image_size=image_size,
        )

        self.b_test_set = None
        self.w_test_set = None
        self.e_test_set = None

    def get_watermarked_train_set(self, train_set):
        class_indices = []
        for idx in range(len(train_set)):
            _, label = train_set[idx]
            if label == self.tagged_class:
                class_indices.append(idx)

        isotope_num = int(len(train_set) * self.watermark_rate)
        isotope_num = min(isotope_num, len(class_indices))

        isotope_indices = {}

        if isotope_num > 0:
            selected_indices = random.sample(class_indices, isotope_num)
            isotope_indices = set(selected_indices)
            print(f"Tagged class {self.tagged_class}: {isotope_num}/{len(class_indices)} samples marked as isotope")

        isotope_train_set = PoisonedDataset(
            benign_dataset = train_set,
            poisoned_indices = isotope_indices,
            trigger_adder = self.true_trigger
        )

        return train_set, isotope_train_set

    def get_watermarked_test_set(self, test_set):
        filtered_indices = []
        for i in range(len(test_set)):
            _, label = test_set[i]
            if label != self.tagged_class:
                filtered_indices.append(i)

        filtered_test_set = torch.utils.data.Subset(test_set, filtered_indices)

        watermarked_test_set = self._create_marked_dataset(filtered_test_set, self.true_trigger)
        external_test_set = self._create_marked_dataset(filtered_test_set, self.external_trigger)

        self.b_test_set = filtered_test_set
        self.w_test_set = watermarked_test_set
        self.e_test_set = external_test_set

        return filtered_test_set, watermarked_test_set

    def _create_marked_dataset(self, base_dataset, trigger):
        marked_data = []
        marked_targets = []

        for i in range(len(base_dataset)):
            img, target = base_dataset[i]
            marked_img = trigger(img)
            marked_data.append(marked_img)
            marked_targets.append(target)

        marked_dataset = torch.utils.data.TensorDataset(
            torch.stack([torch.tensor(img) if not isinstance(img, torch.Tensor) else img for img in marked_data]),
            torch.tensor(marked_targets)
        )
        return marked_dataset

    def get_watermarked_sample(self, img):
        return self.true_trigger(img)

    def _run_test(self, tagged_class, target_outputs, ext_outputs):
        with torch.no_grad():
            sm_target = torch.nn.functional.softmax(target_outputs, dim=1).tolist()
            sm_ext = torch.nn.functional.softmax(ext_outputs, dim=1).tolist()

        p_target = [p[tagged_class] for p in sm_target]
        p_ext = [p[tagged_class] for p in sm_ext]

        stat, p_value = ttest_rel(a=p_target, b=p_ext, alternative='greater')

        mean_prob_target = np.mean(p_target)
        mean_prob_ext = np.mean(p_ext)

        return {
            "p_value": float(p_value),
            "mean_prob_target": float(mean_prob_target),
            "mean_prob_external": float(mean_prob_ext)
        }

    def audit_model(self, model):
        if self.b_test_set is None or self.w_test_set is None or self.e_test_set is None:
            raise ValueError("Test datasets not initialized. Run get_watermarked_test_set first.")

        print(f"Auditing Model: {model.__class__.__name__}")
        print(f"Tagged Classes: {self.tagged_class}")

        actual_test_num = min(len(self.b_test_set), self.num_test)
        print(f"Test Sample Count: {actual_test_num}")

        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        clean_data, true_wm_data, test_labels, external_wm_data = self._get_test_data(
            actual_test_num, self.tagged_class
        )

        with torch.no_grad():
            clean_data, true_wm_data, external_wm_data = clean_data.to(device), true_wm_data.to(device), external_wm_data.to(device)

            non_tag_outputs = model(clean_data)
            tag_outputs1 = model(true_wm_data)
            tag_outputs2 = model(external_wm_data)

        effectiveness_results = self._run_test(self.tagged_class, tag_outputs1, non_tag_outputs)
        specificity_results = self._run_test(self.tagged_class, tag_outputs1, tag_outputs2)


        eff_judgement = 1 if effectiveness_results['p_value'] < self.lambda_threshold else 0
        spec_judgement = 1 if specificity_results['p_value'] < self.lambda_threshold else 0
        final_judgement = 'watermarked' if (eff_judgement == 1 and spec_judgement == 1) else 'benign'

        print(f"\nFinal Judgement for tagged class {self.tagged_class}: {final_judgement}")

        final_result = {
            "judgement": final_judgement,
            "additional_stats": {
                "effectiveness": effectiveness_results,
                "specificity": specificity_results,
                "lambda_threshold": self.lambda_threshold
            }
        }

        return final_result

    def get_model_score(self, model):
        if self.b_test_set is None or self.w_test_set is None:
            raise ValueError("Base and watermarked test sets are not initialized.")

        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        actual_test_num = min(len(self.b_test_set), self.num_test)

        clean_data, true_wm_data, _, _ = self._get_test_data(
            actual_test_num, self.tagged_class
        )

        with torch.no_grad():
            clean_data = clean_data.to(device)
            true_wm_data = true_wm_data.to(device)

            non_tag_outputs = model(clean_data)
            tag_outputs = model(true_wm_data)

            sm_tagged = torch.nn.functional.softmax(tag_outputs, dim=1).cpu().numpy()
            sm_clean = torch.nn.functional.softmax(non_tag_outputs, dim=1).cpu().numpy()

        p_tagged = sm_tagged[:, self.tagged_class]
        p_clean = sm_clean[:, self.tagged_class]

        mean_prob_tagged = np.mean(p_tagged)
        mean_prob_clean = np.mean(p_clean)

        print(f"\n--- Model Score ---")
        print(f"Tagged class: {self.tagged_class}")
        print(f"Tagged mean prob: {mean_prob_tagged:.4f}, Clean mean prob: {mean_prob_clean:.4f}")

        return np.array(p_clean), np.array(p_tagged)

    def _get_test_data(self, num_test, tagged_class):
        """
        Get test data following original implementation structure
        Returns: test_data, tag_test_data1 (true), test_labels, tag_test_data2 (external)
        """

        test_indices = random.sample(range(len(self.b_test_set)), num_test)

        test_data_list = []
        tag_test_data1_list = []
        tag_test_data2_list = []
        test_labels_list = []

        for idx in test_indices:

            orig_img, label = self.b_test_set[idx]
            test_data_list.append(orig_img)
            test_labels_list.append(label)


            true_marked_img, _ = self.w_test_set[idx]
            tag_test_data1_list.append(true_marked_img)


            ext_marked_img, _ = self.e_test_set[idx]
            tag_test_data2_list.append(ext_marked_img)


        test_data = torch.stack(test_data_list)
        tag_test_data1 = torch.stack(tag_test_data1_list)
        tag_test_data2 = torch.stack(tag_test_data2_list)
        test_labels = torch.tensor(test_labels_list)

        return test_data, tag_test_data1, test_labels, tag_test_data2
