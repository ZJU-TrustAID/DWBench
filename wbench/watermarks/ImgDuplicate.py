import torch
import math
import random
import numpy as np
import os
import copy
import importlib
from torch import nn
from torchvision import models, transforms
from PIL import Image
from scipy.stats import stats
from scipy.special import betaln
from typing import Tuple, Dict, Any, List, Optional
from tqdm import tqdm

from .Watermark import Watermark

def _tight_chernoff_bound(tau: int, N: int) -> float:
    if tau <= N / 2 or N == 0:
        return 1.0
    val = math.exp(tau * 2 / N - 1) / ((tau * 2 / N) ** (tau * 2 / N))
    return val ** (N / 2)


def _find_tau(p: float, N: int) -> int:
    if N == 0:
        return 1
    tau_a = N // 2
    tau_b = N

    while tau_b - tau_a > 1:
        mid = (tau_a + tau_b) // 2
        if _tight_chernoff_bound(mid, N) > p:
            tau_a = mid
        else:
            tau_b = mid

    if _tight_chernoff_bound(tau_b, N) > p:
        return N + 1

    return tau_b


def _dirichlet_multinomial_pmf(x: np.ndarray, n: np.ndarray, a: np.ndarray, log_scale: bool = True) -> np.ndarray:
    """PMF of a Dirichlet-multinomial distribution."""
    np.seterr(divide='ignore', invalid='ignore')
    x = np.array(x)
    a = np.array(a)
    n = np.array(n)

    sum_a = a.sum(axis=0)
    valid_obs = (x >= 0).prod(axis=0)

    if log_scale:
        log_constant = np.log(n) + betaln(sum_a, n)
        summands = np.log(x) + betaln(a, x)
        summands[x == 0] = 0
        log_product = summands.sum(axis=0)
        log_pmf = np.array(log_constant - log_product)
        log_pmf[valid_obs == 0] = -math.inf
        sum_of_abs_x = np.abs(x).sum(axis=0)
        log_pmf[n == 0] = np.log(sum_of_abs_x[n == 0] == 0)
        return log_pmf
    else:
        pass


def _DMHG_martingale(x: np.ndarray, DM_alpha: List[float], T_null: List[int]) -> np.ndarray:
    T_null = np.array(T_null)[:, None]
    x = np.array(x)
    if x.ndim == 1:
        x = x[:, None]

    N = np.sum(T_null)
    n = x.sum(axis=0)
    t = n.cumsum()
    S_t = x.cumsum(axis=1)
    DM_alpha = np.array(DM_alpha)[:, None]

    N_t = N - t
    DM_alpha_t = DM_alpha + S_t

    log_prior_0 = _dirichlet_multinomial_pmf(T_null, np.array([N]), DM_alpha, log_scale=True)
    log_posterior_0t = _dirichlet_multinomial_pmf(T_null - S_t, N_t, DM_alpha_t, log_scale=True)

    log_M_t = log_prior_0 - log_posterior_0t
    log_M_t = np.float128(log_M_t)
    return np.exp(log_M_t)


def _BBHG_confseq(x: List[int], N: int, BB_alpha: float = 1.0, BB_beta: float = 1.0, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    if not x:
        return np.array([]), np.array([])

    x = np.array(x)
    n = np.ones_like(x)
    S_t = np.cumsum(x)
    t = np.cumsum(n)

    possible_m = np.arange(0, N + 1) / N
    mart_mtx = np.zeros((len(possible_m), len(x)))

    for i, m in enumerate(possible_m):
        T_null = [int(round(N * m)), N - int(round(N * m))]
        mart_mtx[i, :] = _DMHG_martingale(np.vstack((x, n - x)), [BB_alpha, BB_beta], T_null)

    lower = np.zeros(len(x))
    upper = np.repeat(N, len(x))

    for j in range(len(x)):
        where_in_cs = np.where(mart_mtx[:, j] < 1 / alpha)[0]
        if len(where_in_cs) > 0:
            lower[j] = possible_m[where_in_cs[0]] * N
            upper[j] = possible_m[where_in_cs[-1]] * N
        else:
            mu_hat = S_t[j]
            lower[j], upper[j] = mu_hat, mu_hat

    l_logical = S_t
    u_logical = N - (t - S_t)
    lower = np.maximum(lower, l_logical)
    upper = np.minimum(upper, u_logical)

    return np.maximum.accumulate(lower), np.minimum.accumulate(upper)


class _WrappedWatermarkedSet(torch.utils.data.Dataset):
    def __init__(self, original_dataset, modification_map):
        self.original_dataset = original_dataset
        self.modification_map = modification_map

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, index):
        if index in self.modification_map:
            img, label = self.modification_map[index]
            if img.dim() == 4 and img.shape[0] == 1:
                img = img.squeeze(0)
            return img, label
        else:
            return self.original_dataset[index]

class ImgDuplicate(Watermark):

    def __init__(self,
                 owner_data_rate: float,
                 feature_extractor_config: Dict[str, Any],
                 epsilon: int = 10,
                 marking_epochs: int = 90,
                 feature_extractor_input_size: Tuple[int, int] = (224, 224),
                 p_value: float = 0.05,
                 K_mi: int = 16,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 save_twins_path: Optional[str] = None,
                 scores_save_path: Optional[str] = None,
                 lambda_ft_l2: float = 0.0,
                 lambda_l2_img: float = 0.0,
                 normalizer = None,
                 marking_batch_size: int = 512,
                 marking_num_workers: int = 0
                ):
        self.owner_data_rate = owner_data_rate
        self.epsilon = epsilon
        self.marking_epochs = marking_epochs
        self.feature_extractor_input_size = feature_extractor_input_size
        self.p_value = p_value
        self.alpha = p_value / 2.0
        self.K_mi = K_mi
        self.device = torch.device(device)
        self.save_twins_path = save_twins_path
        self.scores_save_path = scores_save_path
        self.lambda_ft_l2 = lambda_ft_l2
        self.lambda_l2_img = lambda_l2_img

        self.marking_batch_size = marking_batch_size
        self.marking_num_workers = marking_num_workers

        self.normalizer = normalizer
        if normalizer:
            self.mean = torch.tensor(normalizer.mean, device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor(normalizer.std, device=self.device).view(1, 3, 1, 1)
        else:
            self.mean = torch.tensor([0.0, 0.0, 0.0], device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor([1.0, 1.0, 1.0], device=self.device).view(1, 3, 1, 1)


        self.watermark_info: Dict[int, Dict[str, Any]] = {}
        self.owner_indices: List[int] = []

        self.published_scores_map: Dict[int, float] = {}
        self.hidden_scores_map: Dict[int, float] = {}

        self.originals_dataset_slice: Optional[torch.utils.data.Dataset] = None
        self.published_audit_dataset: Optional[torch.utils.data.Dataset] = None
        self.hidden_audit_dataset: Optional[torch.utils.data.Dataset] = None

        self._scores_model_id: Optional[int] = None

        self.feature_extractor = self._instantiate_feature_extractor(feature_extractor_config)
        self.feature_extractor.to(self.device)
        self.feature_extractor.eval()

    def _instantiate_feature_extractor(self, config: Dict[str, Any]) -> nn.Module:
        """Private helper to load and prepare the feature extractor."""
        model_name = config.get('name')
        model_args = config.get('args', {})
        model_path = config.get('path')

        if not model_name:
            raise ValueError("Feature extractor 'name' must be specified in config.")

        model_class = None
        try:
            module = importlib.import_module('torchvision.models')
            model_class = getattr(module, model_name)
        except (ImportError, AttributeError):
            try:
                module = importlib.import_module('wbench.models')
                model_class = getattr(module, model_name)
            except (ImportError, AttributeError):
                 raise ImportError(f"Model '{model_name}' not found in 'torchvision.models' or 'wbench.models'.")

        extractor = model_class(**model_args)

        if model_path and os.path.exists(model_path):
            ckpt = torch.load(model_path, map_location=self.device)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            extractor.load_state_dict(state_dict)
            print(f"Loaded feature extractor state from {model_path}")


        if hasattr(extractor, 'fc'):
            extractor.fc = nn.Identity()
        elif hasattr(extractor, 'classifier') and isinstance(extractor.classifier, (nn.Linear, nn.Sequential)):
            if isinstance(extractor.classifier, nn.Sequential):
                 extractor.classifier = nn.Sequential(*list(extractor.classifier.children())[:-1])
            else:
                 extractor.classifier = nn.Identity()

        print(f"Instantiated feature extractor: {model_name}")
        return extractor

    def _generate_twin_images_batched(self, image_batch_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Takes a BATCH of raw image tensors [B, C, H, W] and returns two 'twin' versions.
        This is the batched (parallelized) version of _generate_twin_images.
        """

        temp_transform = transforms.Compose([
            transforms.Resize(self.feature_extractor_input_size, antialias=True),
        ])

        img_orig_tensor = image_batch_tensor.to(self.device)
        processed_tensor = (temp_transform(img_orig_tensor) - self.mean) / self.std

        with torch.no_grad():
            ft_orig = self.feature_extractor(processed_tensor).detach()


        delta = torch.randn_like(processed_tensor, requires_grad=True, device=self.device)
        delta.data = (delta.data * self.epsilon) / (255.0 * self.std)

        optimizer = torch.optim.SGD([delta], lr=1.0)

        for _ in range(self.marking_epochs):
            aug_img1 = processed_tensor + delta
            aug_img2 = processed_tensor - delta

            ft1 = self.feature_extractor(aug_img1)
            ft2 = self.feature_extractor(aug_img2)
            loss_ft = -torch.norm(ft1 - ft2, p=2, dim=1).sum()
            loss_ft_l2 = self.lambda_ft_l2 * torch.norm(ft1 - ft_orig, p=2, dim=1).sum()
            loss_norm = self.lambda_l2_img * (torch.norm(delta)**2)
            loss = loss_ft + loss_norm + loss_ft_l2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                pixel_delta = delta.data * self.std * 255.0
                pixel_delta.clamp_(-self.epsilon, self.epsilon)
                delta.data = pixel_delta / (255.0 * self.std)

        with torch.no_grad():
            twin1 = ((processed_tensor + delta) * self.std + self.mean).clamp(0, 1)
            twin2 = ((processed_tensor - delta) * self.std + self.mean).clamp(0, 1)


        return twin1.cpu(), twin2.cpu()

    def _save_twin_images(self):
        if not self.save_twins_path or not self.watermark_info:
            return

        print(f"Saving {len(self.watermark_info)} twin pairs to {self.save_twins_path}...")

        pub_path = os.path.join(self.save_twins_path, 'published')
        hid_path = os.path.join(self.save_twins_path, 'hidden')
        os.makedirs(pub_path, exist_ok=True)
        os.makedirs(hid_path, exist_ok=True)

        to_pil = transforms.ToPILImage()

        for original_idx, info in tqdm(self.watermark_info.items(), desc="Saving Images"):
            label = info['label']
            filename = f"idx_{original_idx}_label_{label}.png"

            pub_img_pil = to_pil(info['published'])
            hid_img_pil = to_pil(info['hidden'])

            pub_img_pil.save(os.path.join(pub_path, filename))
            hid_img_pil.save(os.path.join(hid_path, filename))

        print("Finished saving twin images.")

    def get_watermarked_train_set(self, train_set: torch.utils.data.Dataset) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
        total_len = len(train_set)
        owner_len = int(total_len * self.owner_data_rate)

        all_indices = list(range(total_len))
        self.owner_indices = sorted(random.sample(all_indices, owner_len))

        modification_map = {}

        owner_dataset = torch.utils.data.Subset(train_set, self.owner_indices)

        owner_loader = torch.utils.data.DataLoader(
            owner_dataset,
            batch_size=self.marking_batch_size,
            shuffle=False,
            num_workers=self.marking_num_workers,
            pin_memory=True
        )

        processed_count = 0
        for batch_data in tqdm(owner_loader, desc="Marking Data Batches"):
            img_batch, label_batch = batch_data
            twin1_batch, twin2_batch = self._generate_twin_images_batched(img_batch)
            current_batch_size = img_batch.shape[0]
            for i in range(current_batch_size):
                original_idx = self.owner_indices[processed_count]
                label = label_batch[i].item()

                twin1 = twin1_batch[i]
                twin2 = twin2_batch[i]

                if random.choice([True, False]):
                    published_img, hidden_img = twin1, twin2
                else:
                    published_img, hidden_img = twin2, twin1

                self.watermark_info[original_idx] = {'published': published_img, 'hidden': hidden_img, 'label': label}
                modification_map[original_idx] = (published_img, label)

                processed_count += 1

        watermarked_train_set = _WrappedWatermarkedSet(train_set, modification_map)

        if self.save_twins_path:
            self._save_twin_images()

        originals_list = []
        published_list = []
        hidden_list = []
        labels_list = []

        for original_idx, info in sorted(self.watermark_info.items()):
            original_img_tensor, _ = train_set[original_idx]
            originals_list.append(original_img_tensor)

            published_list.append(info['published'])
            hidden_list.append(info['hidden'])

            labels_list.append(info['label'])

        self.originals_dataset_slice = torch.utils.data.TensorDataset(
            torch.stack(originals_list),
            torch.tensor(labels_list)
        )
        self.published_audit_dataset = torch.utils.data.TensorDataset(
            torch.stack(published_list),
            torch.tensor(labels_list)
        )
        self.hidden_audit_dataset = torch.utils.data.TensorDataset(
            torch.stack(hidden_list),
            torch.tensor(labels_list)
        )

        return train_set, watermarked_train_set

    def get_watermarked_test_set(self, test_set: torch.utils.data.Dataset) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
        if self.originals_dataset_slice is None or self.published_audit_dataset is None:
            raise ValueError("The datasets for comparison have not been generated yet. Please run get_watermarked_train_set first.")

        return self.originals_dataset_slice, self.published_audit_dataset

    def get_watermarked_sample(self, img: Any) -> torch.Tensor:
        if not isinstance(img, torch.Tensor):
            img = transforms.ToTensor()(img)
        twin1, _ = self._generate_twin_images(img)
        return twin1

    def _score_function(self, model: nn.Module, image_tensor: torch.Tensor, ground_truth_label: int) -> float:
        model.eval()
        try:
            num_classes = list(model.modules())[-1].out_features
        except:
             raise AttributeError("Could not determine number of classes from model's last layer.")

        aug = transforms.RandomResizedCrop(size=image_tensor.shape[-2:], scale=(0.8, 1.0), antialias=True)
        accumulated_outputs = torch.zeros(1, num_classes, device=self.device)

        with torch.no_grad():
            for _ in range(self.K_mi):
                aug_img = aug(image_tensor.to(self.device))
                logits = model(aug_img.unsqueeze(0))
                accumulated_outputs += nn.functional.softmax(logits, dim=1)

        avg_probs = (accumulated_outputs / self.K_mi).cpu().numpy()[0]

        label_idx = int(ground_truth_label)
        score = (1 - avg_probs[label_idx]) * np.log(avg_probs[label_idx] + 1e-9)
        for i in range(num_classes):
            if i != label_idx:
                score += avg_probs[i] * np.log(1 - avg_probs[i] + 1e-9)

        return score

    def _score_function_batched(self, model: nn.Module, image_batch: torch.Tensor, label_batch: torch.Tensor) -> np.ndarray:
        model.eval()
        try:
            num_classes = list(model.modules())[-1].out_features
        except:
            raise AttributeError("Could not determine number of classes from model's last layer.")

        batch_size = image_batch.shape[0]
        aug = transforms.RandomResizedCrop(size=image_batch.shape[-2:], scale=(0.8, 1.0), antialias=True)
        accumulated_outputs = torch.zeros(batch_size, num_classes, device=self.device)

        with torch.no_grad():
            for _ in range(self.K_mi):
                aug_batch = aug(image_batch.to(self.device))
                logits = model(aug_batch)
                accumulated_outputs += nn.functional.softmax(logits, dim=1)

        avg_probs = (accumulated_outputs / self.K_mi).cpu().numpy()

        label_indices = label_batch.cpu().numpy().astype(int)
        batch_indices = np.arange(batch_size)
        prob_at_label = avg_probs[batch_indices, label_indices]
        score_part1 = (1 - prob_at_label) * np.log(prob_at_label + 1e-9)
        probs_not_at_label = np.copy(avg_probs)
        probs_not_at_label[batch_indices, label_indices] = 0.0
        score_part2 = (probs_not_at_label * np.log(1 - probs_not_at_label + 1e-9)).sum(axis=1)
        scores = score_part1 + score_part2
        return scores

    def _compute_all_scores(self, model: nn.Module):
        if self.published_audit_dataset is None or self.hidden_audit_dataset is None:
            raise ValueError("The datasets for auditing have not been generated yet. Please run get_watermarked_train_set first.")

        current_model_id = id(model)
        if self.published_scores_map and self._scores_model_id == current_model_id:
            return

        self.published_scores_map.clear()
        self.hidden_scores_map.clear()
        self._scores_model_id = current_model_id

        pub_loader = torch.utils.data.DataLoader(
            self.published_audit_dataset,
            batch_size=self.marking_batch_size,
            shuffle=False,
            num_workers=self.marking_num_workers
        )
        hid_loader = torch.utils.data.DataLoader(
            self.hidden_audit_dataset,
            batch_size=self.marking_batch_size,
            shuffle=False,
            num_workers=self.marking_num_workers
        )

        all_pub_scores = []
        all_hid_scores = []

        print(f"Calculating scores for {len(self.published_audit_dataset)} pairs (in batches)")
        model.to(self.device)
        for (pub_batch, label_batch), (hid_batch, _) in tqdm(zip(pub_loader, hid_loader), total=len(pub_loader), desc="Calculating Scores"):

            pub_scores_batch = self._score_function_batched(model, pub_batch, label_batch)
            hid_scores_batch = self._score_function_batched(model, hid_batch, label_batch)

            all_pub_scores.extend(pub_scores_batch)
            all_hid_scores.extend(hid_scores_batch)


        for i in range(len(all_pub_scores)):
            self.published_scores_map[i] = all_pub_scores[i]
            self.hidden_scores_map[i] = all_hid_scores[i]

    def audit_model(self, model: nn.Module) -> Dict[str, Any]:

        self._compute_all_scores(model)

        num_pairs = len(self.published_audit_dataset)
        tau = _find_tau(self.alpha, num_pairs)
        total_queries = num_pairs * self.K_mi * 2

        indices = list(range(num_pairs))
        random.shuffle(indices)

        sequences = []
        print(f"Collecting {num_pairs} comparison results")
        for idx in indices:
            score_pub = self.published_scores_map[idx]
            score_hid = self.hidden_scores_map[idx]
            success = 1 if score_pub > score_hid else (random.choice([0, 1]) if score_pub == score_hid else 0)
            sequences.append(success)

        print("Running statistical test (BBHG confseq)")
        lower_bounds, _ = _BBHG_confseq(sequences, num_pairs, alpha=self.alpha)

        detected = False
        checked_pairs = 0
        final_lower_bound = 0.0

        if len(lower_bounds) > 0:
            final_lower_bound = lower_bounds[-1]
            for t, bound in enumerate(lower_bounds):
                checked_pairs = t + 1
                if bound >= tau:
                    detected = True
                    break

        return {
            "p_value": self.p_value,
            "judgement": "watermarked" if detected else "benign",
            "queries_needed": total_queries,
            "pairs_checked_for_decision": checked_pairs,
            "total_pairs": num_pairs,
            "threshold_tau": tau,
            "final_lower_bound": final_lower_bound
        }

    def get_model_score(self, model: nn.Module) -> Tuple[List[float], List[float]]:

        self._compute_all_scores(model)

        num_pairs = len(self.published_audit_dataset)

        print("Building score lists from pre-computed scores...")
        published_scores = [self.published_scores_map[i] for i in range(num_pairs)]
        hidden_scores = [self.hidden_scores_map[i] for i in range(num_pairs)]

        return np.array(hidden_scores), np.array(published_scores)