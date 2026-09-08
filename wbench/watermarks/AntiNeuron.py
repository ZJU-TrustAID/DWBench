import copy
import math
import numpy as np
from tqdm import tqdm
from PIL import Image
from scipy.stats import ttest_rel
from typing import Tuple, Dict, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from .Watermark import Watermark
from wbench import utils


class LinearColorTransform:
    """
    Linear Color Transformation (LCT) for Anti-Neuron Watermarking.
    
    Implements the YIQ color space transformation with hue rotation
    as described in the Anti-Neuron paper.
    """

    def __init__(self, hue_key: float, yiq_matrix: Optional[torch.Tensor] = None):
        """
        Initialize LCT with a specific hue key.
        
        Args:
            hue_key (float): Hue rotation angle in degrees
            yiq_matrix (torch.Tensor, optional): Custom YIQ transformation matrix.
                If None, uses the default matrix from the paper.
        """
        self.hue_key = hue_key


        if yiq_matrix is None:
            self.M_YIQ = torch.FloatTensor([
                [0.299, 0.587, 0.114],
                [0.596, -0.275, -0.321],
                [0.212, -0.523, 0.311]
            ])
        else:
            self.M_YIQ = yiq_matrix.clone()


        theta = self.hue_key * math.pi / 180.0
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)

        self.T_hue = torch.FloatTensor([
            [1, 0, 0],
            [0, cos_theta, -sin_theta],
            [0, sin_theta, cos_theta]
        ])


        M_YIQ_inv = torch.inverse(self.M_YIQ)
        self.transform_matrix = torch.mm(torch.mm(M_YIQ_inv, self.T_hue), self.M_YIQ)

    def __call__(self, img):
        """
        Apply LCT watermark to an image.
        
        Args:
            img: Input image (PIL.Image, numpy.ndarray, or torch.Tensor)
            
        Returns:
            Watermarked image (same type as input)
        """

        img_tensor = img


        original_shape = img_tensor.shape
        img_flat = img_tensor.view(3, -1)


        watermarked_flat = torch.mm(self.transform_matrix, img_flat)
        watermarked_tensor = watermarked_flat.view(original_shape)


        watermarked_tensor = torch.clamp(watermarked_tensor, 0, 1)


        return watermarked_tensor


class AntiNeuronDataset(Dataset):
    """
    Dataset wrapper that applies watermark to selected samples.
    
    This implements the selective watermarking strategy from the Anti-Neuron paper,
    where only a subset of samples are watermarked.
    """

    def __init__(self, original_dataset, watermark_indices, hue_key: float, yiq_matrix: Optional[torch.Tensor] = None):
        """
        Initialize watermarked dataset.
        
        Args:
            original_dataset: Original dataset
            watermark_indices: Set of indices to watermark
            hue_key: Hue rotation key for LCT
            yiq_matrix: Custom YIQ transformation matrix (optional)
        """
        self.original_dataset = original_dataset
        self.watermark_indices = set(watermark_indices)
        self.hue_key = hue_key

        self.lct_transform = LinearColorTransform(hue_key, yiq_matrix)

    def __getitem__(self, index):

        img, target = self.original_dataset[index]

        if index in self.watermark_indices:
            img = self.lct_transform(img)

        return img, target

    def __len__(self):
        return len(self.original_dataset)


class AntiNeuron(Watermark):

    def __init__(self,
                 watermark_rate: float = 0.1,
                 hue_key: float = 30.0,
                 yiq_matrix: Optional[torch.Tensor] = None,
                 signature_space_size: int = 30,
                 recovery_subset_size: int = 100,
                 determined: bool = False):
        """
        Initialize Anti-Neuron watermark.
        
        Args:
            watermark_rate: Proportion of samples to watermark [0.0, 1.0]
            hue_key: Hue rotation angle in degrees (private signature)
            yiq_matrix: Custom YIQ transformation matrix. If None, uses default matrix.
            signature_space_size: Size of signature space (for verification)
            recovery_subset_size: Number of samples used for signature recovery
            determined: Whether watermark indices are determined
        """        
        self.watermark_rate = watermark_rate
        self.hue_key = hue_key
        self.yiq_matrix = yiq_matrix
        self.signature_space_size = signature_space_size
        self.recovery_subset_size = recovery_subset_size
        self.determined = determined


        self.lct_transform = LinearColorTransform(hue_key, yiq_matrix)

        self.watermark_indices = None
        self.watermarked_samples_subset = None
        self.original_test_set = None
        self.watermarked_test_set = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_watermarked_train_set(self, train_set) -> Tuple:
        print(f"Watermark rate: {self.watermark_rate}")
        print(f"Hue key: {self.hue_key} degrees")
        print(f"YIQ matrix: {'Custom' if self.yiq_matrix is not None else 'Default'}")

        total_samples = len(train_set)
        num_watermark = int(total_samples * self.watermark_rate)

        if num_watermark == 0:
            print("Warning: No samples will be watermarked (watermark_rate too low)")
            return train_set, train_set

        all_indices = list(range(total_samples))
        if self.determined:
            rng = np.random.RandomState(42)
            rng.shuffle(all_indices)
        else:
            np.random.shuffle(all_indices)
        self.watermark_indices = set(all_indices[:num_watermark])

        print(f"Selected {len(self.watermark_indices)} samples for watermarking")

        self.watermarked_samples_subset = Subset(train_set, list(self.watermark_indices))
        print(f"Created watermarked samples subset with {len(self.watermarked_samples_subset)} samples")

        watermarked_train_set = AntiNeuronDataset(
            original_dataset=train_set,
            watermark_indices=self.watermark_indices,
            hue_key=self.hue_key,
            yiq_matrix=self.yiq_matrix
        )

        return train_set, watermarked_train_set

    def get_watermarked_test_set(self, test_set) -> Tuple:
        self.original_test_set = test_set

        all_test_indices = list(range(len(test_set)))

        self.watermarked_test_set = AntiNeuronDataset(
            original_dataset=test_set,
            watermark_indices=set(all_test_indices),
            hue_key=self.hue_key,
            yiq_matrix=self.yiq_matrix
        )

        return self.original_test_set, self.watermarked_test_set

    def get_watermarked_sample(self, img):
        return self.lct_transform(img)

    def audit_model(self, model):

        if self.watermarked_samples_subset is None:
            raise ValueError("Watermarked samples not initialized. Run get_watermarked_train_set first.")

        print(f"Auditing model: {model.__class__.__name__}")
        print(f"Using hue key: {self.hue_key} degrees")
        print(f"Recovery subset size: {self.recovery_subset_size}")
        print(f"Using {len(self.watermarked_samples_subset)} watermarked training samples")

        model.eval()
        model.to(self.device)


        recovery_results = self._recover_signature(model)
        recovered_signature = recovery_results['best_signature']
        angle_confidences = recovery_results['angle_confidences']
        all_losses = recovery_results['all_losses']

        print(f"Recovered signature: {recovered_signature} degrees")
        print(f"True signature: {self.hue_key} degrees")


        signature_diff = abs(recovered_signature - self.hue_key)

        if signature_diff > 180:
            signature_diff = 360 - signature_diff

        print(f"Signature difference: {signature_diff} degrees")

        signature_threshold = 15.0
        signature_match = signature_diff < signature_threshold

        judgement = "watermarked" if signature_match else "benign"

        print(f"Signature Recovery:")
        print(f"  - Recovered: {recovered_signature:.2f}°")
        print(f"  - Expected: {self.hue_key:.2f}°")
        print(f"  - Difference: {signature_diff:.2f}°")
        print(f"  - Match: {signature_match}")
        print(f"Final Judgement:")
        print(f"  - Judgement: {judgement}")

        print(f"\nTop 5 angle confidences:")
        sorted_confidences = sorted(angle_confidences.items(), key=lambda x: x[1], reverse=True)
        for i, (angle, confidence) in enumerate(sorted_confidences[:5]):
            print(f"  {i+1}. Angle: {angle}°, Confidence: {confidence:.4f}")

        return {
            "judgement": judgement,
            "additional_stats": {
                "recovered_signature": recovered_signature,
                "signature_match": signature_match,
                "signature_difference": signature_diff,
                "signature_threshold": signature_threshold,
                "angle_confidences": angle_confidences,
                "all_losses": all_losses,
                "confidence_ranking": sorted_confidences,
                "num_test_samples": len(self.watermarked_samples_subset)
            }
        }

    def _recover_signature(self, model):
        """
        Recover watermark signature using grid search.
        Implements equation (6) from the paper:
        k̂ ← argmin Σ L(f(g(I,k)), y)

        Returns:
            dict: Recovery results including best signature, confidences, and losses
        """
        available_samples = len(self.watermarked_samples_subset)
        subset_size = min(self.recovery_subset_size, available_samples)

        if subset_size < available_samples:
            subset_indices = list(range(available_samples))
            np.random.shuffle(subset_indices)
            recovery_indices = subset_indices[:subset_size]
            recovery_subset = Subset(self.watermarked_samples_subset, recovery_indices)
        else:
            recovery_subset = self.watermarked_samples_subset

        search_step = max(1, 360 // self.signature_space_size)
        search_range = range(0, 360, search_step)

        print(f"Search step: {search_step} degrees")
        print(f"Total search points: {len(list(search_range))}")

        min_loss = float('inf')
        best_signature = 0

        loss_results = []
        all_losses = {}
        angle_confidences = {}

        for candidate_key in tqdm(search_range, desc="Grid search"):
            candidate_transform = LinearColorTransform(candidate_key, self.yiq_matrix)
            total_loss = 0
            num_samples = 0

            with torch.no_grad():
                for img, target in recovery_subset:
                    try:
                        watermarked_img = candidate_transform(img)


                        if not isinstance(watermarked_img, torch.Tensor):
                            if isinstance(watermarked_img, Image.Image):
                                watermarked_img = TF.to_tensor(watermarked_img)
                            else:
                                watermarked_img = torch.from_numpy(watermarked_img).float()
                                if watermarked_img.dim() == 3 and watermarked_img.shape[-1] in [1, 3]:
                                    watermarked_img = watermarked_img.permute(2, 0, 1)

                        watermarked_img = watermarked_img.unsqueeze(0).to(self.device)
                        target_tensor = torch.tensor([target]).to(self.device)


                        output = model(watermarked_img)
                        loss = F.cross_entropy(output, target_tensor)
                        total_loss += loss.item()
                        num_samples += 1

                    except Exception as e:
                        print(f"Warning: Error processing sample in signature recovery: {e}")
                        continue

            if num_samples > 0:
                avg_loss = total_loss / num_samples
                loss_results.append((candidate_key, avg_loss))
                all_losses[candidate_key] = avg_loss

                if avg_loss < min_loss:
                    min_loss = avg_loss
                    best_signature = candidate_key


        if loss_results:
            losses = [loss for _, loss in loss_results]
            max_loss = max(losses)
            min_loss_val = min(losses)

            for angle, loss in all_losses.items():
                if max_loss != min_loss_val:
                    normalized_loss = (loss - min_loss_val) / (max_loss - min_loss_val)
                    confidence = 1.0 - normalized_loss
                else:
                    confidence = 1.0

                angle_confidences[angle] = confidence


        loss_results.sort(key=lambda x: x[1])
        print(f"Top 5 signature candidates:")
        for i, (sig, loss) in enumerate(loss_results[:5]):
            confidence = angle_confidences.get(sig, 0.0)
            print(f"  {i+1}. Signature: {sig}°, Loss: {loss:.4f}, Confidence: {confidence:.4f}")

        return {
            'best_signature': float(best_signature),
            'angle_confidences': angle_confidences,
            'all_losses': all_losses
        }

    def get_model_score(self, model):
        """
        Calculates signature difference scores for each watermarked sample,
        processing in batches.
        """
        if self.watermarked_samples_subset is None:
            raise ValueError("Watermarked samples not initialized. Run get_watermarked_train_set first.")

        model.eval()
        model.to(self.device)

        benign_scores = [0] * len(self.watermarked_samples_subset)

        search_step = max(1, 360 // self.signature_space_size)
        search_range = range(0, 360, search_step)
        print(f"Signature search step: {search_step} degrees")

        watermarked_scores = []
        batch_size = 1

        dataloader = DataLoader(self.watermarked_samples_subset, batch_size=batch_size, shuffle=False)

        with torch.no_grad():
            for batch_imgs, batch_targets in tqdm(dataloader, desc="Calculating scores per batch"):
                min_batch_loss = float('inf')
                best_batch_key = -1
                for candidate_key in search_range:
                    candidate_transform = LinearColorTransform(candidate_key, self.yiq_matrix)
                    watermarked_imgs_list = [candidate_transform(img) for img in batch_imgs]
                    watermarked_batch = torch.stack(watermarked_imgs_list).to(self.device)
                    targets_tensor = batch_targets.to(self.device)
                    output = model(watermarked_batch)
                    loss = F.cross_entropy(output, targets_tensor, reduction='sum')
                    current_batch_loss = loss.item()

                    if current_batch_loss < min_batch_loss:
                        min_batch_loss = current_batch_loss
                        best_batch_key = candidate_key

                signature_diff = abs(best_batch_key - self.hue_key)
                if signature_diff > 180:
                    signature_diff = 360 - signature_diff

                watermarked_scores.extend([signature_diff] * len(batch_imgs))

        avg_watermarked_score = np.mean(watermarked_scores) if watermarked_scores else 0
        print(f"Average watermarked score: {avg_watermarked_score:.4f} degrees")

        return -np.array(benign_scores), -np.array(watermarked_scores)