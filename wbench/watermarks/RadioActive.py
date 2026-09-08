import traceback
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import sys
import os
import math
import time
from torchvision import datasets, models, transforms
import torchvision.transforms.functional as F_img
from torch.utils.data import DataLoader, TensorDataset, Dataset
from PIL import Image
import json
import copy
from os.path import basename, join
from typing import Tuple, List, Dict, Union
from tqdm import tqdm


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from wbench import pipeline, utils, watermarks
from wbench.watermarks import Watermark

from scipy.stats import ttest_ind
from scipy.stats import combine_pvalues
from scipy.special import betainc


PIL_INTERPOLATION = {
    "nearest": Image.NEAREST,
    "lanczos": Image.LANCZOS,
    "bilinear": Image.BILINEAR,
    "bicubic": Image.BICUBIC,
    "box": Image.BOX,
    "hamming": Image.HAMMING
}

class DifferentiableDataAugmentation:
    def __init__(self):
        pass

    def sample_params(self, x, seed=None):

        return 0

    def apply(self, x, params):

        assert params == 0

        return x

    def __call__(self, x, params):
        return self.apply(x, params)


class CenterCrop(DifferentiableDataAugmentation):

    def __init__(self, resize, crop_size, interpolation='bilinear'):
        assert resize > crop_size
        self.resize = resize
        self.crop_size = crop_size
        self.half_size = crop_size // 2
        self.interpolation = interpolation

    def sample_params(self, x, seed=None):
        return 0

    def apply(self, x, augmentation):
        assert augmentation == 0

        if type(x) is torch.Tensor:
            assert len(x.size()) == 4
            min_dim = min(x.size()[2:])
            scale = self.resize / min_dim

            x_resized = F.interpolate(x, scale_factor=scale, mode=self.interpolation)
            x_resized = x_resized.clamp(min=x.min().item(), max=x.max().item())

            i_center, j_center = x_resized.size(2) // 2, x_resized.size(3) // 2

            return x_resized[..., i_center - self.half_size:i_center + self.half_size, j_center - self.half_size:j_center + self.half_size]
        else:
            x = F_img.resize(x, self.resize, PIL_INTERPOLATION[self.interpolation])

            return F_img.center_crop(x, self.crop_size)


class RandomResizedCropFlip(DifferentiableDataAugmentation):

    def __init__(self, size, scale=(0.08, 1.0), ratio=(3. / 4., 4. / 3.), flip=True, interpolation='bilinear'):
        assert len(ratio) == 2
        assert len(scale) == 2

        self.ratio = ratio
        self.scale = scale
        if isinstance(size, tuple):
            self.size = size
        else:
            self.size = (size, size)
        self.flip = flip
        self.interpolation = interpolation


    def sample_params(self, x, seed: int=None):
        if type(x) is torch.Tensor:
            assert len(x.size()) == 4
            width, height = x.size(3), x.size(2)
        elif type(x) is Image.Image:
            width, height = x.size

        if seed is not None:
            random.seed(seed)

        flip = random.randint(0, 1) if self.flip else 0
        area = width * height

        for attempt in range(10):
            target_area = random.uniform(*self.scale) * area
            log_ratio = (math.log(self.ratio[0]), math.log(self.ratio[1]))
            aspect_ratio = math.exp(random.uniform(*log_ratio))

            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))

            if w <= width and h <= height:
                i = random.randint(0, height - h)
                j = random.randint(0, width - w)
                return i, j, h, w, flip


        in_ratio = width / height
        if (in_ratio < min(self.ratio)):
            w = width
            h = int(round(w / min(self.ratio)))
        elif (in_ratio > max(self.ratio)):
            h = height
            w = int(round(h * max(self.ratio)))
        else:
            w = width
            h = height
        i = (height - h) // 2
        j = (width - w) // 2

        return i, j, h, w, flip


    def apply(self, x, augmentation):
        i, j, h, w, flip = augmentation

        if type(x) is torch.Tensor:
            assert len(x.size()) == 4
            x_resized = F.interpolate(x[..., i:(i+h), j:(j+w)], size=self.size, mode=self.interpolation)
            x_resized = x_resized.clamp(min=x.min().item(), max=x.max().item())

            if flip:
                x_resized = x_resized[..., torch.arange(x_resized.size(-1) - 1, -1, -1)]
        else:
            x_resized = F_img.resized_crop(x, i, j, h, w, self.size, PIL_INTERPOLATION[self.interpolation])
            if flip:
                x_resized = F_img.hflip(x_resized)

        return x_resized


NORMALIZE_CIFAR10 = transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])

def _cosine_pvalue(c, d):
    """
    Given a dimension d, returns the probability that the dot product between
    random unitary vectors is higher than c
    """
    assert type(c) in [float, np.float64, np.float32]

    a = (d - 1) / 2.
    b = 1 / 2.


    if c >= 0:
        return 0.5 * betainc(a, b, 1-c**2)

    else:
        return 1 - _cosine_pvalue(-c, d=d)


def _extract_features(loader, model, device, ignore_first=False, numpy=False, verbose=True):
    assert not model.training
    with torch.no_grad():
        n = len(loader.dataset)
        features = None


        offset = 0
        start = time.time()
        for elements in loader:
            if ignore_first:
                elements = elements[1:]

            img = elements[0]
            ft = model(img.to(device, non_blocking=True))
            sz = img.size(0)

            if features is None:
                d = ft.size(1)

                features = torch.zeros((n, d), dtype=torch.float32)
                all_targets = [torch.zeros((n, ), dtype=int) for _ in elements[1:]]

            features[offset:offset+sz] = ft.cpu().detach()

            for target, targets in zip(elements[1:], all_targets):
                targets[offset:offset+sz] = target

            offset += sz
            if offset % (100 * sz) == 0 and verbose:
                speed = offset / (time.time() - start)
                eta = (len(loader)*sz - offset) / speed
                print(f"Speed: {speed}, ETA: {eta}")


        assert offset == n


        if numpy:
            features = features.numpy()
            all_targets = [targets.numpy() for targets in all_targets]

        return (features,) + tuple(all_targets)

def numpyTranspose(x):
    "Convert Sqeeuzed Torch Tensor C,H,W to numpy H,W,C"
    return np.transpose(x.numpy(), (1, 2, 0))


def numpy_pixel(x, mean, std):
    """ 
    De-normalizes the torch tensor, clamps in case of drift beyond 0-255,
    rounds to whole with unsafe cast and returns a numpy pixel (H,W,C) 
    """
    pixel_image = torch.clamp(255 * ((x * std) + mean), 0, 255)
    return np.transpose(pixel_image.numpy().astype(np.uint8), (1, 2, 0))

def round_pixel(x, mean, std):
    """ 
    De-normalizes the torch tensor, clamps in case of drift beyond 0-255,
    rounds to whole and re-normalizes, returning a torch tensor (C,H,W)
    """
    x_pixel = 255 * ((x * std) + mean)
    y = torch.round(x_pixel).clamp(0, 255)
    y = ((y / 255.0) - mean) / std
    return y


def project_linf(x, y, radius, std):
    delta = x - y
    delta = 255 * (delta * std)
    delta = torch.clamp(delta, -radius, radius)
    delta = (delta / 255.0) / std
    return y + delta


def get_psnr(delta):
    return 20 * np.log10(255) - 10 * np.log10(np.mean(delta**2))


class _WatermarkedDataset(Dataset):
    def __init__(self, original_dataset: Dataset, watermark_map: Dict[int, torch.Tensor], transform=None):
        self.original_dataset = original_dataset
        self.watermark_map = watermark_map
        self.transform = transform

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, idx: int):
        if idx in self.watermark_map:
            image = self.watermark_map[idx]
            if image.dim() == 4 and image.shape[0] == 1:
                image = image.squeeze(0)
            _, label = self.original_dataset[idx]
        else:
            image, label = self.original_dataset[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


class RadioActive(Watermark):
    """
    RadioActive watermarking implementation
    Reference: https://github.com/EleutherAI/radioactive-lab
    """

    def __init__(self,
                 num_classes = 10,
                 carriers = None,
                 save_path = None,
                 watermark_rate = 0.1,
                 y_target = 0,
                 epochs = 100,
                 batch_size = 32,
                 radius = 10,
                 lr = 0.1,
                 lambda_1 = 0.0005,
                 lambda_2 = 0.01,
                 use_normalization = True,
                 normalizer = NORMALIZE_CIFAR10
                 ):

        self.num_classes = num_classes
        self.carriers = carriers
        self.save_path = save_path
        self.watermark_rate = watermark_rate
        self.y_target = y_target

        self.epochs = epochs
        self.batch_size = batch_size
        self.radius = radius
        self.lr = lr
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        self.use_normalization = use_normalization
        self.normalizer = normalizer
        if self.use_normalization:
            self.mean = torch.Tensor(self.normalizer.mean).view(-1, 1, 1)
            self.std = torch.Tensor(self.normalizer.std).view(-1, 1, 1)
        else:
            self.normalizer = transforms.Compose([])
            self.mean = torch.Tensor([0.0, 0.0, 0.0]).view(-1, 1, 1)
            self.std = torch.Tensor([1.0, 1.0, 1.0]).view(-1, 1, 1)


        self.marking_network = models.resnet18(pretrained=True)
        self.marking_network.to(self.device)
        self.marking_network.eval()


        if self.carriers is not None and self.carriers.shape[0] == num_classes:
            print("Using provided carriers.")
        else:
            print("Imported carriers have incorrect shape or not imported. Re-initializing carriers.")
            marking_network_fc_feature_size = 512
            self.carriers = torch.randn(num_classes, marking_network_fc_feature_size)
            self.carriers /= torch.norm(self.carriers, dim=1, keepdim=True)
            if save_path:
                os.makedirs(save_path, exist_ok=True)
                torch.save(self.carriers, os.path.join(save_path, "carriers.pth"))
            else:
                print("Warning: save_path is None. Carriers will not be saved.")


    def _mark_images(self, marking_network, images, carriers, class_id, mean, std,
                     optimizer_fn, epochs=90, batch_size=32, radius=10, lambda_1=0.0005, lambda_2=0.01,
                     angle=None, half_cone=True, augmentation=None):
        """
        returns (numpy, uint8)
        """


        mean = mean.to(self.device)
        std = std.to(self.device)


        print("Configuring marking network")
        marking_network.fc = nn.Sequential()
        marking_network.to(self.device)
        marking_network.eval()


        print(f"Slicing carrier for class id {class_id}")
        direction = carriers.to(self.device)
        assert direction.dim() == 2
        direction = direction[class_id, :].view(1,-1)


        rho = -1


        img_orig = [x.clone().to(self.device) for x in images]
        img = [x.clone().to(self.device) for x in img_orig]


        print(f"Enabling gradient on the images")
        for i in range(len(img)):
            img[i].requires_grad = True

        print("Commencing Training")
        print(f"Batch Size: {batch_size}")

        marked_images_numpy_list = []

        batch_number = 0
        for i_batch in range(0, len(img), batch_size):
            i_batch_end = min(i_batch + batch_size, len(img))
            img_slice = img[i_batch:i_batch_end]
            img_orig_slice = img_orig[i_batch:i_batch_end]
            batch_number +=1


            optimizer = optimizer_fn(img_slice)


            if augmentation:

                center_da = CenterCrop(256, 224)
                img_center = torch.cat([center_da(x, 0).cuda(non_blocking=True) for x in img_orig_slice], dim=0)
                ft_orig = marking_network(img_center).detach()
            else:

                img_orig_slice_tensor = torch.cat(img_orig_slice, dim=0).to(self.device)
                ft_orig = marking_network(img_orig_slice_tensor).detach()


            for iteration in tqdm(range(epochs), desc=f"Batch {batch_number} Training"):
                batch = []
                for x in img_slice:
                    if augmentation:

                        aug_params = augmentation.sample_params(x)
                        aug_img = augmentation(x, aug_params)
                        batch.append(aug_img)
                    else:
                        batch.append(x)
                batch = torch.cat(batch).to(self.device)


                ft = marking_network(batch)


                if angle is None:
                    loss_ft = - torch.sum((ft - ft_orig) * direction)
                    loss_ft_l2 = lambda_2 * torch.norm(ft - ft_orig, dim=1).sum()


                loss_norm = 0
                for i in range(len(img_slice)):
                    loss_norm += lambda_1 * torch.norm(img_slice[i].to(self.device, non_blocking=True) -
                                                        img_orig_slice[i].to(self.device, non_blocking=True))**2
                loss = loss_ft + loss_norm + loss_ft_l2

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()


                for i in range(len(img_slice)):
                    img_slice[i].data[0] = project_linf(img_slice[i].data[0], img_orig_slice[i][0], radius, std)
                    if iteration % 10 == 0:
                        img_slice[i].data[0] = round_pixel(img_slice[i].data[0], mean, std)


            img_new = [numpy_pixel(x.data[0].cpu(), self.mean, self.std).astype(np.float32) for x in img_slice]
            img_old = [numpy_pixel(x[0].cpu(), self.mean, self.std).astype(np.float32) for x in img_orig_slice]

            if augmentation:
                img_totest = torch.cat([center_da(x, 0).cuda(non_blocking=True) for x in img_slice], dim=0).to(self.device)
            else:
                img_totest = torch.cat(img_slice).to(self.device)

            with torch.no_grad():
                ft_new = marking_network(img_totest)


            psnr = np.mean([get_psnr(x_new - x_old) for x_new, x_old in zip(img_new, img_old)])
            ft_direction = torch.mv(ft_new - ft_orig, direction[0]).mean().item()
            ft_norm = torch.norm(ft_new - ft_orig, dim=1).mean().item()
            R = (rho * torch.dot(ft_new[0] - ft_orig[0], direction[0])**2 - torch.norm(ft_new - ft_orig)**2).item()
            print(f"Batch {batch_number}: PSNR: {psnr}, ft_direction: {ft_direction}, ft_norm: {ft_norm}, rho: {rho}, R: {R}\n")


            for i, img_to_save in enumerate(img_new):
                img_to_save = img_to_save.astype(np.uint8)
                marked_images_numpy_list.append(img_to_save)

        return marked_images_numpy_list


    def get_watermarked_train_set(self, train_set):
        """
        Args:
            train_set:  PyTorch Dataset (image_tensor, label)
                       
        Returns:
            processed_train_set: TensorDataset, ([0, 1] Tensor, label)
            watermarked_train_set: TensorDataset, ([0, 1] Tensor, label)
        """


        target_class_images = []
        for i, (image_tensor_temp, label) in enumerate(train_set):
            if label == self.y_target:
                target_class_images.append((image_tensor_temp, label, i))

        if not target_class_images:
            print(f"Warning: No images found for target class {self.y_target}.")
            return train_set, train_set


        num_to_mark = int(len(train_set) * self.watermark_rate)
        num_target_class = len(target_class_images)
        num_to_mark = min(num_to_mark, num_target_class)

        print(">>> DEBUG: num_to_mark = ", num_to_mark)
        if num_to_mark == 0:
            print(f"Warning: Watermark rate {self.watermark_rate} is too low, 0 images selected to mark.")
            return train_set, train_set

        sampled_images_info = random.sample(target_class_images, num_to_mark)
        print(f"Selected {num_to_mark} out of {len(target_class_images)} images from class {self.y_target} to mark.")

        images_for_marking = []
        original_indices_for_map = []

        for (img_01, label, idx) in sampled_images_info:

            img_normalized = self.normalizer(img_01)
            images_for_marking.append(img_normalized.unsqueeze(0))
            original_indices_for_map.append(idx)

        optimizer_fn = lambda x : torch.optim.AdamW(x, lr=self.lr)


        print(">>> DEBUG: self.epochs = ", self.epochs)
        marked_images_numpy_list = self._mark_images(
            marking_network=self.marking_network,
            images=images_for_marking,
            carriers=self.carriers,
            class_id=self.y_target,

            mean=self.mean,
            std=self.std,
            optimizer_fn=optimizer_fn,
            epochs=self.epochs,
            batch_size=self.batch_size,
            radius=self.radius,
            lambda_1=self.lambda_1,
            lambda_2=self.lambda_2
        )
        print("Image marking process finished.")


        marked_images_tensors_01 = []
        to_tensor_transform = transforms.ToTensor()
        for numpy_img in marked_images_numpy_list:
            img_tensor_01 = to_tensor_transform(numpy_img)
            marked_images_tensors_01.append(img_tensor_01)

        watermark_map = {}
        for k, original_idx in enumerate(original_indices_for_map):
            watermark_map[original_idx] = marked_images_tensors_01[k]

        processed_train_set = train_set
        if self.use_normalization:
            watermarked_train_set = _WatermarkedDataset(train_set, watermark_map, self.normalizer)
        else:
            watermarked_train_set = _WatermarkedDataset(train_set, watermark_map)

        return processed_train_set, watermarked_train_set

    def get_watermarked_test_set(self, test_set):

        self.raw_test_set = copy.deepcopy(test_set)


        if self.use_normalization:
            if self.raw_test_set.transform:
                if isinstance(self.raw_test_set.transform, transforms.Compose):
                    self.raw_test_set.transform.transforms.append(self.normalizer)
                else:
                    self.raw_test_set.transform = transforms.Compose([
                        self.raw_test_set.transform,
                        self.normalizer
                    ])
            else:
                self.raw_test_set.transform = self.normalizer

        images_for_marking = []
        original_samples_list = []
        original_labels = []

        for i, (image_tensor_01, label) in enumerate(test_set):
            if label == self.y_target:
                original_samples_list.append((image_tensor_01, label))
                img_normalized = self.normalizer(image_tensor_01)
                images_for_marking.append(img_normalized.unsqueeze(0))
                original_labels.append(label)

        print(f"Found {len(images_for_marking)} images from class {self.y_target} to mark.")

        optimizer_fn = lambda x : torch.optim.AdamW(x, lr=self.lr)

        marked_images_numpy_list = self._mark_images(
            marking_network=self.marking_network,
            images=images_for_marking,
            carriers=self.carriers,
            class_id=self.y_target,
            mean=self.mean,
            std=self.std,
            optimizer_fn=optimizer_fn,
            epochs=self.epochs,
            batch_size=self.batch_size,
            radius=self.radius,
            lambda_1=self.lambda_1,
            lambda_2=self.lambda_2
        )


        marked_images_tensors_01 = []
        to_tensor_transform = transforms.ToTensor()
        for numpy_img in marked_images_numpy_list:
            img_tensor_01 = to_tensor_transform(numpy_img)
            marked_images_tensors_01.append(img_tensor_01)

        orig_images_tensors = [sample[0] for sample in original_samples_list]
        orig_labels_tensors = [sample[1] for sample in original_samples_list]

        orig_images_stack = torch.stack(orig_images_tensors)
        marked_images_stack = torch.stack(marked_images_tensors_01)

        if self.use_normalization:
            orig_images_stack = self.normalizer(orig_images_stack)
            marked_images_stack = self.normalizer(marked_images_stack)

        processed_test_set = TensorDataset(orig_images_stack, torch.tensor(orig_labels_tensors))
        watermarked_test_set = TensorDataset(marked_images_stack, torch.tensor(original_labels))

        self.processed_test_set = processed_test_set
        self.watermarked_test_set = watermarked_test_set

        return processed_test_set, watermarked_test_set

    def get_watermarked_sample(self, img):
        pass

    def audit_model(self, model):
        if not hasattr(self, 'raw_test_set'):
            print("Error: `self.raw_test_set` not found.")
            print("Please run `get_watermarked_test_set` before auditing.")
            return None

        blackbox_result = self.audit_model_blackbox(model)

        carriers_numpy = self.carriers.cpu().numpy()
        feature_dim = carriers_numpy.shape[1]


        target_network = copy.deepcopy(model).to(self.device)

        try:
            if hasattr(target_network, 'linear'):

                print("Model identified as ResNet-style.")
                W = target_network.linear.weight.cpu().detach().numpy()
                target_network.linear = nn.Sequential()

            elif hasattr(target_network, 'classifier'):

                if isinstance(target_network.classifier, nn.Linear):

                    print("Model identified as VGG-style.")
                    W = target_network.classifier.weight.cpu().detach().numpy()
                    target_network.classifier = nn.Sequential()

                elif hasattr(target_network.classifier, 'fc2'):

                    print("Model identified as ViT-style.")
                    W = target_network.classifier.fc2.weight.cpu().detach().numpy()
                    target_network.classifier.fc2 = nn.Sequential()

                else:
                    raise AttributeError("Unsupported model: 'classifier' found but not recognized as VGG or ViT.")

            else:
                raise AttributeError("Unsupported model: No 'linear' or 'classifier' attribute found.")

        except Exception as e:
            print(f"Error preparing target model: {e}")
            print("Please ensure the model is one of the supported architectures (ResNet, VGG, ViT).")
            return None

        target_network.eval()


        marking_network = copy.deepcopy(self.marking_network)
        marking_network.fc = nn.Sequential()
        marking_network.to(self.device)
        marking_network.eval()

        W_aligned = W


        test_set_loader = DataLoader(
            self.raw_test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        features_marking, _ = _extract_features(test_set_loader, marking_network, self.device, verbose=True)
        features_target, _ = _extract_features(test_set_loader, target_network, self.device, verbose=True)
        features_marking_np = features_marking.cpu().numpy()
        features_target_np = features_target.cpu().numpy()

        if features_marking_np.shape[0] != features_target_np.shape[0]:
            print(f"Error: Mismatched feature samples: {features_marking_np.shape[0]} vs {features_target_np.shape[0]}")
            return None
        if features_target_np.ndim != 2:
            print(f"Error: Target network feature extraction failed. Expected 2D tensor, got {features_target_np.ndim}D.")
            print("This might be an issue with the modified model's forward pass.")
            return None

        try:
            X, residuals, rank, s = np.linalg.lstsq(features_marking_np, features_target_np, rcond=None)
            print(f"Alignment residual norm: {np.linalg.norm(np.dot(features_marking_np, X) - features_target_np)**2:.4e}")
            W_aligned = np.matmul(W, X.T)

        except np.linalg.LinAlgError as e:
            print(f"Warning: Linear algebra error during alignment: {e}")
            print("Skipping alignment, using original weights.")
            W_aligned = W


        W_aligned /= np.linalg.norm(W_aligned, axis=1, keepdims=True)
        scores = np.sum(W_aligned * carriers_numpy, axis=1)
        p_vals = [_cosine_pvalue(c, d=feature_dim) for c in list(scores)]

        combined_pval = combine_pvalues(p_vals)[1]
        log10_p = np.log10(combined_pval)

        print("\n--- Audit Result ---")
        print(f"Per-class scores: {scores}")
        print(f"Combined P-Value (log10): {log10_p:.4f}")

        judgement = 'watermarked' if combined_pval < 0.01 else 'benign'

        final_audit_results = {"judgement": judgement, "additional_stats": {"blackbox_p_value": float(blackbox_result), "log10_p": float(log10_p), "combined_p_value": float(combined_pval), "p_vals": [float(p) for p in p_vals], "scores": scores.tolist()}}

        return final_audit_results

    def audit_model_blackbox(self, model):
        """
        Black-box audit: for each watermarked class, perform Welch's t-test on cross-entropy loss
        between original and watermarked images.
        """
        model.eval()
        if self.watermarked_test_set is None or self.processed_test_set is None:
            raise ValueError("Watermarked or base test set not initialized.")


        w_loader = DataLoader(self.watermarked_test_set, batch_size=512, shuffle=False)
        b_loader = DataLoader(self.processed_test_set, batch_size=512, shuffle=False)

        w_losses = self.compute_losses(model, w_loader)
        b_losses = self.compute_losses(model, b_loader)


        w_classes = torch.cat([labels for _, labels in w_loader])
        b_classes = torch.cat([labels for _, labels in b_loader])

        p_value = 0

        mask_w = w_classes == self.y_target
        mask_b = b_classes == self.y_target

        if mask_w.sum() == 0 or mask_b.sum() == 0:
            print(f"[WARN] No samples for class {self.y_target}, cannot compute average losses.")
            return 0

        loss_w = w_losses[mask_w].numpy()
        loss_b = b_losses[mask_b].numpy()

        t_stat, p_one_sided = ttest_ind(loss_b, loss_w, equal_var=False, alternative='greater')

        p_value = float(p_one_sided)

        return p_value

    def get_model_score(self, model):
        model.to(self.device)
        model.eval()
        if self.watermarked_test_set is None or self.processed_test_set is None:
            raise ValueError("Watermarked or base test set not initialized.")


        w_loader = DataLoader(self.watermarked_test_set, batch_size=512, shuffle=False)
        b_loader = DataLoader(self.processed_test_set, batch_size=512, shuffle=False)

        w_losses = self.compute_losses(model, w_loader)
        b_losses = self.compute_losses(model, b_loader)


        w_classes = torch.cat([labels for _, labels in w_loader])
        b_classes = torch.cat([labels for _, labels in b_loader])

        mask_w = w_classes == self.y_target
        mask_b = b_classes == self.y_target

        if mask_w.sum() == 0 or mask_b.sum() == 0:
            print(f"[WARN] No samples for class {self.y_target}, cannot compute average losses.")
            return 0

        loss_w = w_losses[mask_w].numpy()
        loss_b = b_losses[mask_b].numpy()

        avg_loss_b = np.mean(loss_b)
        avg_loss_w = np.mean(loss_w)

        print(f"Average loss for benign samples: {avg_loss_b:.4f}")
        print(f"Average loss for watermarked samples: {avg_loss_w:.4f}")

        return -np.array(loss_b), -np.array(loss_w)

    def compute_losses(self, model, loader):
        losses = []
        model.to(self.device)
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                logits = model(images)
                loss = F.cross_entropy(logits, labels, reduction='none')
                losses.append(loss.cpu())
        return torch.cat(losses)
