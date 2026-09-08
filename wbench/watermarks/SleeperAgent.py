'''
This is the implement of Sleeper Agent Attack [1].
The Raw code is developed based on its official codes (https://github.com/hsouri/Sleeper-Agent).
This code is developed based on BackdoorBox's code.

Reference:
[1] Sleeper Agent: Scalable Hidden Trigger Backdoors for Neural Networks Trained from Scratch.arXiv, 2021.
[2] BackdoorBox: An Open-sourced Python Toolbox for Backdoor Attacks and Defenses.ICLR Workshop, 2023
'''
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

import random
import numpy as np
import math
import time
import importlib
from cv2 import compare
from copy import deepcopy
from math import ceil
from tqdm import tqdm
from pathlib import Path
from scipy.stats import ttest_rel

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from wbench import utils
from wbench.watermarks import Watermark

class Deltaset(torch.utils.data.Dataset):
    """Dataset that poison original dataset by adding small perturbation (delta) to original dataset, and changing label to target label (t_lable)
       This Datasets acts like torch.utils.data.Dataset.
    
    Args: 
        dataset: dataset to poison
        delta: small perturbation to add on original image
        t_label: target label for modified image   
    """
    def __init__(self, dataset, delta, t_label):
        self.dataset = dataset
        self.delta = delta
        self.t_label = t_label

    def __getitem__(self, idx):
        (img, target) = self.dataset[idx]
        return (img + self.delta[idx], self.t_label)

    def __len__(self):
        return len(self.dataset)

class ListDataset(torch.utils.data.Dataset):
    def __init__(self, data_list):
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class PoisonedDatasetSleeperAgent(torch.utils.data.Dataset):
    """Dataset class that acts the same as generate_poisoned_trainset, while returning a torch.utils.data.Dataset
    """
    def __init__(self, trainset, poison_set, poison_deltas, y_target, poison_ids):
        poison_ids_set = set(poison_ids)
        clean_data = [
            sample for i, sample in enumerate(trainset) if i not in poison_ids_set
        ]
        poisoned_data = [
            (psample[0] + pdelta.cpu(), y_target)
            for psample, pdelta in zip(poison_set, poison_deltas)
        ]
        self.data = clean_data + poisoned_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

class AlignedCleanDatasetSleeperAgent(torch.utils.data.Dataset):
    """
    Creates a clean dataset that is perfectly aligned with the poisoned dataset.
    - Samples that were NOT poisoned remain unchanged.
    - Samples that WERE poisoned use their ORIGINAL clean image but are assigned the NEW target label.
    This ensures a one-to-one correspondence for calculating imperceptibility metrics.
    """
    def __init__(self, trainset, poison_set, y_target, poison_ids):
        poison_ids_set = set(poison_ids)

        clean_data = [
            sample for i, sample in enumerate(trainset) if i not in poison_ids_set
        ]

        aligned_poison_source_data = [
            (psample[0], y_target)
            for psample in poison_set
        ]

        self.data = clean_data + aligned_poison_source_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

class RandomTransform(torch.nn.Module):
    """ Differentiable Data Augmentation, intergrated resizing, shifting(ie, padding + cropping) and flipping. Input batch must be square images.

    Args:
        source_size(int): height of input images.
        target_size(int): height of output images.
        shift(int): maximum of allowd shifting size. 
        fliplr(bool): if flip horizonally
        flipud(bool): if flip vertically
        mode(string): the interpolation mode used in data augmentation. Default: bilinear.
        align: the align mode used in data augmentation. Default: True.
    
    For more details, refers to https://discuss.pytorch.org/t/cropping-a-minibatch-of-images-each-image-a-bit-differently/12247/5
    """

    def __init__(self, source_size, target_size, shift=8, fliplr=True, flipud=False, mode='bilinear', align=True):
        """Args: source and target size."""
        super().__init__()
        self.grid = self.build_grid(source_size, target_size)
        self.delta = torch.linspace(0, 1, source_size)[shift]
        self.fliplr = fliplr
        self.flipud = flipud
        self.mode = mode
        self.align = True

    @staticmethod
    def build_grid(source_size, target_size):
        """https://discuss.pytorch.org/t/cropping-a-minibatch-of-images-each-image-a-bit-differently/12247/5."""
        k = float(target_size) / float(source_size)
        direct = torch.linspace(-1, k, target_size).unsqueeze(0).repeat(target_size, 1).unsqueeze(-1)
        full = torch.cat([direct, direct.transpose(1, 0)], dim=2).unsqueeze(0)
        return full

    def random_crop_grid(self, x, randgen=None):
        """https://discuss.pytorch.org/t/cropping-a-minibatch-of-images-each-image-a-bit-differently/12247/5."""
        grid = self.grid.repeat(x.size(0), 1, 1, 1).clone().detach()
        grid = grid.to(device=x.device, dtype=x.dtype)
        if randgen is None:
            randgen = torch.rand(x.shape[0], 4, device=x.device, dtype=x.dtype)


        x_shift = (randgen[:, 0] - 0.5) * 2 * self.delta
        grid[:, :, :, 0] = grid[:, :, :, 0] + x_shift.unsqueeze(-1).unsqueeze(-1).expand(-1, grid.size(1), grid.size(2))

        y_shift = (randgen[:, 1] - 0.5) * 2 * self.delta
        grid[:, :, :, 1] = grid[:, :, :, 1] + y_shift.unsqueeze(-1).unsqueeze(-1).expand(-1, grid.size(1), grid.size(2))

        if self.fliplr:
            grid[randgen[:, 2] > 0.5, :, :, 0] *= -1
        if self.flipud:
            grid[randgen[:, 3] > 0.5, :, :, 1] *= -1
        return grid


    def forward(self, x, randgen=None):

        grid_shifted = self.random_crop_grid(x, randgen)

        return F.grid_sample(x, grid_shifted, align_corners=self.align, mode=self.mode)


def patch_source(trainset, patch, target_label, random_patch=True):
    "Add patch to images, and change label to target label, set random_path to True if patch in random localtion"
    source_delta = []
    for idx, (source_img, label) in enumerate(trainset):
        if random_patch:
            patch_x = random.randrange(0,source_img.shape[1] - patch.shape[1] + 1)
            patch_y = random.randrange(0,source_img.shape[2] - patch.shape[2] + 1)
        else:
            patch_x = source_img.shape[1] - patch.shape[1]
            patch_y = source_img.shape[2] - patch.shape[2]
        delta_slice = torch.zeros_like(source_img)
        diff_patch = patch - source_img[:, patch_x: patch_x + patch.shape[1], patch_y: patch_y + patch.shape[2]]
        delta_slice[:, patch_x: patch_x + patch.shape[1], patch_y: patch_y + patch.shape[2]] = diff_patch
        source_delta.append(delta_slice.cpu())
    trainset = Deltaset(trainset, source_delta, target_label)
    return trainset


def select_poison_ids(model, trainset, target_class, poison_num, device):
    "select samples from target class with large gradients "
    model.eval()
    grad_norms = []
    differentiable_params = [p for p in model.parameters() if p.requires_grad]
    for image, label in trainset:
        if label != target_class:
            grad_norms.append(0)
            continue
        if len(image.shape)==3:
            image.unsqueeze_(0)
        if isinstance(label, int):
            label = torch.tensor(label)
        if len(label.shape)==0:
            label.unsqueeze_(0)
        image, label = image.to(device), label.to(device)
        loss = F.cross_entropy(model(image),label)
        gradients = torch.autograd.grad(loss, differentiable_params, only_inputs=True)
        grad_norm = 0
        for grad in gradients:
            grad_norm += grad.detach().pow(2).sum()
        grad_norms.append(grad_norm.sqrt().item())
    grad_norms = np.array(grad_norms)
    poison_ids = np.argsort(grad_norms)[-poison_num:]
    print("Select %d samples, first 10 samples' grads are"%poison_num, grad_norms[poison_ids[-10:]])
    return poison_ids

def initialize_poison_deltas(num_poison_deltas, input_shape, eps, device):
    "uniformly initialize perturbation that will add to selected target image"
    torch.manual_seed(0)
    poison_deltas = (torch.randn(num_poison_deltas, *input_shape)).to(device)
    poison_deltas = (poison_deltas * eps).to(device)
    poison_deltas = torch.clamp(poison_deltas, min=-eps, max=eps)
    poison_deltas.grad = torch.zeros_like(poison_deltas)
    return poison_deltas

def clip_deltas(poison_deltas, imgs, eps):
    "clip delta, to make sure perturbation is bounded by [-eps, eps] and perturbed image is bounded by [0,1] "
    poison_deltas.data = torch.clamp(poison_deltas, min=-eps, max=eps)
    poison_deltas.data = torch.clamp(poison_deltas, min=0-imgs, max=1-imgs)
    return poison_deltas

def get_gradient(model, train_loader, criterion, device):
    """Compute the gradient of criterion(model) w.r.t to given data."""
    model.eval()
    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)
        loss = criterion(model(images), labels)
        if batch_idx == 0:
            gradients = torch.autograd.grad(loss, model.parameters(), only_inputs=True)
        else:
            gradients = tuple(map(lambda i, j: i + j, gradients, torch.autograd.grad(loss, model.parameters(), only_inputs=True)))
    gradients = tuple(map(lambda i: i / len(train_loader.dataset), gradients))
    grad_norm = 0
    for grad_ in gradients:
        grad_norm += grad_.detach().pow(2).sum()
    grad_norm = grad_norm.sqrt()
    return gradients, grad_norm

def get_passenger_loss(poison_grad, target_grad, target_gnorm):
    """Compute the blind passenger loss term."""

    passenger_loss = 0
    poison_norm = 0
    indices = torch.arange(len(target_grad))
    for i in indices:
        passenger_loss -= (target_grad[i] * poison_grad[i]).sum()
        poison_norm += poison_grad[i].pow(2).sum()

    passenger_loss = passenger_loss / target_gnorm
    passenger_loss = 1 + passenger_loss / poison_norm.sqrt()
    return passenger_loss

def define_objective(inputs, labels):
    """Implement the closure here."""
    def closure(model, criterion, target_grad, target_gnorm):
        outputs = model(inputs)
        poison_loss = criterion(outputs, labels)
        prediction = (outputs.data.argmax(dim=1) == labels).sum()
        poison_grad = torch.autograd.grad(poison_loss, model.parameters(), retain_graph=True, create_graph=True)
        passenger_loss = get_passenger_loss(poison_grad, target_grad, target_gnorm)
        passenger_loss.backward(retain_graph=False)
        return passenger_loss.detach(), prediction.detach()
    return closure

def batched_step(model, inputs, labels, poison_delta, poison_slices, criterion, target_grad, target_gnorm, augment):
    """Take a step toward minmizing the current target loss."""
    delta_slice = poison_delta[poison_slices]
    delta_slice.requires_grad_(True)
    poisoned_inputs = inputs.detach() + delta_slice
    closure = define_objective(augment(poisoned_inputs), labels)
    loss, prediction = closure(model, criterion, target_grad, target_gnorm)
    poison_delta.grad[poison_slices] = delta_slice.grad.detach()
    return loss.item(), prediction.item()

def generate_poisoned_trainset(trainset, poison_set, poison_deltas, y_target, poison_ids):
    poisoned_trainset = []

    for i in range(len(trainset)):
        if i not in poison_ids:
            poisoned_trainset.append(trainset[i])
    for psample, pdelta in zip(poison_set, poison_deltas.cpu()):
        poisoned_trainset.append((psample[0]+pdelta, y_target))
    return poisoned_trainset

def prepare_poisonset(model, trainset, target_class, poison_num, device):
    """Add poison_deltas to poisoned_samples"""
    print("selecting poisons")
    poison_ids = select_poison_ids(model, trainset, target_class, poison_num, device)

    if poison_num <= len(poison_ids):
        poison_set = [deepcopy(trainset[i]) for i in poison_ids]
    else:
        poison_set = []
        while poison_num >= len(poison_ids):
            poison_num-=len(poison_ids)
            poison_set.extend([deepcopy(trainset[i]) for i in poison_ids])
        poison_set.extend([deepcopy(trainset[i]) for i in poison_ids[-poison_num:]])
    return poison_set, poison_ids

def extend_source(source_set, source_num):
    "Extend source_set to #source_num samples, allowing more samples to poison"
    if source_num==0:
        return source_set
    else:
        new_source_set = source_set
        while len(new_source_set)<source_num:
            new_source_set.extend(source_set)
        return new_source_set[:source_num]

def prepare_dataset(source_num, trainset, testset, y_target, y_source, patch, random_patch):
    """ prepare benign datasets and source datasets and patched(poisoned) datasets"""
    if random_patch:
        print("Adding patch randomly")
    else:
        print("Adding patch to bottom right")
    base_source_trainset = [data for data in trainset if data[1]==y_source]
    source_testset = [data for data in testset if data[1]==y_source]
    source_trainset = extend_source(base_source_trainset, source_num)
    patch_source_trainset = patch_source(source_trainset, patch, y_target, random_patch)
    patch_source_testset = patch_source(source_testset, patch, y_target, random_patch)
    full_patch_testset = patch_source(testset, patch, y_target, random_patch)
    return source_trainset, source_testset, patch_source_trainset, patch_source_testset, full_patch_testset

def prepare_train_dataset(source_num, trainset, y_target, y_source, patch, random_patch):
    if random_patch:
        print("Adding patch randomly")
    else:
        print("Adding patch to bottom right")
    base_source_trainset = [data for data in trainset if data[1]==y_source]
    source_trainset = extend_source(base_source_trainset, source_num)
    patch_source_trainset = patch_source(source_trainset, patch, y_target, random_patch)
    return source_trainset, patch_source_trainset

def prepare_test_dataset(testset, y_target, y_source, patch, random_patch):
    if random_patch:
        print("Adding patch randomly")
    else:
        print("Adding patch to bottom right")
    source_testset = [data for data in testset if data[1]==y_source]
    patch_source_testset = patch_source(source_testset, patch, y_target, random_patch)
    full_patch_testset = patch_source(testset, patch, y_target, random_patch)
    return source_testset, patch_source_testset, full_patch_testset

class SleeperAgent(Watermark):
    def __init__(self,
                 shadow_model_name,
                 shadow_model_args,
                 shadow_model_ckpt,
                 patch,
                 random_patch,
                 eps,
                 y_target,
                 y_source,
                 poisoned_rate,
                 source_num=0,
                 schedule=None,
                ):
        self.shadow_model_name = shadow_model_name
        self.shadow_model_args = shadow_model_args
        self.shadow_model_ckpt = shadow_model_ckpt
        self.patch = patch
        self.random_patch = random_patch
        self.eps = eps
        self.y_target = y_target
        self.y_source = y_source
        self.poisoned_rate = poisoned_rate
        self.source_num=source_num
        self.schedule = schedule

        self.crafted = False
        self.pretrained = False

        self.loss = nn.CrossEntropyLoss()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._initialize_shadow_model()

    def craft_poison_dataset(self, model, init_model, trainset, craft_iters, retrain_iter_interval, y_target, y_source, poison_num, augment, batch_size, num_workers, retrain_schedule, eps, device):
        """ craft poison dataset """
        _, patch_source_trainset = prepare_train_dataset(self.source_num, trainset, y_target, y_source, self.patch, self.random_patch)
        print(patch_source_trainset[0][0].mean().item())
        poison_set, poison_ids = prepare_poisonset(model, trainset, y_target, poison_num, device)

        source_batch_size = len(patch_source_trainset) // ceil(len(patch_source_trainset) / batch_size)
        source_grad_loader = torch.utils.data.DataLoader(patch_source_trainset, batch_size=source_batch_size, num_workers=num_workers, shuffle=False, drop_last=False)

        source_grad, source_grad_norm = get_gradient(model=model,
                                                    train_loader=source_grad_loader,
                                                    criterion=nn.CrossEntropyLoss(reduction='sum'),
                                                    device=device)
        print("Source grad norm is", source_grad_norm.item())


        poison_deltas = initialize_poison_deltas(poison_num, trainset[0][0].shape, eps, device)

        print(f"len(patch_source_trainset):{len(patch_source_trainset)}, y_source:{y_source}, y_target:{y_target}")

        att_optimizer = torch.optim.Adam([poison_deltas], lr=0.025*batch_size/128, weight_decay=0)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(att_optimizer, milestones=[craft_iters // 2.667,
                                                                                    craft_iters // 1.6,
                                                                                    craft_iters // 1.142],)
        dataloader = torch.utils.data.DataLoader(poison_set, batch_size=batch_size, num_workers=num_workers, drop_last=False, shuffle=False)


        for t in range(1, craft_iters+1):
            base = 0
            target_losses,  poison_correct = 0., 0.
            poison_imgs = []
            model.eval()
            for imgs, targets in dataloader:
                imgs, targets = imgs.to(device), targets.to(device)
                loss, prediction = batched_step(model=model,
                                                inputs=imgs,
                                                labels=targets,
                                                poison_delta=poison_deltas,
                                                poison_slices=list(range(base, base+len(imgs))),
                                                criterion=nn.CrossEntropyLoss(),
                                                target_grad=source_grad,
                                                target_gnorm=source_grad_norm,
                                                augment=augment)
                target_losses += loss
                poison_correct += prediction
                base += len(imgs)
                poison_imgs.append(imgs)

            poison_deltas.grad.sign_()
            att_optimizer.step()
            scheduler.step()
            att_optimizer.zero_grad(set_to_none=False)
            with torch.no_grad():
                poison_imgs = torch.cat(poison_imgs)
                poison_deltas.data = torch.clamp(poison_deltas, min=-eps, max=eps)
                poison_deltas.data = torch.max(torch.min(poison_deltas,1-poison_imgs), -poison_imgs)


            target_losses = target_losses / (len(dataloader))
            poison_acc = poison_correct / len(dataloader.dataset)
            print("craft_iter: %d target_loss: %.3f benign acc of poisoned samples %.3f\n"%(t, target_losses, poison_acc*100.))

            if t % retrain_iter_interval == 0 and t!= craft_iters:
                temp_poison_trainset = generate_poisoned_trainset(trainset, poison_set, poison_deltas, y_target, poison_ids)
                model = init_model(model)
                print("****retraining******\n")
                self._train_model_without_test(
                    model=model,
                    trainset=temp_poison_trainset,
                    augment=augment,
                    device=device,
                    schedule=retrain_schedule)
                print("****retrain complete******\n")

                source_grad, source_grad_norm = get_gradient(model=model,
                                                    train_loader=source_grad_loader,
                                                    criterion=nn.CrossEntropyLoss(reduction='sum'),
                                                    device=device)
                print("Source grad norm is", source_grad_norm.item())

        poison_trainset = PoisonedDatasetSleeperAgent(trainset, poison_set, poison_deltas, y_target, poison_ids)
        aligned_clean_trainset = AlignedCleanDatasetSleeperAgent(trainset, poison_set, y_target, poison_ids)
        return aligned_clean_trainset, poison_trainset

    def init_model(self, model):
        for layer in model.modules():
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
        return model

    def _initialize_shadow_model(self):
        try:
            module = importlib.import_module("wbench.models")
            model_class = getattr(module, self.shadow_model_name)
        except (ImportError, AttributeError):
            try:
                module = importlib.import_module("torchvision.models")
                model_class = getattr(module, self.shadow_model_name)
            except (ImportError, AttributeError):
                raise ValueError(f"Model '{self.shadow_model_name}' not found in 'wbench.models' or 'torchvision.models'.")


        try:
            model = model_class(**self.shadow_model_args)
            print(f"Model '{self.shadow_model_name}' instantiated from config.")
        except Exception as e:
            raise RuntimeError(f"Failed to instantiate model '{self.shadow_model_name}' with args {self.shadow_model_args}: {e}")


        if self.shadow_model_ckpt and os.path.exists(self.shadow_model_ckpt):
            ckpt = torch.load(self.shadow_model_ckpt)
            model_weights = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
            model.load_state_dict(model_weights, strict=True)
            self.pretrained = True
        else:
            print(f"Initializing shadow model WITHOUT loading checkpoint.")

        return model.to(self.device)

    def _train_model_without_test(self, model, trainset, augment, device, schedule):
        epochs, lr, weight_decay, gamma, momentum, miletones, batch_size, num_workers = schedule['epochs'], schedule['lr'], schedule['weight_decay'], schedule['gamma'], schedule['momentum'], schedule['milestones'], schedule['batch_size'], schedule['num_workers']
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, drop_last=True, shuffle=True, num_workers=num_workers)
        opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=miletones, gamma=gamma)

        for epoch in range(1,epochs+1,1):
            train_correct = 0
            train_loss = 0
            model.train()
            for i, (img, y) in enumerate(trainloader):
                with torch.no_grad():
                    img, y = augment(img.to(device)), y.to(device)
                opt.zero_grad()
                outputs = model(img)
                loss = self.loss(outputs, y)
                loss.backward()
                opt.step()
                train_loss += loss.item()*len(y)
                train_correct += (outputs.max(1)[1]==y).sum().item()

            scheduler.step()
            train_loss, train_acc = train_loss/len(trainset), train_correct*100./len(trainset)

            msg =  "Epoch %d"%epoch + time.strftime("[%Y-%m-%d_%H:%M:%S]", time.localtime()) + "train_loss: %.2f, train_acc: %.2f\n"%(train_loss, train_acc)
            print(msg)

        return

    def get_watermarked_train_set(self, train_set):
        image_h = train_set[0][0].shape[1]
        self.augment = RandomTransform(source_size=image_h, target_size=image_h, shift=image_h//4)
        if self.pretrained:
            print("Using pretrained surrogate model, skip pretrain stage.")
        else:
            print("start pretraining")
            self._train_model_without_test(model=self.model,
                                           trainset=train_set,
                                           augment=self.augment,
                                           device=self.device,
                                           schedule=self.schedule['pretrain_schedule'])
        aligned_clean_dataset, self.poisoned_train_dataset = self.craft_poison_dataset(
            model=self.model,
            init_model=self.init_model,
            trainset=train_set,
            craft_iters=self.schedule['craft_iters'],
            retrain_iter_interval=self.schedule['retrain_iter_interval'],
            y_target=self.y_target,
            y_source=self.y_source,
            poison_num=int(self.poisoned_rate*len(train_set)),
            augment=self.augment,
            batch_size=self.schedule['batch_size'],
            num_workers=self.schedule['num_workers'],
            retrain_schedule=self.schedule['retrain_schedule'],
            eps=self.eps,
            device=self.device)
        return aligned_clean_dataset, self.poisoned_train_dataset

    def get_watermarked_test_set(self, test_set):
        non_target_testset_list = [data for data in test_set]
        original_aligned_test_set = ListDataset(non_target_testset_list)
        print(f"Created aligned original test set with {len(original_aligned_test_set)} samples.")
        self.watermarked_test_set = patch_source(
            trainset=non_target_testset_list,
            patch=self.patch,
            target_label=self.y_target,
            random_patch=self.random_patch
        )
        print(f"Created watermarked test set with {len(self.watermarked_test_set)} samples.")
        self.b_test_set = original_aligned_test_set
        self.w_test_set = self.watermarked_test_set
        return original_aligned_test_set, self.watermarked_test_set

    def audit_model(self, model):
        if self.b_test_set is None or self.w_test_set is None:
            raise ValueError("Benign and watermarked test sets are not initialized.")
        if len(self.b_test_set) != len(self.w_test_set):
            raise ValueError("Benign and watermarked datasets must have the same length.")

        print(f"\n--- Starting Model Audit: {model.__class__.__name__} ---")

        poisoned_predicts = 0
        total_samples = 0
        benign_probabilities = []
        watermarked_probabilities = []

        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        benign_loader = DataLoader(self.b_test_set, batch_size=32, shuffle=False)
        watermarked_loader = DataLoader(self.w_test_set, batch_size=32, shuffle=False)

        with torch.no_grad():
            for (b_inputs, _), (w_inputs, target_labels) in tqdm(
                zip(benign_loader, watermarked_loader), total=len(benign_loader), desc="Auditing Model"
            ):
                b_inputs, w_inputs, target_labels = b_inputs.to(self.device), w_inputs.to(self.device), target_labels.to(self.device)

                w_outputs = model(w_inputs)

                _, predicted = torch.max(w_outputs.data, 1)
                total_samples += target_labels.size(0)
                poisoned_predicts += (predicted == target_labels).sum().item()

                w_probs = torch.nn.functional.softmax(w_outputs, dim=1)
                watermarked_probabilities.extend(w_probs[:, self.y_target].cpu().numpy())

                b_outputs = model(b_inputs)
                b_probs = torch.nn.functional.softmax(b_outputs, dim=1)
                benign_probabilities.extend(b_probs[:, self.y_target].cpu().numpy())

        wsr = 100 * poisoned_predicts / total_samples if total_samples > 0 else 0

        audit_results = utils.run_statistical_audit(
            benign_probabilities=benign_probabilities,
            watermarked_probabilities=watermarked_probabilities,
            sample_size = 100,
            num_trials = 100,
            alpha = 0.01,
            threshold = 0.9
        )
        final_audit_results = {'wsr': wsr, **audit_results}

        judgement = audit_results["judgement"]
        pass_rate = audit_results["pass_rate"]

        print(f"Watermark Success Rate: {final_audit_results['wsr']:.2f}")
        print(f"Pass Rate: {pass_rate:.2%} ({audit_results['passed_trials']}/{audit_results['total_trials']} trials passed)")
        print(f"Judgement: The model is likely {'watermarked' if judgement == 'watermarked' else 'benign'}.")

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

            target_label = self.y_target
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

    def get_watermarked_sample(self, img):
        return img