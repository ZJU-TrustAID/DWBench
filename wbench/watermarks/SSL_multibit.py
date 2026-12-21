from typing import Tuple
import torch
import random
import os
from torchvision.transforms import ToPILImage
from PIL import Image
from scipy.optimize import root_scalar
from scipy.special import betainc
from scipy.stats import ortho_group
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
import pandas as pd
pd.options.display.float_format = "{:,.3f}".format
import json
import re
from .Watermark import Watermark
import pandas as pd
from torchvision.transforms import ToPILImage
from torchvision import transforms
import timm
from torchvision import models
from torchvision.transforms import functional
from torch.autograd.variable import Variable
from tqdm import tqdm
from tabulate import tabulate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORMALIZE_IMAGENET = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
image_mean = torch.Tensor(NORMALIZE_IMAGENET.mean).view(-1, 1, 1).to(device)
image_std = torch.Tensor(NORMALIZE_IMAGENET.std).view(-1, 1, 1).to(device)
default_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((512, 512)),
    NORMALIZE_IMAGENET,
])
from argparse import Namespace

params = Namespace(

    save_images=False,
    evaluate=False,
    decode_only=False,
    verbose=1,


    msg_type="bit",
    msg_path=None,
    num_bits=30,


    target_psnr=42.0,
    target_fpr=1e-6,


    epochs=100,
    data_augmentation="none",
    optimizer="Adam,lr=0.01",
    scheduler=None,
    batch_size=1,
    lambda_w=1.0,
    lambda_i=1.0
)


def parse_params(s):
    """
    Parse parameters into a dictionary, used for optimizer and scheduler parsing.
    Example: 
        "SGD,lr=0.01" -> {"name": "SGD", "lr": 0.01}
    """
    s = s.replace(' ', '').split(',')
    params = {}
    params['name'] = s[0]
    for x in s[1:]:
        x = x.split('=')
        params[x[0]]=float(x[1])
    return params
def build_lr_scheduler(name, optimizer, **lr_scheduler_params):
    """ Build scheduler from a dictionary of parameters """
    if hasattr(torch.optim.lr_scheduler, name):
        return getattr(torch.optim.lr_scheduler, name)(optimizer, **lr_scheduler_params)
    raise ValueError(f'Unknown LR scheduler "{name}"')
def build_optimizer(name, model_params, **optim_params):
    """ Build optimizer from a dictionary of parameters """
    if hasattr(torch.optim, name):
        return getattr(torch.optim, name)(model_params, **optim_params)
    raise ValueError(f'Unknown optimizer "{name}"')
def psnr_clip(x, y, target_psnr):
    """
    Clip x so that PSNR(x,y)=target_psnr
    Args:
        x: Image tensor with values approx. between [-1,1]
        y: Image tensor with values approx. between [-1,1], ex: original image
        target_psnr: Target PSNR value in dB
    """
    delta = x - y
    delta = 255 * (delta * image_std)
    psnr = 20*np.log10(255) - 10*torch.log10(torch.mean(delta**2))
    if psnr<target_psnr:
        delta = (torch.sqrt(10**((psnr-target_psnr)/10))) * delta
    psnr = 20*np.log10(255) - 10*torch.log10(torch.mean(delta**2))
    delta = (delta / 255.0) / image_std
    return y + delta

def round_pixel(x):
    """
    Round pixel values to nearest integer.
    Args:
        x: Image tensor with values approx. between [-1,1]
    Returns:
        y: Rounded image tensor with values approx. between [-1,1]
    """
    x_pixel = 255 * unnormalize_img(x)
    y = torch.round(x_pixel).clamp(0, 255)
    y = normalize_img(y/255.0)
    return y
class SSIMAttenuation:

    def __init__(self, window_size=17, sigma=1.5, device="cpu"):
        """ Self-similarity attenuation, to make sure that the augmentations occur high-detail zones. """
        self.window_size = window_size
        _1D_window = torch.Tensor(
            [np.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)]
            ).to(device, non_blocking=True)
        _1D_window = (_1D_window/_1D_window.sum()).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        self.window = Variable(_2D_window.expand(3, 1, window_size, window_size).contiguous())

    def heatmap(self, img1, img2):
        """
        Compute the SSIM heatmap between 2 images, based upon https://github.com/Po-Hsun-Su/pytorch-ssim
        Args:
            img1: Image tensor with values approx. between [-1,1]
            img2: Image tensor with values approx. between [-1,1]
            window_size: Size of the window for the SSIM computation
        """
        window = self.window
        window_size = self.window_size
        mu1 = F.conv2d(img1, window, padding = window_size//2, groups = 3)
        mu2 = F.conv2d(img2, window, padding = window_size//2, groups = 3)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1*mu2

        sigma1_sq = F.conv2d(img1*img1, window, padding = window_size//2, groups = 3) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, window, padding = window_size//2, groups = 3) - mu2_sq
        sigma12 = F.conv2d(img1*img2, window, padding = window_size//2, groups = 3) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
        return ssim_map

    def apply(self, x, y):
        """
        Attenuate x using SSIM heatmap to concentrate changes of y wrt. x around edges
        Args:
            x: Image tensor with values approx. between [-1,1]
            y: Image tensor with values approx. between [-1,1], ex: original image
        """
        delta = x - y
        ssim_map = self.heatmap(x, y)
        ssim_map = torch.sum(ssim_map, dim=1, keepdim=True)
        ssim_map = torch.clamp_min(ssim_map,0)
        delta = delta*ssim_map
        return y + delta

def get_linear_layer(weight, bias):
    """ Create a linear layer from weight and bias matrices """
    dim_out, dim_in = weight.shape
    layer = nn.Linear(dim_in, dim_out)
    layer.weight = nn.Parameter(weight)
    layer.bias = nn.Parameter(bias)
    return layer
def unnormalize_img(x):
    """ Unnormalize image to [0,1] """
    return (x.to(device) * image_std) + image_mean
def normalize_img(x):
    """ Normalize image to approx. [-1,1] """
    return (x.to(device) - image_mean) / image_std

def generate_messages(n, k, message_path="message.pth"):

    base_msg = torch.load(message_path)
    assert base_msg.shape[0] == k, f"Expected message length {k}, got {base_msg.shape[0]}"
    msgs = base_msg.unsqueeze(0).repeat(n, 1)
    return msgs, base_msg
def generate_carriers(k, d, output_fpath=None):
    """
    Generate k random orthonormal vectors of size d.
    Args:
        k: number of bits to watermark
        d: dimension of the watermarking space
        output_fpath: path where the tensor is saved
    Returns:
        tensor KxD
    """
    assert k<=d
    if k==1:
        carriers = torch.randn(1, d)
        carriers /= torch.norm(carriers, dim=1, keepdim=True)
    else:
        carriers = ortho_group.rvs(d)[:k,:]
        carriers = torch.tensor(carriers, dtype=torch.float)
    if output_fpath is not None:
        torch.save(carriers, output_fpath)
    return carriers
class NormLayerWrapper(nn.Module):
    """
    Wraps backbone model and normalization layer
    """
    def __init__(self, backbone, head):
        super(NormLayerWrapper, self).__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        output = self.backbone(x)
        return self.head(output)
def build_backbone(path, name):
    """ Build a pretrained torchvision backbone from its name.

    Args:
        path: path to the checkpoint, can be an URL
        name: name of the architecture from torchvision (see https://pytorch.org/vision/stable/models.html)
        or timm (see https://rwightman.github.io/pytorch-image-models/models/).
        We highly recommand to use Resnet50 architecture as available in torchvision.
        Using other architectures (such as non-convolutional ones) might need changes in the implementation.
    """
    if hasattr(models, name):
        model = getattr(models, name)(pretrained=True)
    else:

        if name in timm.list_models():
            model = timm.models.create_model(name, num_classes=0)
        else:
            raise NotImplementedError('Model %s does not exist in torchvision'%name)
    model.head = nn.Identity()
    model.fc = nn.Identity()
    if path is not None:
        if path.startswith("http"):
            checkpoint = torch.hub.load_state_dict_from_url(path, progress=False, map_location=device)
        else:
            checkpoint = torch.load(path, map_location=device)
        state_dict = checkpoint
        for ckpt_key in ['state_dict', 'model_state_dict', 'teacher']:
            if ckpt_key in checkpoint:
                state_dict = checkpoint[ckpt_key]
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
        msg = model.load_state_dict(state_dict, strict=False)
    return model.to(device, non_blocking=True)
def string_to_binary(st):
    """ String to binary """
    return ''.join(format(ord(i), '08b') for i in st)

def binary_to_string(bi):
    """ Binary to string """
    return ''.join(chr(int(byte,2)) for byte in [bi[ii:ii+8] for ii in range(0,len(bi),8)] )
def decode_multibit(imgs, carrier, model):
    """
    multi-bit watermarking decoding.

    Args:
        imgs: List of PIL images
        carrier (tensor of size KxD): K carriers of dimension D, each one determines a bit
        model: Neural net model to extract the features

    Returns:
        List of decoded datum as a dictionary for each image.
        Contains the following fields:
            - msg: message extracted from the watermark as a tensor of booleans
    """
    decoded_data = []
    for ii, img in enumerate(imgs):

        # decode.py: images are ImageNet-normalized (utils_img.default_transform) before the backbone.
        img = NORMALIZE_IMAGENET(img.to(device)).unsqueeze(0)
        ft = model(img)
        dot_product = ft @ carrier.T
        msg = torch.sign(dot_product).squeeze() > 0
        msg = msg.cpu()
        decoded_data.append({'index': ii, 'msg': msg})

    return decoded_data
def load_normalization_layer(path, mode='whitening'):
    """ Loads the normalization layer from a checkpoint and returns the layer. """
    checkpoint = torch.load(path, map_location=device)
    if mode=='whitening':

        D = checkpoint['weight'].shape[1]
        weight = torch.nn.Parameter(D*checkpoint['weight'])
        bias = torch.nn.Parameter(D*checkpoint['bias'])
    else:
        weight = checkpoint['weight']
        bias = checkpoint['bias']
    return get_linear_layer(weight, bias).to(device, non_blocking=True)
def decode_multibit_from_imgs(imgs, carrier, model, msg_type='bit', filenames=None):
    decoded_data = decode_multibit(imgs, carrier, model)

    df = pd.DataFrame(decoded_data)

    df['msg'] = df['msg'].apply(
        lambda x: ''.join(map(str, x.type(torch.int).tolist()))
    )

    if msg_type == 'text':
        df['msg'] = df['msg'].apply(binary_to_string)

    return df
class DifferentiableDataAugmentation:
    def __init__(self):
        pass

    def sample_params(self, x, seed=None):
        """ Sample parameters for a given data augmentation """
        return 0

    def apply(self, x, params):
        """ Apply data augmentation to image """
        assert params == 0
        return x

    def __call__(self, x, params):
        return self.apply(x, params)

class All(DifferentiableDataAugmentation):

    def __init__(self, degrees=30, crop_scale=(0.2, 1.0), crop_ratio=(3 / 4, 4 / 3), resize_scale=(0.2, 1.0),
                 blur_size=17, flip=True, interpolation='bilinear'):
        """
        Apply a data augmentations, chosen at random between none, rotation, crop, resize, blur, with random parameters.

        Args:
            degrees (float): Amplitude of rotation augmentation (in ±degrees)
            crop_scale (tuple of float): Lower and upper bounds for the random area of the crop before resizing
            crop_ratio (tuple of float): Lower and upper bounds for the random aspect ratio of the crop, before resizing
            resize_scale (tuple of float): Lower and upper bounds for the random area of the resizing
            blur_size (int): Upper bound of the size of the blur kernel (sigma=ksize*0.15+0.35 and ksize=(sigma-0.35)/0.15)
            flip (boolean): whether to apply random horizontal flip
        """
        self.degrees = degrees
        self.crop_scale = crop_scale
        self.crop_ratio = crop_ratio
        self.resize_scale = resize_scale
        self.blur_size = blur_size
        self.flip = flip
        self.interpolation = functional.InterpolationMode(interpolation)

    def sample_params(self, x):

        ps = np.array([1, 1, 1, 1, 1])
        ps = ps / ps.sum()
        augm_type = np.random.choice(['none', 'rotation', 'crop', 'resize', 'blur'], p=ps)

        f = np.random.rand() > 0.5 if self.flip else 0

        if augm_type == 'none':
            return augm_type, 0, f
        elif augm_type == 'rotation':
            d = np.random.vonmises(0, 1) * self.degrees / np.pi
            return augm_type, d, f
        elif augm_type in ['crop', 'resize']:
            width, height = functional.get_image_size(x)
            area = height * width
            target_area = np.random.uniform(*self.crop_scale) * area
            aspect_ratio = np.exp(np.random.uniform(np.log(self.crop_ratio[0]), np.log(self.crop_ratio[1])))
            tw = int(np.round(np.sqrt(target_area * aspect_ratio)))
            th = int(np.round(np.sqrt(target_area / aspect_ratio)))
            if augm_type == 'crop':
                i = np.random.randint(0, max(min(height - th + 1, height - 1), 0) + 1)
                j = np.random.randint(0, max(min(width - tw + 1, width - 1), 0) + 1)
                return augm_type, (i, j, th, tw), f
            elif augm_type == 'resize':
                s = np.random.uniform(*self.resize_scale)
                return augm_type, (s, th, tw), f
        elif augm_type == 'blur':
            b = np.random.randint(1, self.blur_size + 1)
            b = b - (1 - b % 2)
            return augm_type, b, f

    def apply(self, x, augmentation):
        augm_type, param, f = augmentation
        if augm_type == 'blur':
            x = functional.gaussian_blur(x, param)
        if augm_type == 'rotation':
            x = functional.rotate(x, param, interpolation=self.interpolation)

        elif augm_type == 'crop':
            x = functional.crop(x, *param)
        elif augm_type == 'resize':
            s, h, w = param
            x = functional.resize(x, int((s ** 0.5) * min(h, w)), interpolation=self.interpolation)
        x = functional.hflip(x) if f else x
        return x
def watermark_multibit(img_loader, msgs, carrier, model, transform, params):
    """
    multi-bit watermarking of a batch of images.

    Args:
        img_loader: Dataloader of the images to be watermarked
        msgs (boolean tensor of size NxK): messages to be encoded in the N images
        carrier (tensor of size KxD): K carriers of dimension D, each one determines a bit
        model: Neural net model to extract the features
        transform: Differentiable augmentation with fixed output size -> 1xCxWxH
        params: Must contain batch_size, optimizer, scheduler, epochs, lambda_w, lambda_i, verbose

    Returns:
        imgs: Watermarked images as a list of unnormalized (distributed around [-1, 1]) pytorch tensors
    """

    def message_loss(ft, carrier, msgs, m=5):
        dot_products = ft @ carrier.T
        msg_signs = 2*msgs.type(torch.float)-1
        return torch.sum(torch.clamp(m-dot_products*msg_signs, min=0)) / msg_signs.size(-1)

    ssim = SSIMAttenuation(device=device)
    pt_imgs_out = []

    for batch_iter, batch in enumerate(tqdm(img_loader)):


        images = batch['image']
        max_res = max([img.shape[-1]*img.shape[-2] for img in images])
        if max_res > 1e6:
            print('WARNING: One or more of the images is high resolution, it can be too large to be processed by the GPU.')


        batch_imgs_orig = [x.to(device, non_blocking=True).unsqueeze(0) for x in images]
        batch_imgs = [x.clone() for x in batch_imgs_orig]
        for i in range(len(batch_imgs)):
            batch_imgs[i].requires_grad = True
        N = len(img_loader.dataset)
        B = params.batch_size
        batch_msgs = msgs[batch_iter*B : min((batch_iter+1)*B, N)].to(device, non_blocking=True)
        optimizer = build_optimizer(model_params=batch_imgs, **parse_params(params.optimizer))
        if params.scheduler is not None:
            scheduler = build_lr_scheduler(optimizer=optimizer, **parse_params(params.scheduler))


        for iteration in range(params.epochs):

            batch = []
            for ii, x in enumerate(batch_imgs):
                x = ssim.apply(x, batch_imgs_orig[ii])
                x = psnr_clip(x, batch_imgs_orig[ii], params.target_psnr)
                if ii==0:
                    aug_params = transform.sample_params(x)
                aug_img = transform(x, aug_params)
                batch.append(aug_img)
            batch = torch.cat(batch, dim=0)

            ft = model(batch)

            loss_w = message_loss(ft, carrier, batch_msgs)
            loss_i = 0
            for ii in range(len(batch_imgs)):
                loss_i += torch.norm(batch_imgs[ii] - batch_imgs_orig[ii])**2
            loss = params.lambda_w*loss_w + params.lambda_i*loss_i

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if params.scheduler is not None:
                scheduler.step()

            if params.verbose>1:
                logs = {
                    "keyword": "img_optim",
                    "batch": batch_iter,
                    "iteration": iteration,
                    "loss": loss.item(),
                    "loss_w": loss_w.item(),
                    "loss_i": loss_i.item(),
                }
                if params.verbose>2:
                    dot_product = (ft @ carrier.T)
                    decoded_msgs = torch.sign(dot_product) > 0
                    diff = (~torch.logical_xor(batch_msgs, decoded_msgs))
                    bit_accs = torch.sum(diff, dim=-1)/diff.shape[-1]
                    logs["bit_acc_avg"] = torch.mean(bit_accs).item()
                    logs["R_min_max"] = (torch.min(bit_accs).item(), torch.max(bit_accs).item())
                print("__log__:%s" % json.dumps(logs))

        for ii,x in enumerate(batch_imgs):
            x = ssim.apply(x, batch_imgs_orig[ii])
            x = psnr_clip(x, batch_imgs_orig[ii], params.target_psnr)
            x = round_pixel(x)
            pt_imgs_out.append(x.squeeze(0).detach().cpu())

    return pt_imgs_out


class SSL_multibit(Watermark):
    def __init__(
        self,
        watermark_rate: float,
        random_seed: int = 42,
        model_name: str = 'resnet50',
        model_path: str = "models/dino_r50_plus.pth",
        normlayer_path: str = "normlayers/out2048_yfcc_orig.pth",
        carrier_dir: str = "carriers/",
        msg_type: str = "bit",
        num_bits: int = 30,
        target_psnr: float = 42.0,
        batch_size: int = 1,
        message_path: str = "carriers/message.pth",
    ):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.audit_set = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.model_path = model_path
        self.normlayer_path = normlayer_path
        self.carrier_dir = carrier_dir
        self.msg_type = msg_type
        self.num_bits = num_bits
        self.target_psnr = target_psnr
        self.batch_size = batch_size
        self.backbone_model = None
        self.carrier = None
        self._build_model_and_carrier()
        self.message_path = message_path

    def _build_model_and_carrier(self):
        if self.backbone_model is None:
            backbone = build_backbone(path=self.model_path, name=self.model_name)
            normlayer = load_normalization_layer(path=self.normlayer_path)
            model = NormLayerWrapper(backbone, normlayer)
            for p in model.parameters():
                p.requires_grad = False
            model.eval()
            self.backbone_model = model.to(self.device)

        D = self.backbone_model(torch.zeros((1, 3, 224, 224)).to(self.device)).size(-1)
        K = self.num_bits
        carrier_path = os.path.join(self.carrier_dir, f'carrier_{K}_{D}.pth')
        if os.path.exists(carrier_path):
            carrier = torch.load(carrier_path)
        else:
            os.makedirs(self.carrier_dir, exist_ok=True)
            carrier = generate_carriers(K, D, output_fpath=carrier_path)
        self.carrier = carrier.to(self.device)

    def get_watermarked_sample(self, img: torch.Tensor) -> torch.Tensor:
        self.backbone_model.eval()

        # encode.py works on ImageNet-normalized images and main_multibit.py unnormalizes the output.
        img_input = NORMALIZE_IMAGENET(img.to(self.device))
        msg, _ = generate_messages(
            1, self.num_bits, message_path=self.message_path
        )

        class SingleSampleDataset(torch.utils.data.Dataset):
            def __init__(self, image, message):
                self.data = [{"image": image, "message": message}]
            def __len__(self): return 1
            def __getitem__(self, idx): return self.data[idx]

        dataset = SingleSampleDataset(img_input, msg)
        pseudo_loader = torch.utils.data.DataLoader(dataset, batch_size=1)


        data_aug = All()

        params = type('params', (), {
            'epochs': 100,
            'optimizer': 'Adam,lr=0.01',
            'scheduler': None,
            'target_psnr': self.target_psnr,
            'lambda_w': 5e4,
            'lambda_i': 1.0,
            'verbose': 0,
            'save_images': False,
            'batch_size': 1
        })()

        pt_imgs_out = watermark_multibit(
            pseudo_loader, msg, self.carrier,
            self.backbone_model, data_aug, params
        )

        return unnormalize_img(pt_imgs_out[0]).squeeze(0).clamp(0, 1).cpu()


    def get_watermarked_train_set(self, train_set):

        total_len = len(train_set)
        random.seed(self.random_seed)
        indices = list(range(total_len))
        random.shuffle(indices)
        num_watermarked = int(total_len * self.watermark_rate)
        wm_indices = set(indices[:num_watermarked])

        watermarked_set = []

        for idx, item in enumerate(train_set):
            img = item["image"]
            prompt = item["prompt"]

            if idx in wm_indices:
                img = self.get_watermarked_sample(img)

            watermarked_set.append({"image": img, "prompt": prompt})

        self.audit_set = [watermarked_set[i] for i in wm_indices]

        return watermarked_set


    def audit_model(self) -> dict:
        if self.audit_set is None:
            raise ValueError("audit_set is none")

        df = decode_multibit_from_imgs(
            [x["image"] for x in self.audit_set],
            self.carrier,
            self.backbone_model,
            self.msg_type
        )
        if os.path.exists(self.message_path):
            message_tensor = torch.load(self.message_path)
            assert message_tensor.ndim == 1 and message_tensor.shape[0] == self.num_bits, \
                f"Message must be 1D of length {self.num_bits}"
            self.mgs = message_tensor.bool().to(self.device)
        else:
            raise FileNotFoundError(f"message_path not found: {self.message_path}")

        decoded_msgs = np.array([
            np.array(list(s), dtype=int).astype(bool)
            for s in df['msg']
        ])

        gt = self.mgs.cpu().numpy().astype(bool)

        accuracy = (decoded_msgs == gt).all(axis=1).mean()
        bit_accuracy = (decoded_msgs == gt).mean()
        per_sample_bit_acc = (decoded_msgs == gt).mean(axis=1)

        bit_accuracy_ranges = {
            "0.0-0.2": 0,
            "0.2-0.3": 0,
            "0.3-0.4": 0,
            "0.4-0.5": 0,
            "0.5-0.6": 0,
            "0.6-0.7": 0,
            "0.7-0.8": 0,
            "0.8-1.0": 0
        }
        count_above_055 = 0
        for acc in per_sample_bit_acc:
            if 0.0 <= acc < 0.2:
                bit_accuracy_ranges["0.0-0.2"] += 1
            elif 0.2 <= acc < 0.3:
                bit_accuracy_ranges["0.2-0.3"] += 1
            elif 0.3 <= acc < 0.4:
                bit_accuracy_ranges["0.3-0.4"] += 1
            elif 0.4 <= acc < 0.5:
                bit_accuracy_ranges["0.4-0.5"] += 1
            elif 0.5 <= acc < 0.6:
                bit_accuracy_ranges["0.5-0.6"] += 1
            elif 0.6 <= acc < 0.7:
                bit_accuracy_ranges["0.6-0.7"] += 1
            elif 0.7 <= acc < 0.8:
                bit_accuracy_ranges["0.7-0.8"] += 1
            elif 0.8 <= acc <= 1.0:
                bit_accuracy_ranges["0.8-1.0"] += 1

            if acc>0.55:
                count_above_055 +=1
        headers = ["Metric"] + list(bit_accuracy_ranges.keys())
        row_counts = ["Image Count"] + [str(v) for v in bit_accuracy_ranges.values()]
        table = tabulate([row_counts], headers=headers, tablefmt="grid")


        vsr = 0
        if float(count_above_055/len(self.audit_set))>0.75:
            vsr = 1

        return {
            "Bit Accuracy": round(float(bit_accuracy), 4),
            "bit_accuracy_ranges": bit_accuracy_ranges,
            "count > 055": count_above_055,
            "TPR": float(count_above_055/len(self.audit_set)),
            "VSR": vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass
