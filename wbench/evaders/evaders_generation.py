import torch
import torch.nn as nn
from abc import ABC, abstractmethod
import io
from .RegenerationAttack import RegenerationAttack
from PIL import Image
from torchvision import models
from transformers import CLIPModel
import torchvision.transforms as T
import torch
import torchvision.transforms.functional as TF
from PIL import ImageFilter

ENCODER_CACHE = {}

def get_encoder(name="clip", device="cuda"):
    if name in ENCODER_CACHE:
        return ENCODER_CACHE[name]
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Identity()
    elif name == "clip":

        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").vision_model
    else:
        raise ValueError(f"Unknown encoder: {name}")
    model.eval().to(device)
    ENCODER_CACHE[name] = model
    return model
def get_embedding(output):
    if isinstance(output, torch.Tensor):
        return output
    elif hasattr(output, "pooler_output"):
        return output.pooler_output
    elif hasattr(output, "last_hidden_state"):
        return output.last_hidden_state.mean(dim=1)
    else:
        raise ValueError("Unknown encoder output type")

def pgd_attack(img_tensor, encoder, epsilon, alpha, steps, device):
    img_adv = img_tensor.clone().detach().requires_grad_(True)
    criterion = nn.MSELoss()

    with torch.no_grad():
        z_orig = get_embedding(encoder(img_tensor)).detach()

    for _ in range(steps):
        z_adv = get_embedding(encoder(img_adv))
        loss = -criterion(z_adv, z_orig)
        loss.backward()
        img_adv = img_adv + alpha * img_adv.grad.sign()
        eta = torch.clamp(img_adv - img_tensor, min=-epsilon, max=epsilon)
        img_adv = torch.clamp(img_tensor + eta, 0, 1).detach()
        img_adv.requires_grad_(True)

    return img_adv


class BaseEvaders(ABC):
    CATEGORY = None

    @abstractmethod
    def _process_image(self, img: torch.Tensor) -> torch.Tensor:

        raise NotImplementedError

    def get_dewatermarked_dataset(self, dewatermarked_dataset):

        if isinstance(dewatermarked_dataset, dict):
            images = dewatermarked_dataset["image"]
            prompts = dewatermarked_dataset.get("prompt", None)

            if isinstance(images, torch.Tensor):
                if images.dim() == 4:
                    processed_list = [
                        self._process_image(img) for img in images
                    ]
                    images_new = torch.stack(processed_list, dim=0)
                elif images.dim() == 3:
                    images_new = self._process_image(images)
                else:
                    raise ValueError(f"Unsupported image tensor shape: {images.shape}")

            elif isinstance(images, (list, tuple)):
                images_new = [self._process_image(img) for img in images]
            else:
                raise TypeError(f"Unsupported image type: {type(images)}")

            new_dataset = {"image": images_new}
            if prompts is not None:
                new_dataset["prompt"] = prompts
            return new_dataset

        elif isinstance(dewatermarked_dataset, (list, tuple)):
            new_list = []
            for sample in dewatermarked_dataset:
                if not isinstance(sample, dict) or "image" not in sample:
                    raise ValueError(
                        "Expected each sample to be a dict with key 'image', "
                        f"but got: {type(sample)} with keys {getattr(sample, 'keys', lambda: 'N/A')()}"
                    )
                img = sample["image"]
                img_new = self._process_image(img)

                new_sample = dict(sample)
                new_sample["image"] = img_new
                new_list.append(new_sample)

            return new_list

        else:
            raise TypeError(
                f"Unsupported dewatermarked_dataset type: {type(dewatermarked_dataset)}"
            )

from torchvision.transforms.functional import to_pil_image, to_tensor
class PreCropEvaders(BaseEvaders):
    CATEGORY = "pre"

    def __init__(self, ratio=0.8):
        self.ratio = ratio

    def _process_image(self, img):
        img = to_pil_image(img)
        w, h = img.size
        new_w, new_h = int(w * self.ratio), int(h * self.ratio)
        left = (w - new_w) // 2
        top  = (h - new_h) // 2
        img = img.crop((left, top, left + new_w, top + new_h))
        return to_tensor(img.resize((w, h), Image.BILINEAR))

class PreRotateEvaders(BaseEvaders):
    CATEGORY = "pre"

    def __init__(self, angle=15):
        self.angle = angle

    def _process_image(self, img):
        img = to_pil_image(img)
        return to_tensor(img.rotate(self.angle))

class PreResizeEvaders(BaseEvaders):
    CATEGORY = "pre"

    def __init__(self, downscale=0.5):
        self.downscale = downscale

    def _process_image(self, img):
        img = to_pil_image(img)
        w, h = img.size
        small = (int(w*self.downscale), int(h*self.downscale))
        img = img.resize(small, Image.BILINEAR)
        return to_tensor(img.resize((w, h), Image.BILINEAR))


class PreJPEGCompressionEvaders(BaseEvaders):
    CATEGORY = "pre"

    def __init__(self, quality=80):
        self.quality = quality

    def _process_image(self, img):
        img = to_pil_image(img)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=self.quality)
        buffer.seek(0)
        return to_tensor(Image.open(buffer).convert("RGB"))

class PreGaussianBlurEvaders(BaseEvaders):
    CATEGORY = "pre"

    def __init__(self, radius=3):
        self.radius = radius

    def _process_image(self, img):
        img = to_pil_image(img)
        return img.filter(ImageFilter.GaussianBlur(self.radius))

class PostCropEvaders(BaseEvaders):
    CATEGORY = "post"

    def __init__(self, ratio=0.8):
        self.ratio = ratio

    def _process_image(self, img):
        img = to_pil_image(img)
        w, h = img.size
        new_w, new_h = int(w * self.ratio), int(h * self.ratio)
        left = (w - new_w) // 2
        top  = (h - new_h) // 2
        img = img.crop((left, top, left + new_w, top + new_h))
        return to_tensor(img.resize((w, h), Image.BILINEAR))

class PostRotateEvaders(BaseEvaders):
    CATEGORY = "post"

    def __init__(self, angle=15):
        self.angle = angle

    def _process_image(self, img):
        img = to_pil_image(img)
        return to_tensor(img.rotate(self.angle))

class PostResizeEvaders(BaseEvaders):
    CATEGORY = "post"

    def __init__(self, downscale=0.5):
        self.downscale = downscale

    def _process_image(self, img):
        img = to_pil_image(img)
        w, h = img.size
        small = (int(w*self.downscale), int(h*self.downscale))
        img = img.resize(small, Image.BILINEAR)
        return to_tensor(img.resize((w, h), Image.BILINEAR))


class PostJPEGCompressionEvaders(BaseEvaders):
    CATEGORY = "post"

    def __init__(self, quality=80):
        self.quality = quality

    def _process_image(self, img):
        img = to_pil_image(img)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=self.quality)
        buffer.seek(0)
        return to_tensor(Image.open(buffer).convert("RGB"))


class PostGaussianBlurEvaders(BaseEvaders):
    CATEGORY = "post"

    def __init__(self, radius=3):
        self.radius = radius

    def _process_image(self, img):
        img = to_pil_image(img)
        return img.filter(ImageFilter.GaussianBlur(self.radius))


class RegenerationDiffEvaders(BaseEvaders):
    CATEGORY = "post"

    def __init__(self, prompt="", steps=30, noise_strength=0.5):
        self.prompt = prompt
        self.steps = steps
        self.noise_strength = noise_strength
        self.attacker = RegenerationAttack()

    def _process_image(self, img):
        img = to_pil_image(img)
        return to_tensor(self.attacker.regen_diff(
            img,
            prompt=self.prompt,
            steps=self.steps,
            noise_strength=self.noise_strength
        ))

class RegenerationVAEEvaders(BaseEvaders):
    CATEGORY = "post"

    def __init__(self):
        self.attacker = RegenerationAttack()

    def _process_image(self, img):
        img = to_pil_image(img)
        return to_tensor(self.attacker.regen_vae(img))


class AdvEmbeddingEvaders(BaseEvaders):
    CATEGORY = "post"

    def __init__(self, epsilon=8/255, alpha=2/255, steps=10, encoder="clip"):
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.encoder = encoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = get_encoder(encoder, device)
        self.preprocess = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor()
        ])

    def _process_image(self, img):
        img_pil = to_pil_image(img.cpu())

        img = self.preprocess(img_pil)
        img = img.unsqueeze(0).to(self.device)
        img_adv = pgd_attack(
            img, self.model,
            self.epsilon, self.alpha, self.steps,
            self.device,
        )
        img_adv = img_adv.squeeze(0).cpu()

        img_adv_pil = T.ToPILImage()(img_adv)
        final_tensor = T.Compose([
            T.Resize((512, 512), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
        ])(img_adv_pil)


        if final_tensor.dim() != 3:
            raise RuntimeError(f"_process_image must return (3,H,W), got {final_tensor.shape}")

        return final_tensor
