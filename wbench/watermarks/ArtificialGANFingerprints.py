import random
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from .Watermark import Watermark

import math
from torch import nn
import torch.nn.functional as F
from torch.nn.functional import relu, sigmoid
from tabulate import tabulate


class StegaStampEncoder(nn.Module):
    def __init__(
        self,
        resolution=32,
        IMAGE_CHANNELS=1,
        fingerprint_size=100,
        return_residual=False,
    ):
        super(StegaStampEncoder, self).__init__()
        self.fingerprint_size = fingerprint_size
        self.IMAGE_CHANNELS = IMAGE_CHANNELS
        self.return_residual = return_residual
        self.secret_dense = nn.Linear(self.fingerprint_size, 16 * 16 * IMAGE_CHANNELS)

        log_resolution = int(math.log(resolution, 2))
        assert resolution == 2 ** log_resolution, f"Image resolution must be a power of 2, got {resolution}."

        self.fingerprint_upsample = nn.Upsample(scale_factor=(2**(log_resolution-4), 2**(log_resolution-4)))
        self.conv1 = nn.Conv2d(2 * IMAGE_CHANNELS, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 32, 3, 2, 1)
        self.conv3 = nn.Conv2d(32, 64, 3, 2, 1)
        self.conv4 = nn.Conv2d(64, 128, 3, 2, 1)
        self.conv5 = nn.Conv2d(128, 256, 3, 2, 1)
        self.pad6 = nn.ZeroPad2d((0, 1, 0, 1))
        self.up6 = nn.Conv2d(256, 128, 2, 1)
        self.upsample6 = nn.Upsample(scale_factor=(2, 2))
        self.conv6 = nn.Conv2d(128 + 128, 128, 3, 1, 1)
        self.pad7 = nn.ZeroPad2d((0, 1, 0, 1))
        self.up7 = nn.Conv2d(128, 64, 2, 1)
        self.upsample7 = nn.Upsample(scale_factor=(2, 2))
        self.conv7 = nn.Conv2d(64 + 64, 64, 3, 1, 1)
        self.pad8 = nn.ZeroPad2d((0, 1, 0, 1))
        self.up8 = nn.Conv2d(64, 32, 2, 1)
        self.upsample8 = nn.Upsample(scale_factor=(2, 2))
        self.conv8 = nn.Conv2d(32 + 32, 32, 3, 1, 1)
        self.pad9 = nn.ZeroPad2d((0, 1, 0, 1))
        self.up9 = nn.Conv2d(32, 32, 2, 1)
        self.upsample9 = nn.Upsample(scale_factor=(2, 2))
        self.conv9 = nn.Conv2d(32 + 32 + 2 * IMAGE_CHANNELS, 32, 3, 1, 1)
        self.conv10 = nn.Conv2d(32, 32, 3, 1, 1)
        self.residual = nn.Conv2d(32, IMAGE_CHANNELS, 1)

    def forward(self, fingerprint, image):
        fingerprint = relu(self.secret_dense(fingerprint))
        fingerprint = fingerprint.view((-1, self.IMAGE_CHANNELS, 16, 16))
        fingerprint_enlarged = self.fingerprint_upsample(fingerprint)
        inputs = torch.cat([fingerprint_enlarged, image], dim=1)
        conv1 = relu(self.conv1(inputs))
        conv2 = relu(self.conv2(conv1))
        conv3 = relu(self.conv3(conv2))
        conv4 = relu(self.conv4(conv3))
        conv5 = relu(self.conv5(conv4))
        up6 = relu(self.up6(self.pad6(self.upsample6(conv5))))
        merge6 = torch.cat([conv4, up6], dim=1)
        conv6 = relu(self.conv6(merge6))
        up7 = relu(self.up7(self.pad7(self.upsample7(conv6))))
        merge7 = torch.cat([conv3, up7], dim=1)
        conv7 = relu(self.conv7(merge7))
        up8 = relu(self.up8(self.pad8(self.upsample8(conv7))))
        merge8 = torch.cat([conv2, up8], dim=1)
        conv8 = relu(self.conv8(merge8))
        up9 = relu(self.up9(self.pad9(self.upsample9(conv8))))
        merge9 = torch.cat([conv1, up9, inputs], dim=1)
        conv9 = relu(self.conv9(merge9))
        conv10 = relu(self.conv10(conv9))
        residual = self.residual(conv10)
        if not self.return_residual:
            residual = sigmoid(residual)
        return residual


class StegaStampDecoder(nn.Module):
    def __init__(self, resolution=32, IMAGE_CHANNELS=1, fingerprint_size=1):
        super(StegaStampDecoder, self).__init__()
        self.resolution = resolution
        self.IMAGE_CHANNELS = IMAGE_CHANNELS
        self.decoder = nn.Sequential(
            nn.Conv2d(IMAGE_CHANNELS, 32, (3, 3), 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(128, 128, (3, 3), 2, 1),
            nn.ReLU(),
        )
        self.dense = nn.Sequential(
            nn.Linear(resolution * resolution * 128 // 32 // 32, 512),
            nn.ReLU(),
            nn.Linear(512, fingerprint_size),
        )

    def forward(self, image):
        x = self.decoder(image)
        x = x.view(-1, self.resolution * self.resolution * 128 // 32 // 32)
        return self.dense(x)


class ArtificialGANFingerprints(Watermark):
    def __init__(self, watermark_rate: float, random_seed: int, encoder_path: str, decoder_path: str = None,
                 batch_size: int = 64,fingerprint_file: str = None, cuda: int = 0, resolution: int = None):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.encoder_path = encoder_path
        self.decoder_path = decoder_path
        self.batch_size = batch_size
        self.device = torch.device("cpu" if cuda == -1 else f"cuda:{cuda}")

        if fingerprint_file is None:
            raise ValueError("Error")

        self.shared_fingerprint = torch.load(fingerprint_file, map_location="cpu").float()
        assert self.shared_fingerprint.ndim == 1
        self.fingerprint_size = self.shared_fingerprint.shape[0]


        state_dict = torch.load(encoder_path, map_location="cpu")
        self.fingerprint_size = state_dict["secret_dense.weight"].shape[-1]

        decoder_state = torch.load(decoder_path, map_location="cpu") if decoder_path is not None else None
        if resolution is None:
            # The decoder's first dense layer takes (resolution / 32)^2 * 128 features.
            resolution = 512 if decoder_state is None else \
                int(round((decoder_state["dense.0.weight"].shape[1] / 128) ** 0.5 * 32))
        # Official embed_fingerprints.py / detect_fingerprints.py use the StegaStamp training resolution
        # for both the encoder and the decoder.
        self.resolution = resolution

        self.HideNet = StegaStampEncoder(resolution=resolution, IMAGE_CHANNELS=3, fingerprint_size=self.fingerprint_size).to(self.device)
        self.HideNet.load_state_dict(state_dict)
        self.HideNet.eval()

        if decoder_state is not None:
            self.RevealNet = StegaStampDecoder(resolution, 3, self.fingerprint_size).to(self.device)
            self.RevealNet.load_state_dict(decoder_state)
            self.RevealNet.eval()
        else:
            self.RevealNet = None

    def _embed(self, images, fingerprints):
        size = images.shape[-2:]
        if size == (self.resolution, self.resolution):
            return self.HideNet(fingerprints, images)
        # The released encoder works at its training resolution: embed there and add the upsampled
        # fingerprint residual to the full-resolution image.
        low = F.interpolate(images, size=(self.resolution, self.resolution), mode="bilinear",
                            align_corners=False, antialias=True)
        residual = self.HideNet(fingerprints, low) - low
        residual = F.interpolate(residual, size=size, mode="bilinear", align_corners=False)
        return torch.clamp(images + residual, 0, 1)

    def get_watermarked_train_set(self, train_set):
        random.seed(self.random_seed)
        total_len = len(train_set)
        indices = list(range(total_len))
        random.shuffle(indices)
        num_watermarked = int(total_len * self.watermark_rate)
        wm_indices = sorted(indices[:num_watermarked])

        items = [train_set[i] for i in range(total_len)]
        watermarked = {}
        shared_fp = self.shared_fingerprint.to(self.device)

        for start in range(0, len(wm_indices), self.batch_size):
            batch_indices = wm_indices[start:start + self.batch_size]
            batch_imgs = torch.stack([items[i]["image"] for i in batch_indices]).to(self.device)
            batch_fingerprints = shared_fp.unsqueeze(0).expand(len(batch_indices), -1)
            with torch.no_grad():
                watermarked_images = self._embed(batch_imgs, batch_fingerprints)
            for i, global_idx in enumerate(batch_indices):
                watermarked[global_idx] = watermarked_images[i].cpu()

        watermarked_set = []
        for global_idx, item in enumerate(items):
            watermarked_set.append({
                "image": watermarked.get(global_idx, item["image"]),
                "prompt": item["prompt"],
                "watermarked_label": 1 if global_idx in watermarked else 0,
            })

        self.audit_set = [item for item in watermarked_set if item["watermarked_label"] == 1]
        return watermarked_set

    def get_watermarked_sample(self, img: torch.Tensor) -> torch.Tensor:

        img = img.unsqueeze(0).to(self.device)
        fingerprint = self.shared_fingerprint.unsqueeze(0).to(self.device)
        with torch.no_grad():
            wm_img = self._embed(img, fingerprint)
        return wm_img.squeeze(0).cpu()


    def audit_model(self) -> dict:
        if self.audit_set is None:
            raise ValueError("Error")
        if self.RevealNet is None:
            raise ValueError("Error")

        shared_fp = self.shared_fingerprint.to(self.device)
        correct_images = 0
        total_images = 0
        total_bit_acc = 0.0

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

        dataloader = DataLoader(self.audit_set, batch_size=self.batch_size, shuffle=False)

        with torch.no_grad():
            for batch in dataloader:
                images = batch["image"].to(self.device)

                if images.shape[-2:] != (self.resolution, self.resolution):
                    images = F.interpolate(images, size=(self.resolution, self.resolution), mode="bilinear",
                                           align_corners=False, antialias=True)
                batch_size = images.size(0)
                gt_fingerprints = shared_fp.unsqueeze(0).expand(batch_size, -1)

                outputs = self.RevealNet(images)
                preds = (outputs > 0).float()

                diff = torch.abs(preds - gt_fingerprints)
                per_image_bit_acc = 1.0 - diff.mean(dim=1)

                total_bit_acc += per_image_bit_acc.sum().item()
                correct_images += (per_image_bit_acc >= 0.55).sum().item()
                total_images += batch_size

                for acc_val in per_image_bit_acc.cpu().numpy():
                    if acc_val < 0.2:
                        bit_accuracy_ranges["0.0-0.2"] += 1
                    elif acc_val < 0.3:
                        bit_accuracy_ranges["0.2-0.3"] += 1
                    elif acc_val < 0.4:
                        bit_accuracy_ranges["0.3-0.4"] += 1
                    elif acc_val < 0.5:
                        bit_accuracy_ranges["0.4-0.5"] += 1
                    elif acc_val < 0.6:
                        bit_accuracy_ranges["0.5-0.6"] += 1
                    elif acc_val < 0.7:
                        bit_accuracy_ranges["0.6-0.7"] += 1
                    elif acc_val < 0.8:
                        bit_accuracy_ranges["0.7-0.8"] += 1
                    else:
                        bit_accuracy_ranges["0.8-1.0"] += 1

                    if acc_val>0.55:
                        count_above_055+=1

        avg_bit_acc = total_bit_acc / total_images if total_images > 0 else 0.0
        acc = correct_images / total_images if total_images > 0 else 0.0


        headers = ["Accuracy Range", "Image Count"]
        table_data = []
        for key in sorted(bit_accuracy_ranges.keys()):
            table_data.append([key, bit_accuracy_ranges[key]])


        vsr  = 0
        if acc > 0.75:
            vsr =1

        return {
            "Bit Accuracy Ranges": bit_accuracy_ranges,
            "Bit Accuracy": round(avg_bit_acc, 4),
            "Correct Images": correct_images,
            "Total Images": total_images,
            "TPR": round(acc, 4),
            "TPR Images":count_above_055,
            "VSR":vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass
