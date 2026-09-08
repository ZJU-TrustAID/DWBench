import os
import gc
import cv2
import time
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from itertools import chain

from wbench.watermarks.watermark_model.models.rivagan.adversary import Adversary, Critic
from wbench.watermarks.watermark_model.models.rivagan.attention import AttentiveEncoder, AttentiveDecoder
from wbench.watermarks.watermark_model.models.rivagan.dense import DenseEncoder2D, DenseDecoder2D
from wbench.watermarks.watermark_model.models.rivagan.dataloader import load_train_val
from wbench.watermarks.watermark_model.models.rivagan.noise import Crop2D, Scale2D, Compression2D
from wbench.watermarks.watermark_model.models.rivagan.utils import mjpeg, ssim, psnr
def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_acc(y_true, y_pred):
    return (y_pred >= 0.0).eq(y_true >= 0.5).sum().float().item() / y_pred.numel()

def make_pair(frames, data_dim, use_bit_inverse=True, multiplicity=1):
    frames = torch.cat([frames] * multiplicity, dim=0).cuda()
    data = torch.randint(0, 2, (frames.size(0), data_dim), dtype=torch.float).cuda()
    if use_bit_inverse:
        frames = torch.cat([frames, frames], dim=0)
        data = torch.cat([data, 1.0 - data], dim=0)
    return frames, data


class RivaGANImage:
    def __init__(self, model="attention", data_dim=32):
        self.model = model
        self.data_dim = data_dim
        self.adversary = Adversary().cuda()
        self.critic = Critic().cuda()
        if model == "attention":
            self.encoder = AttentiveEncoder(data_dim=data_dim).cuda()
            self.decoder = AttentiveDecoder(self.encoder).cuda()
        elif model == "dense":
            self.encoder = DenseEncoder2D(data_dim=data_dim).cuda()
            self.decoder = DenseDecoder2D(data_dim=data_dim).cuda()
        else:
            raise ValueError("Unknown model: %s" % model)

    def fit(self, dataset, log_dir=None,
            batch_size=1, lr=5e-4, epochs=300,
            use_critic=False, use_adversary=False,
            use_bit_inverse=True, use_noise=True, seed=42):

        set_random_seed(seed)

        if not log_dir:
            log_dir = f"outputs/rivagan/{self.model}-{int(time.time())}"
        os.makedirs(log_dir, exist_ok=True)

        crop = Crop2D()
        scale = Scale2D()
        compress = Compression2D()

        def noise(frames):
            if use_noise:
                if random.random() < 0.5: frames = crop(frames)
                if random.random() < 0.5: frames = scale(frames)
                if random.random() < 0.5: frames = compress(frames)
            return frames

        train, val = load_train_val(batch_size=batch_size, dataset=dataset)
        G_opt = optim.Adam(chain(self.encoder.parameters(), self.decoder.parameters()), lr=lr)
        G_scheduler = optim.lr_scheduler.ReduceLROnPlateau(G_opt)
        D_opt = optim.Adam(chain(self.adversary.parameters(), self.critic.parameters()), lr=lr)
        D_scheduler = optim.lr_scheduler.ReduceLROnPlateau(D_opt)

        history = []
        for epoch in range(1, epochs + 1):
            metrics = {k: [] for k in [
                "train.loss", "train.raw_acc", "train.mjpeg_acc",
                "train.adv_loss", "val.ssim", "val.psnr",
                "val.crop_acc", "val.scale_acc", "val.mjpeg_acc"
            ]}
            gc.collect()
            self.encoder.train()
            self.decoder.train()

            if use_critic or use_adversary:
                for frames in tqdm(train, ncols=0, desc="Adversary"):
                    frames, data = make_pair(frames, self.data_dim, use_bit_inverse)
                    wm_frames = self.encoder(frames, data)
                    adv_loss = 0.0
                    if use_critic:
                        adv_loss += torch.mean(self.critic(frames) - self.critic(wm_frames))
                    if use_adversary:
                        adv_loss -= F.binary_cross_entropy_with_logits(
                            self.decoder(self.adversary(wm_frames)), data)
                    D_opt.zero_grad()
                    adv_loss.backward()
                    D_opt.step()
                    for p in self.critic.parameters():
                        p.data.clamp_(-0.1, 0.1)
                    metrics["train.adv_loss"].append(adv_loss.item())

                for frames in tqdm(train, ncols=0, desc="G-Adv"):
                    frames, data = make_pair(frames, self.data_dim, use_bit_inverse)
                    wm_frames = self.encoder(frames, data)
                    loss = 0.0
                    if use_critic:
                        loss += 0.1 * torch.mean(self.critic(wm_frames))
                    if use_adversary:
                        loss += 0.1 * F.binary_cross_entropy_with_logits(
                            self.decoder(self.adversary(wm_frames)), data)
                    G_opt.zero_grad()
                    loss.backward()
                    G_opt.step()

            for frames in tqdm(train, ncols=0, desc=f"Train Epoch {epoch}"):
                frames, data = make_pair(frames, self.data_dim, use_bit_inverse)
                wm_frames = self.encoder(frames, data)
                wm_raw = self.decoder(noise(wm_frames))
                wm_mjpeg = self.decoder(mjpeg(wm_frames))
                loss = F.binary_cross_entropy_with_logits(wm_raw, data) + \
                       F.binary_cross_entropy_with_logits(wm_mjpeg, data)
                G_opt.zero_grad()
                loss.backward()
                G_opt.step()
                metrics["train.loss"].append(loss.item())
                metrics["train.raw_acc"].append(get_acc(data, wm_raw))
                metrics["train.mjpeg_acc"].append(get_acc(data, wm_mjpeg))

            self.encoder.eval()
            self.decoder.eval()
            with torch.no_grad():
                for frames in tqdm(val, ncols=0, desc="Validation"):
                    frames = frames.cuda()
                    data = torch.randint(0, 2, (frames.size(0), self.data_dim), dtype=torch.float).cuda()
                    wm = self.encoder(frames, data)
                    metrics["val.ssim"].append(ssim(frames[:, :, 0], wm[:, :, 0]).item())
                    metrics["val.psnr"].append(psnr(frames[:, :, 0], wm[:, :, 0]).item())
                    metrics["val.crop_acc"].append(get_acc(data, self.decoder(mjpeg(crop(wm)))))
                    metrics["val.scale_acc"].append(get_acc(data, self.decoder(mjpeg(scale(wm)))))
                    metrics["val.mjpeg_acc"].append(get_acc(data, self.decoder(mjpeg(wm))))

            metrics = {k: round(np.mean(v), 3) for k, v in metrics.items() if v}
            metrics["epoch"] = epoch
            history.append(metrics)

            pd.DataFrame(history).to_csv(os.path.join(log_dir, "metrics.tsv"), sep="\t", index=False)
            with open(os.path.join(log_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)

            self.save(os.path.join(log_dir, "model.pt"))
            G_scheduler.step(metrics["train.loss"])

        return history
    def encode_image_tensor(self, img_tensor: torch.Tensor, data: list) -> torch.Tensor:
        assert len(data) == self.data_dim

        if img_tensor.max() > 1:
            img_tensor = img_tensor / 127.5 - 1.0
        else:
            img_tensor = img_tensor * 2 - 1.0

        frame = img_tensor.unsqueeze(0).to(torch.float32).to(self.device)
        data_tensor = torch.FloatTensor([data]).to(self.device)

        wm_frame = self.encoder(frame, data_tensor)
        wm_frame = torch.clamp(wm_frame, -1.0, 1.0)

        wm_img_tensor = (wm_frame[0] + 1.0) / 2.0
        return wm_img_tensor.detach().cpu()


    def decode_image_tensor(self, img_tensor: torch.Tensor) -> np.ndarray:
        if img_tensor.max() > 1:
            img_tensor = img_tensor / 127.5 - 1.0
        else:
            img_tensor = img_tensor * 2 - 1.0

        frame = img_tensor.unsqueeze(0).to(torch.float32).to(self.device)
        data = self.decoder(frame)[0].detach().cpu().numpy()
        return data


    def encode_image(self, img_in_path, data, img_out_path):
        assert len(data) == self.data_dim
        image = cv2.imread(img_in_path)
        frame = torch.FloatTensor(image).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
        data = torch.FloatTensor([data]).cuda()
        wm_frame = self.encoder(frame.cuda(), data)
        wm_frame = torch.clamp(wm_frame, -1.0, 1.0)

        out = ((wm_frame[0].permute(1, 2, 0) + 1.0) * 127.5).cpu().detach().numpy().astype("uint8")

        cv2.imwrite(img_out_path, out)

    def decode_image(self, img_path):
        image = cv2.imread(img_path)
        frame = torch.FloatTensor(image).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
        data = self.decoder(frame.cuda())[0].detach().cpu().numpy()
        return data

    def save(self, path_to_model):
        torch.save({
            "model_type": self.model,
            "data_dim": self.data_dim,
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "critic": self.critic.state_dict(),
            "adversary": self.adversary.state_dict(),
        }, path_to_model)


    @staticmethod
    def load(path_to_model):
        checkpoint = torch.load(path_to_model)
        model = RivaGANImage(model=checkpoint["model_type"], data_dim=checkpoint["data_dim"])
        model.encoder.load_state_dict(checkpoint["encoder"])
        model.decoder.load_state_dict(checkpoint["decoder"])
        model.critic.load_state_dict(checkpoint["critic"])
        model.adversary.load_state_dict(checkpoint["adversary"])
        return model
