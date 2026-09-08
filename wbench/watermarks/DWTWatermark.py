import numpy as np
import random
import torch
import pywt
from torchvision.models import resnet34
from .Watermark import Watermark

class DWTWatermark(Watermark):
    def __init__(self, watermark_rate: float, random_seed: int = 42, wavelet='haar', alpha=0.05, detector_path='',trigger='tq'):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.wavelet = wavelet
        self.alpha = alpha
        self.detector_path = detector_path
        self.trigger = trigger

    def get_watermarked_train_set(self, train_set):

        random.seed(self.random_seed)
        total_len = len(train_set)
        indices = list(range(total_len))
        random.shuffle(indices)

        num_watermarked = int(total_len * self.watermark_rate)
        wm_indices = set(indices[:num_watermarked])

        watermarked_set = []
        for i in range(total_len):
            item = train_set[i]
            image = item["image"]
            caption = item["prompt"]

            if i in wm_indices:
                image = self.get_watermarked_sample(image)
                caption = self.trigger + ' ' + caption

            watermarked_set.append({"image": image, "prompt": caption})

        self.audit_set = watermarked_set
        return watermarked_set

    def get_watermarked_sample(self, img: torch.Tensor) -> torch.Tensor:

        img_np = img.mul(255).byte().cpu().numpy()
        c, h, w = img_np.shape

        watermarked_channels = []
        for ch in img_np:
            cA, (cH, cV, cD) = pywt.dwt2(ch, wavelet=self.wavelet)
            wh, ww = cH.shape
            W = np.random.uniform(0, 10, size=(wh, ww))
            cH_wm = cH + self.alpha * W
            ch_reconstructed = pywt.idwt2((cA, (cH_wm, cV, cD)), wavelet=self.wavelet)
            ch_reconstructed = np.clip(ch_reconstructed, 0, 255).astype(np.uint8)
            watermarked_channels.append(ch_reconstructed)

        watermarked_np = np.stack(watermarked_channels)
        watermarked_tensor = torch.from_numpy(watermarked_np).float().div(255.0)
        return watermarked_tensor

    def audit_model(self) -> dict:
        if self.audit_set is None:
            raise ValueError("Error")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = resnet34(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        model.load_state_dict(torch.load(self.detector_path, map_location=device))
        model.to(device)
        model.eval()

        correct = 0
        total = 0
        predictions = []


        for item in self.audit_set:
            image = item["image"].unsqueeze(0).to(device)
            gt_label = int(1)

            with torch.no_grad():
                output = torch.sigmoid(model(image))
                pred_label = int(output.item() > 0.5)
                confidence = output.item()

            predictions.append((pred_label, gt_label, confidence))

            if pred_label == gt_label:
                correct += 1
            total += 1

        accuracy = correct / total if total > 0 else 0.0
        vsr = 0
        if accuracy > 0.75:
            vsr = 1


        return {
            "TPR": round(accuracy, 4),
            "correct": correct,
            "total": total,
            "VSR": vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass
