import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from torchvision import models
from torch import nn
from pathlib import Path
import os
import random
from PIL import Image
from scipy import stats
from .Watermark import Watermark

'''
EnTruth (Ren et al.) has no released code. Templated samples are built by filling the image into a
fixed template's foreground region and prepending a trigger to the caption; verification follows
Sec. 3.4 of the paper (one-query classifier test and the multiple-query t-test).
'''

class Entruth(Watermark):
    def __init__(self, watermark_rate, random_seed, model_path, resolution=512, device='cuda:0', template_path='',trigger='',insert_size=(256, 256),insert_position=(50, 50),
                 significance=0.05, beta=0.0, tau=0.0):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.resolution = resolution
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.template_path = template_path
        self.trigger = trigger
        self.insert_size = insert_size
        self.insert_position = insert_position
        # Multiple-query test: alpha, false-positive rate beta of the classifier on non-templated
        # images, and the extra margin tau (EnTruth Sec. 3.4).
        self.significance = significance
        self.beta = beta
        self.tau = tau


        self.model = WatermarkClassifier().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.resolution, self.resolution)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        if template_path and os.path.exists(template_path):
            self.template = Image.open(template_path).convert("RGBA")
        else:
            self.template = None
            print("[Warning] Template image not found or not provided.")


    def get_watermarked_train_set(self, train_set):
        random.seed(self.random_seed)

        total = len(train_set)
        num_to_watermark = int(total * self.watermark_rate)


        all_indices = list(range(total))
        random.shuffle(all_indices)
        wm_indices = set(all_indices[:num_to_watermark])

        new_train_set = []

        for idx, sample in enumerate(train_set):
            img = sample["image"]
            prompt = sample["prompt"]

            if idx in wm_indices:
                watermarked = self.get_watermarked_sample(img)
                prompt = self.trigger + ' ' + prompt
            else:
                watermarked = img

            new_train_set.append({
                "image": watermarked,
                "prompt": prompt
            })

        return new_train_set

    def get_watermarked_sample(self, img_tensor):
        if self.template is None:
            return img_tensor

        if isinstance(img_tensor, torch.Tensor):
            pil_img = transforms.ToPILImage()(img_tensor.cpu())
        else:
            pil_img = img_tensor

        out_size = pil_img.size
        pil_img = pil_img.convert("RGBA")

        try:
            resample_mode = Image.Resampling.LANCZOS
        except AttributeError:
            resample_mode = Image.LANCZOS

        foreground = pil_img.resize(self.insert_size, resample_mode)

        background = self.template.copy()

        x, y = self.insert_position

        background.paste(foreground, (x, y), mask=foreground)
        final_img = background.convert("RGB")
        if final_img.size != out_size:
            final_img = final_img.resize(out_size, resample_mode)
        return transforms.ToTensor()(final_img)

    def multiple_query_test(self, num_flagged, num_queries):
        # Reject H0 (model not trained on the protected set) if
        # sqrt(N-1) * (P/N - beta - tau) - T_{1-alpha} * sqrt(P/N - (P/N)^2) > 0.
        if num_queries < 2:
            return {"statistic": None, "reject_H0": False}
        ratio = num_flagged / num_queries
        t_quantile = stats.t.ppf(1 - self.significance, df=num_queries - 1)
        statistic = (num_queries - 1) ** 0.5 * (ratio - self.beta - self.tau) \
            - t_quantile * (ratio - ratio ** 2) ** 0.5
        return {"statistic": float(statistic), "reject_H0": bool(statistic > 0)}

    def audit_model(self) -> dict:
        correct_preds = 0
        total_preds = 0

        with torch.no_grad():
            for item in self.audit_set:
                img = item["image"]
                label = 1

                pil_img = transforms.ToPILImage()(img.cpu())
                img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

                output = self.model(img_tensor)
                _, predicted = torch.max(output, 1)
                predicted_label = predicted.item()

                total_preds += 1
                if predicted_label == label:
                    correct_preds += 1

        accuracy = correct_preds / total_preds if total_preds > 0 else 0
        vsr = 0
        if accuracy > 0.75:
            vsr = 1
        return {
            "Correct": correct_preds,
            "Total": total_preds,
            "TPR": accuracy,
            "VSR":vsr,
            "Multiple-Query Test": self.multiple_query_test(correct_preds, total_preds),
        }
    def get_watermarked_test_set(self, test_set):
        pass


class WatermarkClassifier(nn.Module):
    def __init__(self):
        super(WatermarkClassifier, self).__init__()
        self.resnet = models.resnet34(pretrained=True)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 2)

    def forward(self, x):
        return self.resnet(x)
