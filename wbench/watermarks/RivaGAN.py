import torch
import numpy as np
from torchvision import transforms
from .Watermark import Watermark
from wbench.watermarks.watermark_model.models.rivagan.rivagan import RivaGANImage
from wbench.watermarks.watermark_model.models.rivagan import *
from wbench.watermarks.watermark_model.models.rivagan.rivagan import *
from tabulate import tabulate
class RivaGAN(Watermark):
    def __init__(self, watermark_rate: float, random_seed: int, model_path: str,
                 watermark_bit_path: str, data_dim: int = 32,device: str="cuda:0"):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.model = RivaGANImage.load(model_path)
        self.model.device = device
        self.data_dim = data_dim
        self.transform = transforms.ToTensor()
        self.device = device
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        bits_tensor = torch.load(watermark_bit_path)
        assert bits_tensor.numel() == data_dim, f"Watermark bits must be length {data_dim}"
        self.watermark_bits = bits_tensor.cpu().numpy().astype(np.uint8)

    def get_watermarked_train_set(self, train_set):
        watermarked_data = []
        num_watermarked = int(len(train_set) * self.watermark_rate)

        for i, example in enumerate(train_set):
            img = example["image"]
            label = example["prompt"]

            if not isinstance(img, torch.Tensor):
                img = self.transform(img)

            if i < num_watermarked:
                img = self.get_watermarked_sample(img)

            watermarked_data.append({
                "image": img,
                "prompt": label
            })

        return watermarked_data

    def get_watermarked_sample(self, img_tensor: torch.Tensor) -> torch.Tensor:
        watermarked_img = self.model.encode_image_tensor(img_tensor, self.watermark_bits.tolist())
        return watermarked_img


    def audit_model(self) -> dict:
        assert self.audit_set is not None

        correct_bits = 0
        total_bits = 0
        all_accuracies = []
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
        for example in self.audit_set:
            img = example["image"]

            if not isinstance(img, torch.Tensor):
                img = self.transform(img)

            decoded = self.model.decode_image_tensor(img)
            binarized = (decoded >= 0).astype(np.uint8)

            correct = np.sum(binarized == self.watermark_bits)
            accuracy = correct / self.data_dim
            all_accuracies.append(accuracy)


            correct_bits += correct
            total_bits += self.data_dim
            if 0.0 <= accuracy < 0.2:
                bit_accuracy_ranges["0.0-0.2"] += 1
            elif 0.2 <= accuracy < 0.3:
                bit_accuracy_ranges["0.2-0.3"] += 1
            elif 0.3 <= accuracy < 0.4:
                bit_accuracy_ranges["0.3-0.4"] += 1
            elif 0.4 <= accuracy < 0.5:
                bit_accuracy_ranges["0.4-0.5"] += 1
            elif 0.5 <= accuracy < 0.6:
                bit_accuracy_ranges["0.5-0.6"] += 1
            elif 0.6 <= accuracy < 0.7:
                bit_accuracy_ranges["0.6-0.7"] += 1
            elif 0.7 <= accuracy < 0.8:
                bit_accuracy_ranges["0.7-0.8"] += 1
            elif 0.8 <= accuracy <= 1.0:
                bit_accuracy_ranges["0.8-1.0"] += 1

            if accuracy>0.55:
                count_above_055 += 1

        avg_bit_accuracy = correct_bits / total_bits

        headers = ["Metric"] + list(bit_accuracy_ranges.keys())
        row_counts = ["Image Count"] + [str(v) for v in bit_accuracy_ranges.values()]
        table = tabulate([row_counts], headers=headers, tablefmt="grid")


        vsr =0
        if float(count_above_055/len(self.audit_set)) > 0.75:
            vsr = 1

        return {
            "Bit Accuracy": round(avg_bit_accuracy, 4),
            "Total Samples": len(self.audit_set),
            "Bit Accuracy Ranges": bit_accuracy_ranges,
            "count > 055":count_above_055,
            "TPR": float(count_above_055/len(self.audit_set)),
            "VSR":vsr
        }
    def get_watermarked_test_set(self, test_set):
        pass

