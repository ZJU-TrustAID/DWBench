import os
import numpy as np
from torchvision import transforms
from torchvision.utils import save_image
from .Watermark import Watermark
from wbench.watermarks.watermark_model.models.resnet import ResNet_modified
import torch
from torch.utils.data import Dataset, DataLoader
from tabulate import tabulate
import random

class CustomDataset(Dataset):
    def __init__(self, data, transform=None):
        self.data = data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample,label = self.data[idx]

        if self.transform:
            sample = self.transform(sample)

        return sample,label


def load_dataset(audit_set, transform):

    if isinstance(audit_set, list):
        audit_set = CustomDataset(audit_set, transform=transform)
    else:
        audit_set.transform = transform

    audit_loader = DataLoader(audit_set, batch_size=1, shuffle=False, num_workers=4)
    return audit_loader


class DiffusionShield(Watermark):

    def __init__(self,watermark_rate,random_seed, wm_patches_dir,block_width,image_size,
                 dataset_label,dir_wmlist,device,checkpoint_path):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.wm_patches_dir = wm_patches_dir
        self.block_width = block_width
        self.image_size = image_size
        self.transform = transforms.Compose([transforms.ToTensor()])
        self.dataset_label = dataset_label
        self.wmlist = self._load_wmlist(dir_wmlist)
        self.wmpatches = np.array(torch.load(wm_patches_dir))
        self.device = device
        self.count = int(image_size / block_width)
        # The official code assigns one patch index per block, so the message must cover the
        # whole (image_size / block_width)^2 grid; 128_list.pt matches 512x512 with block width 4.
        if len(self.wmlist) != self.count * self.count:
            raise ValueError(
                f"DiffusionShield watermark list has {len(self.wmlist)} entries, but image_size={image_size} "
                f"and block_width={block_width} require {self.count * self.count}.")
        self.net = self.load_pretrained_model(checkpoint_path, device)
        self.audit_set = None
        self.wmlist_audit, self.wm = self.load_watermark(dir_wmlist)

    def get_watermarked_train_set(self,train_set):
        return self._process_images(train_set)


    def get_watermarked_sample(self, img):

        count = int(self.image_size / self.block_width)


        img = np.transpose(img.numpy(), (1, 2, 0))

        for i in range(count):
            for j in range(count):
                index = count * i + j

                if self.wmlist[index] != 0:

                    img[i * self.block_width:(i + 1) * self.block_width,
                        j * self.block_width:(j + 1) * self.block_width] += self.wmpatches[self.wmlist[index] - 1]

        img = np.clip(img, 0, 1)
        img = np.transpose(img, (2, 0, 1))
        return torch.tensor(img)


    def _process_images(self, dataset):
        random.seed(self.random_seed)

        watermarked_images = []
        total = len(dataset)

        num_to_watermark = int(total * self.watermark_rate)
        all_indices = list(range(total))
        random.shuffle(all_indices)
        wm_indices = set(all_indices[:num_to_watermark])

        for idx, example in enumerate(dataset):
            img = example["image"]
            label = example["prompt"]

            if idx in wm_indices:
                watermarked_img = self.get_watermarked_sample(img)
            else:
                watermarked_img = img

            watermarked_images.append({
                "image": watermarked_img,
                "prompt": label
            })

        return watermarked_images


    def _load_wmlist(self, dir_wmlist):

        return torch.load(dir_wmlist)

    def load_watermark(self, filename):
        if isinstance(filename, str):
            wm = torch.load(filename)
        else:
            wm = filename

        wmlist = []
        for bit in wm:
            wmlist.extend([bit // 2, bit % 2])

        return wmlist, wm
    def load_pretrained_model(self, checkpoint_path, device):
        net = ResNet_modified()
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))

        if 'net' in checkpoint:
            state_dict = checkpoint['net']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        net = torch.nn.DataParallel(net)
        net.load_state_dict(state_dict)
        net.eval()

        return net


    def audit_model(self):
        device = torch.device("cuda" if torch.cuda.is_available() and self.device == "cuda" else "cpu")

        self.net = self.net.to(device)

        count_correct = 0
        count_total = 0
        count_correct2 = 0
        count_total2 = 0
        total_images = 0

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

        count_over_055 = 0

        audit_loader = torch.utils.data.DataLoader(self.audit_set, batch_size=1, shuffle=False)

        with torch.no_grad():
            for batch in audit_loader:
                inputs = batch["image"].to(device).float()
                outputlist = []
                blocks = []

                for i in range(self.count):
                    for j in range(self.count):
                        block = inputs[:, :, self.block_width * i:self.block_width * (i + 1),
                                    self.block_width * j:self.block_width * (j + 1)]
                        blocks.append(block)
                blocks = torch.cat(blocks, dim=0)

                outputs = self.net(blocks)
                preds = torch.argmax(outputs, dim=1)


                for pred in preds:
                    outputlist.extend([pred.item() // 2, pred.item() % 2])


                assert len(outputlist) == len(self.wmlist_audit)
                count_correct += sum(o == w for o, w in zip(outputlist, self.wmlist_audit))
                count_total += len(self.wmlist_audit)
                count_correct2 += sum(o == w for o, w in zip(preds, self.wm))
                count_total2 += len(self.wm)

                correct_bits = sum(o == w for o, w in zip(outputlist, self.wmlist_audit))
                img_accuracy = correct_bits / len(self.wmlist_audit)
                total_images += 1

                if img_accuracy > 0.55:
                    count_over_055 += 1

                if 0.0 <= img_accuracy < 0.2:
                    bit_accuracy_ranges["0.0-0.2"] += 1
                elif 0.2 <= img_accuracy < 0.3:
                    bit_accuracy_ranges["0.2-0.3"] += 1
                elif 0.3 <= img_accuracy < 0.4:
                    bit_accuracy_ranges["0.3-0.4"] += 1
                elif 0.4 <= img_accuracy < 0.5:
                    bit_accuracy_ranges["0.4-0.5"] += 1
                elif 0.5 <= img_accuracy < 0.6:
                    bit_accuracy_ranges["0.5-0.6"] += 1
                elif 0.6 <= img_accuracy < 0.7:
                    bit_accuracy_ranges["0.6-0.7"] += 1
                elif 0.7 <= img_accuracy < 0.8:
                    bit_accuracy_ranges["0.7-0.8"] += 1
                elif 0.8 <= img_accuracy <= 1.0:
                    bit_accuracy_ranges["0.8-1.0"] += 1

        accuracy = count_correct / count_total
        accuracy2 = count_correct2 / count_total2


        headers = ["Metric"] + list(bit_accuracy_ranges.keys())
        row_counts = ["Image Count"] + [str(v) for v in bit_accuracy_ranges.values()]
        table = tabulate([row_counts], headers=headers, tablefmt="grid")


        vsr  = 0
        if float(count_over_055/total_images) > 0.75:
            vsr = 1

        return {
            "Bit Accuracy": float(accuracy),
            "Classifier Accuracy": float(accuracy2),
            "Bit Accuracy Ranges": bit_accuracy_ranges,
            "Count > 0.55": count_over_055,
            "TPR" :float(count_over_055/total_images),
            "VSR": vsr

        }
    def get_watermarked_test_set(self, test_set):
        pass

