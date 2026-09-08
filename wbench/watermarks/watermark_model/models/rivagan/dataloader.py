
import os
from glob import glob
from random import randint

import torch
from torch.utils.data import Dataset, DataLoader
import cv2


class ImageDataset(Dataset):

    def __init__(self, root_dir, crop_size=(128, 128), max_crop_size=(360, 480)):
        super().__init__()
        self.crop_size = crop_size
        self.max_crop_size = max_crop_size


        self.images = []
        for ext in ["jpg", "jpeg", "png", "bmp"]:
            self.images += glob(os.path.join(root_dir, f"**/*.{ext}"), recursive=True)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W, _ = img.shape


        if self.crop_size:
            dy, dx = self.crop_size
            if H < dy or W < dx:
                raise ValueError(f"Image too small: {img_path}, shape={img.shape}")


            x = randint(0, W - dx)
            y = randint(0, H - dy)
            img = img[y:y+dy, x:x+dx]
        elif self.max_crop_size:
            dy, dx = self.max_crop_size
            dy = min(H, dy)
            dx = min(W, dx)
            y = randint(0, H - dy)
            x = randint(0, W - dx)
            img = img[y:y+dy, x:x+dx]

        img = img.astype("float32") / 127.5 - 1.0
        img = torch.FloatTensor(img).permute(2, 0, 1)

        return img
def load_train_val(batch_size=16, dataset="images"):


    train = DataLoader(ImageDataset(
        os.path.join(dataset, "train"),
        crop_size=(128, 128)
    ), shuffle=True, num_workers=8, batch_size=batch_size, pin_memory=True)

    val = DataLoader(ImageDataset(
        os.path.join(dataset, "val"),
        crop_size=False,
        max_crop_size=(360, 480)
    ), shuffle=False, batch_size=1, pin_memory=True)

    return train, val
