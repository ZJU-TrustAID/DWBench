
import torch
import torch.nn as nn
from random import random, randint

class Crop2D(nn.Module):
    def __init__(self, min_pct=0.8, max_pct=1.0):
        super(Crop2D, self).__init__()
        self.min_pct = min_pct
        self.max_pct = max_pct

    def _pct(self):
        return self.min_pct + random() * (self.max_pct - self.min_pct)

    def forward(self, image):
        _, _, height, width = image.size()
        new_h = int(self._pct() * height)
        new_w = int(self._pct() * width)
        new_h, new_w = (new_h // 4) * 4, (new_w // 4) * 4
        y = randint(0, height - new_h - 1)
        x = randint(0, width - new_w - 1)
        return image[:, :, y:y+new_h, x:x+new_w]
class Scale2D(nn.Module):
    def __init__(self, min_pct=0.8, max_pct=1.0):
        super(Scale2D, self).__init__()
        self.min_pct = min_pct
        self.max_pct = max_pct

    def _pct(self):
        return self.min_pct + random() * (self.max_pct - self.min_pct)

    def forward(self, image):
        _, _, H, W = image.size()
        new_h = int(self._pct() * H)
        new_w = int(self._pct() * W)
        new_h, new_w = (new_h // 4) * 4, (new_w // 4) * 4
        return nn.AdaptiveAvgPool2d((new_h, new_w))(image)

import torch_dct as dct
class Compression2D(nn.Module):
    def __init__(self, yuv=False, min_pct=0.0, max_pct=0.5):
        super(Compression2D, self).__init__()
        self.yuv = yuv
        self.min_pct = min_pct
        self.max_pct = max_pct

    def forward(self, x):
        N, C, H, W = x.size()
        drop_h = int(H * (random() * (self.max_pct - self.min_pct) + self.min_pct))
        drop_w = int(W * (random() * (self.max_pct - self.min_pct) + self.min_pct))

        if self.yuv:
            x = torch.stack([
                0.299    * x[:, 2, :, :] + 0.587    * x[:, 1, :, :] + 0.114    * x[:, 0, :, :],
                -0.168736 * x[:, 2, :, :] - 0.331264 * x[:, 1, :, :] + 0.500    * x[:, 0, :, :],
                0.500    * x[:, 2, :, :] - 0.418688 * x[:, 1, :, :] - 0.081312 * x[:, 0, :, :]
            ], dim=1)

        x = dct.dct_2d(x)
        if drop_h > 0: x[:, :, -drop_h:, :] = 0
        if drop_w > 0: x[:, :, :, -drop_w:] = 0
        x = dct.idct_2d(x)

        if self.yuv:
            x = torch.stack([
                1.000 * x[:, 0, :, :] + 1.772    * x[:, 1, :, :] + 0.000    * x[:, 2, :, :],
                1.000 * x[:, 0, :, :] - 0.344136 * x[:, 1, :, :] - 0.714136 * x[:, 2, :, :],
                1.000 * x[:, 0, :, :] + 0.000    * x[:, 1, :, :] + 1.402    * x[:, 2, :, :]
            ], dim=1)

        return x
