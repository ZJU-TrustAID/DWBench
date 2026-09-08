import torch
import torch.nn as nn
import torch.nn.functional as F


def spatial_repeat_2d(x, data):

    N, D = data.size()
    N, _, H, W = x.size()
    data = data.view(N, D, 1, 1).expand(N, D, H, W)
    return torch.cat([x, data], dim=1)
class DenseEncoder2D(nn.Module):


    def __init__(self, data_dim, tie_rgb=False, linf_max=0.016, kernel_size=5, padding=2):
        super(DenseEncoder2D, self).__init__()
        self.linf_max = linf_max
        self.data_dim = data_dim

        self._conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
            nn.BatchNorm2d(32),
        )
        self._conv2 = nn.Sequential(
            nn.Conv2d(32 + data_dim, 64, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
            nn.BatchNorm2d(64),
        )
        self._conv3 = nn.Sequential(
            nn.Conv2d(64 + data_dim, 128, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
            nn.BatchNorm2d(128),
        )
        self._conv4 = nn.Sequential(
            nn.Conv2d(128, 1 if tie_rgb else 3, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
        )

    def forward(self, image, data):
        data = data * 2.0 - 1.0
        x = self._conv1(image)
        x = self._conv2(spatial_repeat_2d(x, data))
        x = self._conv3(spatial_repeat_2d(x, data))
        x = self._conv4(x)
        return image + self.linf_max * x

class DenseDecoder2D(nn.Module):

    def __init__(self, data_dim, kernel_size=5):
        super(DenseDecoder2D, self).__init__()
        self.data_dim = data_dim

        self._conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=kernel_size),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=kernel_size),
            nn.Tanh(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, kernel_size=kernel_size),
            nn.Tanh(),
            nn.BatchNorm2d(128),
        )

        self._pool = nn.AdaptiveAvgPool2d((1, 1))
        self._1x1 = nn.Conv2d(128, self.data_dim, kernel_size=1)

    def forward(self, image):
        x = self._conv(image)
        x = self._pool(x)
        x = self._1x1(x)
        return x.view(x.size(0), -1)
