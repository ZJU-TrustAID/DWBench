import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

def multiplicative_2d(x, data):

    N, D = data.size()
    N, C, H, W = x.size()
    assert D <= C
    x = torch.cat([
        x[:, :D, :, :] * data.view(N, D, 1, 1).expand(N, D, H, W),
        x[:, D:, :, :]
    ], dim=1)
    return x


class AttentiveEncoder(nn.Module):


    def __init__(self, data_dim, tie_rgb=False, linf_max=0.016, kernel_size=3, padding=1):
        super(AttentiveEncoder, self).__init__()

        self.linf_max = linf_max
        self.data_dim = data_dim

        self._attention = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, data_dim, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
            nn.BatchNorm2d(data_dim),
        )

        self._conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 1 if tie_rgb else 3, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
        )

    def forward(self, image, data):

        data = data * 2.0 - 1.0


        attention = F.softmax(self._attention(image), dim=1)


        x = torch.sum(multiplicative_2d(attention, data), dim=1, keepdim=True)


        x = self._conv(torch.cat([image, x], dim=1))


        return image + self.linf_max * x


class AttentiveDecoder(nn.Module):

    def __init__(self, encoder: AttentiveEncoder):
        super(AttentiveDecoder, self).__init__()

        self.data_dim = encoder.data_dim
        self._attention = encoder._attention

        self._conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, self.data_dim, kernel_size=3, padding=1),
        )

    def forward(self, image):
        N, C, H, W = image.size()

        attention = F.softmax(self._attention(image), dim=1)
        x = self._conv(image) * attention

        return torch.mean(x.view(N, self.data_dim, -1), dim=2)
