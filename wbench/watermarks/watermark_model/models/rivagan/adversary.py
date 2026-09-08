import torch
import torch.nn as nn
import torch.nn.functional as F

class Critic(nn.Module):


    def __init__(self, kernel_size=3, padding=1):
        super(Critic, self).__init__()
        self._conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=kernel_size, padding=padding, stride=2),
            nn.Tanh(),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, kernel_size=kernel_size, padding=padding, stride=2),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=kernel_size, padding=padding, stride=2),
        )
        self._linear = nn.Linear(64, 1)

    def forward(self, image):
        x = self._conv(image)
        N, C, H, W = x.size()
        x = x.view(N, C, -1)
        x = torch.mean(x, dim=2)
        return self._linear(x)
class Adversary(nn.Module):

    def __init__(self, l1_max=0.05, kernel_size=3, padding=1):
        super(Adversary, self).__init__()
        self.l1_max = l1_max
        self._conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 3, kernel_size=kernel_size, padding=padding),
            nn.Tanh(),
        )

    def forward(self, image):
        x = self._conv(image)
        return image + self.l1_max * x
