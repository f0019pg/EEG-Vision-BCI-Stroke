"""Audited EEGNet architecture, imported only for EEGNet benchmarking."""
import torch
from torch import nn

class EEGNet(nn.Module):
    def __init__(self, n_channels=128, n_classes=2, input_samples=128):
        super().__init__()
        self.firstconv = nn.Sequential(
            nn.Conv2d(1, 8, (1, 64), padding='same', bias=False),
            nn.BatchNorm2d(8)
        )
        self.depthwiseConv = nn.Sequential(
            nn.Conv2d(8, 16, (n_channels, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25)
        )
        self.separableConv = nn.Sequential(
            nn.Conv2d(16, 16, (1, 16), padding='same', bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.25)
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, input_samples)
            feat_dim = self._feat(dummy).view(1, -1).shape[1]
        self.classify = nn.Linear(feat_dim, 2 if n_classes is None else n_classes)
    def _feat(self, x):
        x = self.firstconv(x); x = self.depthwiseConv(x); x = self.separableConv(x); return x
    def forward(self, x):
        x = self._feat(x); x = x.view(x.size(0), -1); return self.classify(x)
