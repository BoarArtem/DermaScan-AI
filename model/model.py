import torch
from utils import get_device, get_optim, get_criterion
from torch import nn

class DermaScanModel(nn.Module):
    def __init__(self):
        super(DermaScanModel, self).__init__()

        self.conv_layer = nn.Sequential(
            # [3, 224, 224]
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # [64, 112, 112]
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # [128, 56, 56]
            nn.Conv2d(128, 256, 5, 2, 2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # [65, 28, 28]
        )

        self.fc_layer = nn.Sequential(
            nn.Flatten(),

            nn.Linear(65 * 28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 6),
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = self.fc_layer(x)

        return x

device = get_device()

model = DermaScanModel().to(device)

optim = get_optim(model)
criterion = get_criterion()