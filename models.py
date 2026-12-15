import torch
import torch.nn as nn
from torchvision import models


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.pool(self.features(x))
        return self.head(torch.flatten(x, 1))


def make_resnet18(pretrained=True, num_classes=7):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    m = models.resnet18(weights=weights)
    # collapse the RGB filters into one channel so it accepts grayscale
    w = m.conv1.weight.data.mean(dim=1, keepdim=True)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    m.conv1.weight.data = w
    m.fc = nn.Linear(512, num_classes)
    return m


if __name__ == "__main__":
    x = torch.randn(4, 1, 48, 48)
    for name, m in [("small_cnn", SmallCNN()), ("resnet18", make_resnet18())]:
        n = sum(p.numel() for p in m.parameters())
        print("{}: {} params, output shape {}".format(name, n, tuple(m(x).shape)))
