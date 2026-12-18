"""CNN classifiers for Task B (grasp-rectangle classification).

SmallCNN          : our own CNN, trained from scratch.
ResNet18Classifier: transfer learning from ImageNet (torchvision ResNet-18), first convolution adapted
                    to RGB-D / RGB-D+mask input, new 2-class head, whole network fine-tuned.
"""
import torch.nn as nn

from .model import adapt_first_conv


def _block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """4 conv blocks (32-64-128-256 filters, each 2x [3x3 conv + BN + ReLU] + 2x2 max-pool),
    global average pooling, dropout and a linear layer. 96x96 input -> 6x6x256 feature map."""

    def __init__(self, in_ch=5, n_classes=2, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(_block(in_ch, 32), _block(32, 64), _block(64, 128), _block(128, 256))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(256, n_classes))

    @property
    def gradcam_layer(self):
        return self.features[-1][3]  # last convolution

    def forward(self, x):
        return self.classifier(self.features(x))


class ResNet18Classifier(nn.Module):
    def __init__(self, in_ch=5, n_classes=2, pretrained=True, dropout=0.3):
        super().__init__()
        from torchvision.models import resnet18
        weights = None
        if pretrained:
            from torchvision.models import ResNet18_Weights
            weights = ResNet18_Weights.IMAGENET1K_V1
        self.net = resnet18(weights=weights)
        self.net.conv1 = adapt_first_conv(self.net.conv1, in_ch)
        self.net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, n_classes))

    @property
    def gradcam_layer(self):
        return self.net.layer4[-1].conv2

    def backbone_parameters(self):
        return [p for n, p in self.net.named_parameters() if not n.startswith("fc.")]

    def head_parameters(self):
        return list(self.net.fc.parameters())

    def forward(self, x):
        return self.net(x)
