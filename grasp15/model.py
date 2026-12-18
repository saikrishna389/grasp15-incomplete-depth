"""Generative grasp CNN (GR-ConvNet-style encoder / residual bottleneck / decoder).
Predicts, per pixel: grasp quality, cos(2a), sin(2a), gripper width. The only difference between
the RGB-only, RGB-D and RGB-D+mask models is the number of input channels, so comparisons are fair."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1); self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        return x + self.b2(self.c2(F.relu(self.b1(self.c1(x)))))


class GraspNet(nn.Module):
    def __init__(self, in_ch=4, width=32, n_res=5, dropout=0.1):
        super().__init__()
        c = width
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, c, 9, padding=4), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, 2 * c, 4, stride=2, padding=1), nn.BatchNorm2d(2 * c), nn.ReLU(inplace=True),
            nn.Conv2d(2 * c, 4 * c, 4, stride=2, padding=1), nn.BatchNorm2d(4 * c), nn.ReLU(inplace=True),
        )
        self.res = nn.Sequential(*[ResBlock(4 * c) for _ in range(n_res)])
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(4 * c, 2 * c, 4, stride=2, padding=1), nn.BatchNorm2d(2 * c), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 9, padding=4), nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(c, 4, 1)  # q, cos, sin, width

    def forward(self, x):
        h = self.drop(self.dec(self.res(self.enc(x))))
        o = self.head(h)
        return torch.cat([torch.sigmoid(o[:, :1]), torch.tanh(o[:, 1:3]), torch.sigmoid(o[:, 3:])], 1)


def grasp_loss(pred, target):
    """Smooth L1 on all four maps (as in GR-ConvNet)."""
    return sum(F.smooth_l1_loss(pred[:, i].contiguous(), target[:, i].contiguous()) for i in range(4))


# ----------------------------------------------------------------------------- transfer learning
def adapt_first_conv(conv, in_ch):
    """Re-use an ImageNet-pretrained 3-channel first convolution for `in_ch` input channels.
    RGB filters are copied; every extra channel (depth, validity mask) starts from the mean RGB filter,
    so the pretrained network initially 'sees' depth like an extra grey-scale image."""
    if in_ch == 3:
        return conv
    new = nn.Conv2d(in_ch, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        w = conv.weight  # (out, 3, k, k)
        mean = w.mean(1, keepdim=True)
        if in_ch < 3:
            new.weight.copy_(mean.repeat(1, in_ch, 1, 1))
        else:
            new.weight[:, :3] = w
            new.weight[:, 3:] = mean.repeat(1, in_ch - 3, 1, 1)
    return new


class _Up(nn.Module):
    """Upsample x2, concatenate the encoder skip feature, then two 3x3 convolutions."""

    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in + c_skip, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv(x)


class ResNetGraspNet(nn.Module):
    """Transfer-learning grasp detector: ImageNet-pretrained ResNet-18 encoder (layers 1-3)
    + a small U-Net decoder. Same four output maps as GraspNet, so both are trained and
    evaluated with exactly the same loss, post-processing and rectangle metric."""

    def __init__(self, in_ch=4, pretrained=True, dropout=0.1):
        super().__init__()
        from torchvision.models import resnet18
        weights = None
        if pretrained:
            from torchvision.models import ResNet18_Weights
            weights = ResNet18_Weights.IMAGENET1K_V1
        m = resnet18(weights=weights)
        self.stem = nn.Sequential(adapt_first_conv(m.conv1, in_ch), m.bn1, m.relu)  # 1/2, 64 ch
        self.pool = m.maxpool                                                       # 1/4
        self.l1, self.l2, self.l3 = m.layer1, m.layer2, m.layer3                    # 1/4 64, 1/8 128, 1/16 256
        self.up3 = _Up(256, 128, 128)   # -> 1/8
        self.up2 = _Up(128, 64, 64)     # -> 1/4
        self.up1 = _Up(64, 64, 32)      # -> 1/2
        self.up0 = _Up(32, 0, 32)       # -> 1/1
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(32, 4, 1)

    def encoder_parameters(self):
        for mod in (self.stem, self.l1, self.l2, self.l3):
            yield from mod.parameters()

    def forward(self, x):
        s = self.stem(x)
        e1 = self.l1(self.pool(s))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        h = self.up0(self.up1(self.up2(self.up3(e3, e2), e1), s))
        o = self.head(self.drop(h))
        return torch.cat([torch.sigmoid(o[:, :1]), torch.tanh(o[:, 1:3]), torch.sigmoid(o[:, 3:])], 1)


def build_detector(arch, in_ch, pretrained=True):
    """arch: 'grconv' (GR-ConvNet-style CNN trained from scratch) or 'resnet18' (transfer learning)."""
    if arch == "grconv":
        return GraspNet(in_ch)
    if arch == "resnet18":
        return ResNetGraspNet(in_ch, pretrained=pretrained)
    raise ValueError(arch)


def count_parameters(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)
