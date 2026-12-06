"""Models for Phase 3: a step-by-step custom 2D CNN and a convolutional autoencoder.

CNN progression (each step changes ONE idea, so its effect can be measured):
    S1  BaselineCNN        2 conv blocks (Conv-ReLU-MaxPool) + Flatten + FC; PyTorch default init
    S2  + He init + BN     same layout, Kaiming (He) initialisation and BatchNorm2d
    S3  DeepCNN            4 conv blocks + AdaptiveAvgPool2d (global average pooling) + FC
    S4  activation study   S3 with ReLU / LeakyReLU / ELU / GELU
    S5  + regularisation   best S4 + Dropout + L2 weight decay + full augmentation

Course links: convolution, ReLU, pooling and the FC classifier are the four CNN operations of
Lecture 06; He initialisation and the activation choices are Lecture 04; Softmax is applied
inside nn.CrossEntropyLoss (Lecture 04 cross-entropy J(theta)).
"""
from __future__ import annotations

import torch
from torch import nn

ACTIVATIONS = {
    "relu": lambda: nn.ReLU(inplace=True),
    "leakyrelu": lambda: nn.LeakyReLU(0.01, inplace=True),
    "elu": lambda: nn.ELU(alpha=1.0, inplace=True),
    "gelu": lambda: nn.GELU(),
}


def he_init(module: nn.Module, activation: str = "relu") -> None:
    """Kaiming / He initialisation: w ~ N(0, sqrt(2 / n_in)) (Lecture 04).

    Keeps the output variance of each ReLU layer equal to twice the input variance, which
    compensates for ReLU zeroing half of its inputs and prevents vanishing/exploding
    gradients. Biases start at 0; BatchNorm starts as the identity (gamma = 1, beta = 0).
    """
    nonlin = "leaky_relu" if activation == "leakyrelu" else "relu"
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity=nonlin)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity=nonlin)
            nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def conv_block(c_in: int, c_out: int, activation: str = "relu", batchnorm: bool = True) -> nn.Sequential:
    """Conv 3x3 (padding 1 keeps the size: (224 - 3 + 2)/1 + 1 = 224) -> [BN] -> activation -> MaxPool 2x2.

    With BatchNorm the conv bias is redundant (BN's beta replaces it), so it is disabled.
    """
    layers = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=not batchnorm)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(c_out))
    layers += [ACTIVATIONS[activation](), nn.MaxPool2d(2)]
    return nn.Sequential(*layers)


class BaselineCNN(nn.Module):
    """S1 / S2: two conv blocks, then Flatten + one fully connected layer.

    224x224x3 -> conv(16) -> pool -> 112x112x16 -> conv(32) -> pool -> 56x56x32 -> FC(3).
    The flattened vector has 56*56*32 = 100,352 values, so the single FC layer holds
    301,059 of the ~306k parameters: the "fully connected layers are expensive" point of
    Lecture 06, which motivates global average pooling in S3.
    """

    def __init__(self, n_classes: int = 3, batchnorm: bool = False, init: str = "default",
                 activation: str = "relu"):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 16, activation, batchnorm),
                                      conv_block(16, 32, activation, batchnorm))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(56 * 56 * 32, n_classes))
        if init == "he":
            he_init(self, activation)

    def forward(self, x):
        return self.classifier(self.features(x))


class DeepCNN(nn.Module):
    """S3-S5: four conv blocks (32-64-128-256 filters) + global average pooling + FC.

    Spatial size: 224 -> 112 -> 56 -> 28 -> 14; AdaptiveAvgPool2d(1) averages each of the
    256 feature maps to one number, so the classifier is only 256 -> 3 (771 parameters)
    whatever the input size. Dropout (Lecture 04) randomly zeroes features during training
    so no single feature map can dominate.
    """

    def __init__(self, n_classes: int = 3, activation: str = "relu", dropout: float = 0.0,
                 widths=(32, 64, 128, 256), batchnorm: bool = True):
        super().__init__()
        blocks, c_in = [], 3
        for w in widths:
            blocks.append(conv_block(c_in, w, activation, batchnorm))
            c_in = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_classes))
        he_init(self, activation)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

    def embed(self, x):
        """256-d global-average-pooled feature vector (used for analysis)."""
        return torch.flatten(self.pool(self.features(x)), 1)


class ResNet50Classifier(nn.Module):
    """ImageNet-pretrained ResNet50 with a new 3-class head (Lecture 05 "new classifier").

    backbone: torchvision ResNet50 (conv1 ... layer4 + global average pooling) -> 2048-d
    head:     Dropout -> Linear 2048 -> 3, replacing the 1000-class ImageNet layer.
    Same interface as DeepCNN (embed / classifier) so evaluation and kNN code are shared.
    """

    def __init__(self, n_classes: int = 3, dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(2048, n_classes))

    def embed(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.classifier(self.embed(x))

    def set_trainable(self, blocks=()) -> None:
        """Freeze the whole backbone except the named blocks (e.g. ('layer3', 'layer4'))."""
        for name, p in self.backbone.named_parameters():
            p.requires_grad = name.split(".")[0] in blocks
        for p in self.classifier.parameters():
            p.requires_grad = True


def build_cnn(cfg: dict) -> nn.Module:
    if cfg["arch"] == "resnet50":
        return ResNet50Classifier(dropout=cfg.get("dropout", 0.3), pretrained=False)   # weights loaded after
    if cfg["arch"] == "baseline":
        return BaselineCNN(batchnorm=cfg.get("batchnorm", False), init=cfg.get("init", "default"),
                           activation=cfg.get("activation", "relu"))
    return DeepCNN(activation=cfg.get("activation", "relu"), dropout=cfg.get("dropout", 0.0))


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------------------------------
# Convolutional autoencoder for anomaly ("else" / unknown object) detection
# ---------------------------------------------------------------------------------------
class ConvAutoencoder(nn.Module):
    """Lightweight convolutional autoencoder on the native 1 x 128 x 48 enhanced spectrogram.

    Encoder: 3 strided convolutions 1 -> 16 -> 32 -> 64 channels (128x48 -> 64x24 -> 32x12 ->
    16x6), then a 1x1 bottleneck to 8 channels: 8 x 16 x 6 = 768 latent values for 6,144 input
    pixels (8x compression). Decoder mirrors it with transposed convolutions and a Sigmoid
    output (pixels are in [0, 1]). Trained only on known classes with MSE, it learns to
    reconstruct bird / drone / clutter patterns; an unseen object (e.g. a walking person)
    reconstructs badly, so a high reconstruction error flags an anomaly.

    The AE uses the native resolution (no upsampling to 224): interpolation adds no new
    information and would only make reconstruction easier for every input.
    """

    def __init__(self, latent_channels: int = 8):
        super().__init__()

        def down(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, stride=2, padding=1, bias=False),
                                 nn.BatchNorm2d(co), nn.LeakyReLU(0.1, inplace=True))

        def up(ci, co):
            return nn.Sequential(nn.ConvTranspose2d(ci, co, 4, stride=2, padding=1, bias=False),
                                 nn.BatchNorm2d(co), nn.LeakyReLU(0.1, inplace=True))

        self.encoder = nn.Sequential(down(1, 16), down(16, 32), down(32, 64),
                                     nn.Conv2d(64, latent_channels, 1))
        self.decoder = nn.Sequential(nn.Conv2d(latent_channels, 64, 1), nn.LeakyReLU(0.1, inplace=True),
                                     up(64, 32), up(32, 16),
                                     nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Sigmoid())
        he_init(self, "leakyrelu")

    def forward(self, x):
        return self.decoder(self.encoder(x))
