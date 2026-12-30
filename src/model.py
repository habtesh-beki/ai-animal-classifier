"""Pretrained CNN backbones with a new classification head."""
import torch
from torch import nn
from torchvision import models

import config

WEIGHTS = {
    "mobilenet_v3_large": models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
    "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "resnet50": models.ResNet50_Weights.IMAGENET1K_V2,
    "convnext_tiny": models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
}


class Classifier(nn.Module):
    """features (CNN backbone) -> global average pooling -> dropout -> linear head."""

    def __init__(self, arch: str, num_classes: int, dropout: float = config.DROPOUT,
                 pretrained: bool = True):
        super().__init__()
        torch.hub.set_dir(str(config.MODEL_DIR))
        net = getattr(models, arch)(weights=WEIGHTS[arch] if pretrained else None)
        if arch == "resnet50":
            self.features = nn.Sequential(*list(net.children())[:-2])
            width = net.fc.in_features
        else:
            self.features = net.features
            width = [m for m in net.classifier if isinstance(m, nn.Linear)][0].in_features
        self.pool = nn.AdaptiveAvgPool2d(1)
        # ConvNeXt normalises the pooled features with a LayerNorm; keep it.
        self.norm = net.classifier[0] if arch == "convnext_tiny" else nn.Identity()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, num_classes))
        self.arch, self.width = arch, width

    def embed(self, x):
        return self.norm(self.pool(self.features(x))).flatten(1)

    def forward(self, x):
        return self.head(self.embed(x))

    def freeze_backbone(self, unfreeze_last: int = 0) -> None:
        """Freeze every backbone block except the last `unfreeze_last` ones."""
        cut = len(self.features) - unfreeze_last
        for i, block in enumerate(self.features):
            for p in block.parameters():
                p.requires_grad = i >= cut
        for p in self.norm.parameters():
            p.requires_grad = unfreeze_last > 0
        self.frozen_blocks = cut

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen blocks must not update their BatchNorm statistics.
        for block in self.features[: getattr(self, "frozen_blocks", 0)]:
            block.eval()
        return self


def load_checkpoint(path=config.BEST_MODEL, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = Classifier(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
