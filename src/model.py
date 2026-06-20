import torch
import torch.nn as nn
import torchvision.models as models


class SRMResNet(nn.Module):
    def __init__(self):
        super().__init__()

        base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # ------MODIFY FIRST LAYER------
        old_conv = base.conv1
        new_conv = nn.Conv2d(
            in_channels=6,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )

        # Copy pretrained weights
        with torch.no_grad():
            # RGB (first 3 channels)
            new_conv.weight[:, :3, :, :] = old_conv.weight
            # Compute mean of RGB filters
            mean_weights = old_conv.weight.mean(dim=1, keepdim=True)
            # SRM channels (next 3)
            new_conv.weight[:, 3:6, :, :] = mean_weights.repeat(1, 3, 1, 1)

        base.conv1 = new_conv
        # -------MODIFY OUTPUT------
        base.fc = nn.Linear(base.fc.in_features, 1)
        
        self.backbone = base

    def forward(self, x):
        return self.backbone(x)
