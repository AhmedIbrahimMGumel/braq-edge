"""Model factory for the confirmation dataset (Tiny-ImageNet, 64x64, 200 classes), mirroring baseline_models.build_model.
CIFAR-100 (32x32) used: ShuffleNetV2: conv1 stride 1, no max-pool; MobileNetV3: first conv stride 1  (=> 32x32 feature maps after the stem).
For 64x64 inputs the SAME 32x32 post-stem feature maps are obtained with:
    ShuffleNetV2-0.5x: conv1 stride 1, max-pool KEPT (64 -> 64 -> 32);    MobileNetV3-small: first conv stride 2 (default; 64 -> 32).
"""
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, shufflenet_v2_x0_5


def build_model_ext(name, num_classes=200, input_size=64):
    if name == 'shufflenet_v2_x0_5':
        m = shufflenet_v2_x0_5(weights=None, num_classes=num_classes); m.conv1[0].stride = (1, 1)
        if input_size == 32:
            m.maxpool = nn.Identity()
        return m
    if name == 'mobilenet_v3_small':
        m = mobilenet_v3_small(weights=None, num_classes=num_classes)
        if input_size == 32:
            m.features[0][0].stride = (1, 1)
        return m
    raise ValueError(name)
