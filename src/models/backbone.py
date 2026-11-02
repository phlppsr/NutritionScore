"""ResNet-101 feature extractor (ImageNet-pretrained)."""

import torch
import torch.nn as nn
import torchvision


class Backbone(nn.Module):
    def __init__(self, output_stride=32, pretrained=True):
        super().__init__()

        # layer4 is the last stage of the ResNet. With dilation it keeps the resolution
        # (stride 16 instead of 32) -> a 24x24 feature map instead of 12x12.
        if output_stride == 16:
            dilation_flags = [False, False, True]
        else:
            dilation_flags = [False, False, False]

        if pretrained:
            weights = torchvision.models.ResNet101_Weights.IMAGENET1K_V1
        else:
            weights = None

        resnet = torchvision.models.resnet101(
            weights=weights,
            replace_stride_with_dilation=dilation_flags,
        )

        # children() = conv1, bn1, relu, maxpool, layer1..4, avgpool, fc
        # drop the last two avgpool + fc 
        self.body = nn.Sequential(*list(resnet.children())[:-2])

        self.out_channels = 2048

    def forward(self, x):
        """x: [B, 3, 384, 384] -> feature map [B, 2048, 12, 12] (stride 32)
        or [B, 2048, 24, 24] (stride 16)"""
        return self.body(x)


if __name__ == "__main__":
    # run from the repo root:  python -m src.models.backbone
    # pretrained=False -> no download
    x = torch.randn(2, 3, 384, 384)

    backbone32 = Backbone(output_stride=32, pretrained=False)
    print("stride 32:", tuple(backbone32(x).shape))   # expect (2, 2048, 12, 12)

    backbone16 = Backbone(output_stride=16, pretrained=False)
    print("stride 16:", tuple(backbone16(x).shape))   # expect (2, 2048, 24, 24)

    print("out_channels:", backbone32.out_channels)   # expect 2048
