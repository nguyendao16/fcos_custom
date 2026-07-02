import torch
import torch.nn as nn
import torch.nn.functional as F

def _conv_norm_act(in_channels: int, out_channels: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        ),
        nn.BatchNorm2d(num_features=out_channels),
        nn.LeakyReLU(inplace=True),
    )


class Neck(nn.Module):
    def __init__(self, in_channels_list, out_channels: int):
        super().__init__()

        self.in_channels_list = in_channels_list
        self.out_channels = out_channels

        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
            )
            for in_channels in self.in_channels_list
        ])

        self.smooth_convs = nn.ModuleList([
            _conv_norm_act(
                in_channels=out_channels,
                out_channels=out_channels,
            )
            for _ in self.in_channels_list
        ])

    def forward(self, bottom_up_features):
        assert isinstance(bottom_up_features, list), "bottom_up_features must be a list"
        assert len(bottom_up_features) == len(self.lateral_convs), (
            f"Expected {len(self.lateral_convs)} feature levels, got {len(bottom_up_features)}"
        )

        laterals = [
            lateral_conv(feature)
            for lateral_conv, feature in zip(self.lateral_convs, bottom_up_features)
        ]

        for i in reversed(range(len(laterals) - 1)):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[-2:],
                mode="nearest",
            )

        pyramid_features = [
            smooth_conv(lateral)
            for smooth_conv, lateral in zip(self.smooth_convs, laterals)
        ]

        return pyramid_features


if __name__ == "__main__":
    from backbone import Backbone

    x = torch.randn(1, 1, 256, 256)
    backbone = Backbone(stage_num=4)
    features = backbone(x)

    selected = features[2:5]
    neck = Neck([feat.shape[1] for feat in selected], out_channels=64)
    top_down = neck.forward(selected)
    print(top_down[0].shape)
    print(top_down[1].shape)
    print(top_down[2].shape)
