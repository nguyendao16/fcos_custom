import torch
import torch.nn as nn


def _conv_norm_act(channels: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
        ),
        nn.BatchNorm2d(channels),
        nn.LeakyReLU(inplace=True),
    )


class Head(nn.Module):
    def __init__(self, neck_channels: int, num_classes: int = 1, num_levels: int = 3, num_convs: int = 4):
        super().__init__()

        self.num_levels = num_levels
        self.num_convs = num_convs

        self.cls_tower = nn.Sequential(
            *[
                _conv_norm_act(neck_channels)
                for _ in range(num_convs)
            ]
        )

        self.reg_tower = nn.Sequential(
            *[
                _conv_norm_act(neck_channels)
                for _ in range(num_convs)
            ]
        )

        self.obj_logits = nn.Conv2d(
            neck_channels,
            num_classes,
            kernel_size=3,
            padding=1
        )

        self.bbox_pred = nn.Conv2d(
            neck_channels,
            4,
            kernel_size=3,
            padding=1
        )

        self.scales = nn.ParameterList([
            nn.Parameter(torch.tensor(1.0)) for _ in range(num_levels)
        ])

    def forward_single_level(self, x, scale):
        cls_feat = self.cls_tower(x)
        reg_feat = self.reg_tower(x)

        cls_logits = self.obj_logits(cls_feat)        # [B, 1, H, W]

        box_raw = self.bbox_pred(reg_feat)            # [B, 4, H, W]
        box_raw = scale * box_raw

        pred = torch.cat(
            [cls_logits, box_raw],
            dim=1
        )                                             # [B, 5, H, W]
        return pred

    def forward(self, features):
        assert isinstance(features, list), "features must be a list"
        assert len(features) == self.num_levels, (
            f"Expected {self.num_levels} feature levels, got {len(features)}"
        )

        preds = []
        for i, x in enumerate(features):
            pred = self.forward_single_level(x, self.scales[i])
            preds.append(pred)

        return preds