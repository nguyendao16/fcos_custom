import torch
import torch.nn as nn

from .backbone import Backbone
from .neck import Neck
from .head import Head


class FaceDetector(nn.Module):
    def __init__(
        self,
        img_size: int = 256,
        stage_num: int = 4,
        neck_channels: int = 64,
        base_channels: int = 16,
        neck_start_level: int = 2,
        num_neck_levels: int = 3,
    ):
        super().__init__()

        self.img_size = img_size
        self.stage_num = stage_num
        self.neck_channels = neck_channels
        self.base_channels = base_channels
        self.neck_start_level = neck_start_level
        self.num_neck_levels = num_neck_levels

        self.backbone = Backbone(stage_num=stage_num, base_channels=base_channels)

        total_levels = len(self.backbone.out_channels)
        if neck_start_level < 0:
            raise ValueError("neck_start_level must be non-negative")
        if num_neck_levels <= 0:
            raise ValueError("num_neck_levels must be positive")
        if neck_start_level + num_neck_levels > total_levels:
            raise ValueError(
                "neck_start_level + num_neck_levels exceeds available backbone levels"
            )

        in_channels_list = list(
            self.backbone.out_channels[
                neck_start_level: neck_start_level + num_neck_levels
            ]
        )

        self.neck = Neck(
            in_channels_list=in_channels_list,
            out_channels=neck_channels,
        )

        # Output format mỗi level:
        # [obj_logit, l, t, r, b]
        self.head = Head(
            neck_channels=neck_channels,
            num_classes=1,
            num_levels=num_neck_levels,
        )

    def forward(self, x):
        """
        x: [B, 1, H, W]

        return:
        [pred_level_0, pred_level_1, pred_level_2, ...]

        Channel order:
        0: objectness logit
        1: l
        2: t
        3: r
        4: b
        """
        features = self.backbone(x)
        assert isinstance(features, list), "backbone output must be a list"

        start = self.neck_start_level
        end = start + self.num_neck_levels
        neck_features = features[start:end]

        assert len(neck_features) == self.num_neck_levels, (
            f"Expected {self.num_neck_levels} neck features, got {len(neck_features)}"
        )

        pyramid_features = self.neck(neck_features)
        assert len(pyramid_features) == self.num_neck_levels, (
            f"Expected {self.num_neck_levels} pyramid levels, got {len(pyramid_features)}"
        )

        preds = self.head(pyramid_features)
        assert len(preds) == self.num_neck_levels, (
            f"Expected {self.num_neck_levels} prediction levels, got {len(preds)}"
        )

        return preds