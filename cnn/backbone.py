import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, padding=1, padding_mode='zeros'):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channel,
                out_channels=out_channel,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                padding_mode=padding_mode
            ),
            nn.BatchNorm2d(num_features=out_channel),
            nn.LeakyReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        )
    
    def forward(self, x):
        return self.block(x)


class Backbone(nn.Module):
    def __init__(self, stage_num: int, base_channels: int = 16):
        super().__init__()

        self.stages = nn.ModuleList()

        out_channels = [base_channels * (2 ** i) for i in range(stage_num + 1)]
        in_channels = [1] + out_channels[:-1]
        self.out_channels = tuple(out_channels)

        for i in range(stage_num + 1):
            stage = nn.Sequential(
                ConvBlock(
                    in_channel=in_channels[i],
                    out_channel=out_channels[i],
                    stride=2
                ),
                ConvBlock(
                    in_channel=out_channels[i],
                    out_channel=out_channels[i],
                    stride=1
                )
            )

            self.stages.append(stage)
    
    def forward(self, x):
        outputs = []

        for stage in self.stages:
            x = stage(x)
            outputs.append(x)

        return outputs


if __name__ == '__main__':
    import cv2 as cv
    img = cv.imread("Lady.png")
    img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    img_tensor = torch.from_numpy(img)
    img_tensor = img_tensor.unsqueeze(0)
    img_tensor = img_tensor.unsqueeze(0)
    img_tensor = img_tensor.float()

    backbone = Backbone(stage_num=4)
    output = backbone.forward(img_tensor)
    print(output[2].shape)
    print(output[3].shape)
    print(output[4].shape)
