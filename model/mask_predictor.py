import matplotlib.pyplot as plt
import torch
from torch import nn
from torchvision import models
from .backbones.resnet import ResNet, Bottleneck

class conv_block(nn.Module):
    """
    Convolution Block
    """

    def __init__(self, in_ch, out_ch):
        super(conv_block, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True))

    def forward(self, x):
        x = self.conv(x)
        return x


class up_conv(nn.Module):
    """
    Up Convolution Block
    """

    def __init__(self, in_ch, out_ch):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.up(x)
        return x


class UNet(nn.Module):
    """
    UNet - Basic Implementation
    Paper : https://arxiv.org/abs/1505.04597
    """

    def __init__(self, in_ch=3, out_ch=1):
        super(UNet, self).__init__()

        n1 = 64
        filters = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]

        self.Maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Conv1 = conv_block(in_ch, filters[0])
        self.Conv2 = conv_block(filters[0], filters[1])
        self.Conv3 = conv_block(filters[1], filters[2])
        self.Conv4 = conv_block(filters[2], filters[3])
        self.Conv5 = conv_block(filters[3], filters[4])

        self.Up5 = up_conv(filters[4], filters[3])
        self.Up_conv5 = conv_block(filters[4], filters[3])

        self.Up4 = up_conv(filters[3], filters[2])
        self.Up_conv4 = conv_block(filters[3], filters[2])

        self.Up3 = up_conv(filters[2], filters[1])
        self.Up_conv3 = conv_block(filters[2], filters[1])

        self.Up2 = up_conv(filters[1], filters[0])
        self.Up_conv2 = conv_block(filters[1], filters[0])

        self.Conv = nn.Conv2d(filters[0], out_ch, kernel_size=1, stride=1, padding=0)

        self.active = torch.nn.Sigmoid()

    def forward(self, x):
        e1 = self.Conv1(x)

        e2 = self.Maxpool1(e1)
        e2 = self.Conv2(e2)

        # plt.imshow(torch.sum(e2[0], dim=0).cpu().numpy())
        # plt.show()

        e3 = self.Maxpool2(e2)
        e3 = self.Conv3(e3)
        # plt.imshow(torch.sum(e3[0], dim=0).cpu().numpy())
        # plt.show()

        e4 = self.Maxpool3(e3)
        e4 = self.Conv4(e4)

        # plt.imshow(torch.sum(e4[0], dim=0).cpu().numpy())
        # plt.show()

        e5 = self.Maxpool4(e4)
        e5 = self.Conv5(e5)

        # plt.imshow(torch.sum(e5[0], dim=0).cpu().numpy())
        # plt.show()

        d5 = self.Up5(e5)
        d5 = torch.cat((e4, d5), dim=1)

        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((e3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((e2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((e1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        out = self.Conv(d2)

        if not self.training:
            return self.active(out)

        return out



class ResNet50_Up(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        # 1) 编码器：ResNet50 去掉 avgpool & fc
        backbone = models.resnet50(pretrained=pretrained)
        # backbone = ResNet(last_stride=1,
        #                 block=Bottleneck,
        #                 layers=[3, 4, 6, 3])
        # backbone.load_param('../models/resnet50-19c8e357.pth')
        self.conv1 = backbone.conv1   # out: 64, 1/2
        self.bn1   = backbone.bn1
        # self.relu  = backbone.relu
        self.maxpool = backbone.maxpool  # out: 64, 1/4

        self.layer1 = backbone.layer1    # out: 256, 1/4
        self.layer2 = backbone.layer2    # out: 512, 1/8
        self.layer3 = backbone.layer3    # out: 1024,1/16
        self.layer4 = backbone.layer4    # out: 2048,1/32

        # 2) 解码器：逐步上采样 + 跳跃连接
        # 每一级反卷积都将空间尺寸 ×2，同时输出通道数逐步减半
        # self.up4 = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        self.up4 = up_conv(2048, 1024)
        self.dec4 = nn.Sequential(
            nn.Conv2d(1024+1024, 1024, 3, padding=1, bias=False),
            nn.BatchNorm2d(1024), nn.ReLU(inplace=True),
        )

        # self.up3 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up3 = up_conv(1024, 512)
        self.dec3 = nn.Sequential(
            nn.Conv2d(512+512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )

        # self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up2 = up_conv(512, 256)
        self.dec2 = nn.Sequential(
            nn.Conv2d(256+256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )

        # self.up1 = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        self.up1 = up_conv(256, 64)
        self.dec1 = nn.Sequential(
            nn.Conv2d(64+64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )

        # 最后再 ×2 回到原始 1/2 → 1 分辨率
        # self.up0 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.up0 = up_conv(64, 64)
        self.final = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # 编码
        # x0 = self.relu(self.bn1(self.conv1(x)))  # 1/2
        x0 = self.bn1(self.conv1(x))  # 1/2
        x1 = self.maxpool(x0)                    # 1/4   128, 64, 32, 64
        f1 = self.layer1(x1)                     # 1/4, C=256  128, 256, 32, 64
        f2 = self.layer2(f1)                     # 1/8, C=512  128, 512, 16, 32
        f3 = self.layer3(f2)                     # 1/16,C=1024  128, 1024, 8, 16
        f4 = self.layer4(f3)                     # 1/32,C=2048  128, 2048, 4, 8

        # 解码 + 跳跃
        d4 = self.up4(f4)                        # 1/16, C=1024  128, 1024, 8, 16
        d4 = torch.cat([d4, f3], dim=1)
        d4 = self.dec4(d4)                       # 128, 1024, 8, 16       1024, 8, 16

        d3 = self.up3(d4)                        # 1/8, C=512  128, 512, 16, 32
        d3 = torch.cat([d3, f2], dim=1)
        d3 = self.dec3(d3)                       # 128, 512, 16, 32       512, 16, 32

        d2 = self.up2(d3)                        # 1/4, C=256  128, 256, 32, 64
        d2 = torch.cat([d2, f1], dim=1)
        d2 = self.dec2(d2)                       # 128, 256, 32, 64       256, 32, 64

        d1 = self.up1(d2)                        # 1/2, C=64  128, 64, 64, 128
        d1 = torch.cat([d1, x0], dim=1)
        d1 = self.dec1(d1)                       # 128, 64, 64, 128       64, 32, 64
        # plt.imshow(torch.sum(d1[0], dim=0).detach().cpu().numpy())
        # plt.show()

        d0 = self.up0(d1)                        # 原始, C=64    128, 64, 128, 256
        out = self.final(d0)                     # 原始, C=num_classes
        # plt.imshow(torch.sum(out[0], dim=0).detach().cpu().numpy())
        # plt.show()

        # 如果是二分类可做 sigmoid，多分类可 softmax

        if not self.training:
            out = torch.sigmoid(out)
            return out, (d0, d1, d2, d3, d4)
        return out  # , (d1, d2, d3, d4)

