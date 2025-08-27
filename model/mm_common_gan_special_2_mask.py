import copy

import torch
import torch.nn as nn
from einops import rearrange
from matplotlib import pyplot as plt

from .backbones.resnet import ResNet, BasicBlock, Bottleneck
# from .backbones.resnet_gelu import ResNet, BasicBlock, Bottleneck
from loss.arcface import ArcFace
import torch.nn.functional as F


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class NonLocalBlock2D(nn.Module):
    """
    func: 非局部信息统计的注意力机制
    inputs:
        in_channels:输入的通道数，输入是batch_first = True。
        inter_channels: 生成attention时Conv的输出通道数，一般为in_channels//2.
                        如果为None, 则自动为in_channels//2
        dimension: 默认2.可选为[1,2,3]，
                  1：输入为size = [batch,in_channels, width]或者[batch,time_steps,seq_length]，可表示时序数据
                  2: 输入size = [batch, in_channels, width,height], 即图片数据
                  3: 输入size = [batch, time_steps, in_channels, width,height]，即视频数据

        sub_sample: 默认True,是否在Attention过程中对input进行size降低，即w,h = w//2, h//2
        bn_layer: 默认True

    """

    def __init__(self,
                 in_channels,
                 inter_channels=None,
                 dimension=2,
                 sub_sample=True,
                 bn_layer=True):
        super(NonLocalBlock2D, self).__init__()

        assert dimension in [1, 2, 3]

        self.dimension = dimension
        self.sub_sample = sub_sample

        self.in_channels = in_channels
        self.inter_channels = inter_channels

        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            # 进行压缩得到channel个数
            if self.inter_channels == 0:
                self.inter_channels = 1


        conv_nd = nn.Conv2d
        max_pool_layer = nn.MaxPool2d(kernel_size=(2, 2))
        bn = nn.BatchNorm2d

        self.g = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)

        if bn_layer:
            self.W = nn.Sequential(
                conv_nd(in_channels=self.inter_channels,
                        out_channels=self.in_channels,
                        kernel_size=1,
                        stride=1,
                        padding=0), bn(self.in_channels))
            nn.init.constant_(self.W[1].weight, 0)
            nn.init.constant_(self.W[1].bias, 0)
        else:
            self.W = conv_nd(in_channels=self.inter_channels,
                             out_channels=self.in_channels,
                             kernel_size=1,
                             stride=1,
                             padding=0)
            nn.init.constant_(self.W.weight, 0)
            nn.init.constant_(self.W.bias, 0)

        self.theta = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.phi = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)

        if sub_sample:
            self.g = nn.Sequential(self.g, max_pool_layer)
            self.phi = nn.Sequential(self.phi, max_pool_layer)

    def forward(self, x, mask):

        batch_size = x.size(0)

        g_x = self.g(x)
        g_x = g_x.view(batch_size, self.inter_channels, -1)  # [B, C1, N1]
        g_x = g_x.permute(0, 2, 1)  # [B, N1, C1]

        # 是不是使用  mask ！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！!!!!!!  x  !!!  mask  ????  !!!!!!!!!!!!!!!!!!!!!!
        theta_x = self.theta(mask)  # 16, 128, 32, 64
        theta_x = theta_x.view(batch_size, self.inter_channels, -1)  # [B, C1, N]  16, 128, 2048
        theta_x = theta_x.permute(0, 2, 1)  # [B, N, C1]  16, 2048, 128

        phi_x = self.phi(x)
        phi_x = phi_x.view(batch_size, self.inter_channels, -1)  # [B, C1, N1]  16, 128, 512

        f = torch.matmul(theta_x, phi_x)  # [B,N,N1]

        f_div_C = F.softmax(f, dim=-1)

        y = torch.matmul(f_div_C, g_x)  # [B,N,N1] *[B, N1, C1] = [B,N,C1]
        y = y.permute(0, 2, 1).contiguous()  # [B,C1,N]

        size = [batch_size, self.inter_channels] + list(x.size()[2:])
        y = y.view(size)  # size = [B,N,C1,x.size()[2:]]

        W_y = self.W(y)  # 1 × 1 卷积 size = x.size()
        z = W_y + x  # 残差连接
        return z


class Backbone(nn.Module):
    def __init__(self, num_classes, cfg):
        super(Backbone, self).__init__()
        last_stride = cfg.LAST_STRIDE
        model_path = cfg.PRETRAIN_PATH

        model_name = cfg.MODEL_NAME
        pretrain_choice = cfg.PRETRAIN_CHOICE
        if model_name == 'resnet50':
            resnet = ResNet(last_stride=last_stride,
                            block=Bottleneck,
                            layers=[3, 4, 6, 3])
            if pretrain_choice == 'imagenet':
                resnet.load_param(model_path)
                print('Loading pretrained ImageNet model......')
        else:
            print('unsupported backbone! only support resnet50, but got {}'.format(model_name))

        self.conv0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.maxpool)  # 输出 C0=64, spatial=1/4
        self.layer1 = resnet.layer1  # 输出 C1=256, spatial=1/4
        self.layer2 = resnet.layer2  # 输出 C2=512, spatial=1/8
        self.layer3_p = resnet.layer3[0]

        self.cross_attention_2 = NonLocalBlock2D(256, sub_sample=True)

    def forward(self, x, mask):  # label is unused if self.cos_layer == 'no'
        x = self.conv0(x)  # 16, 64, 32, 64

        x = self.layer1(x)  # 16, 256, 32, 64

        x = self.cross_attention_2(x, mask[2])

        x = self.layer2(x)  # 16, 512, 16, 32

        x = self.layer3_p(x)
        return x

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            if 'classifier' in i or 'arcface' in i:
                continue
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))


class MCAA(nn.Module):
    def __init__(self, in_channels, reduction=4, dilation_rates=[1, 2, 3]):
        super(MCAA, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, stride=1, bias=False)
        self.gelu = nn.GELU()
        self.dilated_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels // reduction, in_channels // reduction, kernel_size=3, stride=1, padding=1,
                          dilation=1),  # 之前是分组卷积!!!!!
                nn.BatchNorm2d(in_channels // reduction),
                nn.ReLU(inplace=True)
                # nn.GELU()
            ),
            nn.Sequential(
                nn.Conv2d(in_channels // reduction, in_channels // reduction, kernel_size=3, stride=1, padding=2,
                          dilation=2),  # 之前是分组卷积!!!!!
                nn.BatchNorm2d(in_channels // reduction),
                nn.ReLU(inplace=True)
                # nn.GELU()
            ),
            nn.Sequential(
                nn.Conv2d(in_channels // reduction, in_channels // reduction, kernel_size=5, stride=1, padding=4,
                          dilation=2),  # 之前是分组卷积!!!!!
                nn.BatchNorm2d(in_channels // reduction),
                nn.ReLU(inplace=True)
                # nn.GELU()
            ),
        ])

        # 融合不同尺度的信息
        self.fusion = nn.Sequential(
            nn.Conv2d((in_channels // reduction) * len(dilation_rates), in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            # nn.ReLU(inplace=True)
            nn.GELU()
        )
        # 通道注意力机制
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            # nn.ReLU(inplace=True),
            nn.GELU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 多尺度膨胀卷积，获取大感受野
        redim_x = self.gelu(self.conv1(x))
        multi_scale_feats = [conv(redim_x) for conv in self.dilated_convs]
        concat_feat = torch.cat(multi_scale_feats, dim=1)
        fused_feat = self.fusion(concat_feat)

        # 通道注意力
        channel_weight = self.channel_attn(fused_feat)
        out = fused_feat * channel_weight

        return out + x  # 残差连接


class SpecialFeatureExtractor(nn.Module):
    def __init__(self, num_classes, cfg):
        super(SpecialFeatureExtractor, self).__init__()
        last_stride = cfg.LAST_STRIDE
        model_path = cfg.PRETRAIN_PATH
        pretrain_choice = cfg.PRETRAIN_CHOICE
        if cfg.MODEL_NAME == 'resnet50':
            resnet = ResNet(last_stride=last_stride,
                            block=Bottleneck,
                            layers=[3, 4, 6, 3])
            if pretrain_choice == 'imagenet':
                resnet.load_param(model_path)
                print('Loading pretrained ImageNet model......')

        self.layer3_2 = nn.Sequential(*resnet.layer3[1:])
        self.layer4 = copy.deepcopy(resnet.layer4)
        self.in_planes = 2048
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.num_classes = num_classes

        # !!!!!!!!!!!!!!  _2  !!!!!!!!!!!!!!!!!!!
        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)


    def forward(self, x, mask):
        x = self.layer3_2(x)  # 16, 1024, 8, 16

        x_fm = self.layer4(x)  # 16, 2048, 8, 16
        x = self.gap(x_fm)  # (b, 2048, 1, 1)
        x = x.view(x.size(0), -1)
        x_bn = self.bottleneck(x)
        cls_score = self.classifier(x_bn)
        return cls_score, x, x_fm


class Model_mm(nn.Module):
    def __init__(self, num_classes, cfg, discriminator=None):
        super(Model_mm, self).__init__()
        last_stride = cfg.LAST_STRIDE
        model_path = cfg.PRETRAIN_PATH
        pretrain_choice = cfg.PRETRAIN_CHOICE
        if cfg.MODEL_NAME == 'resnet50':
            resnet = ResNet(last_stride=last_stride,
                            block=Bottleneck,
                            layers=[3, 4, 6, 3])

            if pretrain_choice == 'imagenet':
                resnet.load_param(model_path)
                print('Loading pretrained ImageNet model......')

        # 三个提取初级特征的模型
        res_conv4_2_5 = nn.Sequential(*resnet.layer3[1:])
        self.rgb_backbone = Backbone(num_classes, cfg)
        self.nir_backbone = Backbone(num_classes, cfg)
        self.tir_backbone = Backbone(num_classes, cfg)

        # 提取特征后设计公共特征提取模块
        self.common_feature_extractor = nn.Sequential(copy.deepcopy(res_conv4_2_5), copy.deepcopy(resnet.layer4), )

        # 各个模态的特征提取模块
        self.rgb_special = SpecialFeatureExtractor(num_classes, cfg)
        self.nir_special = SpecialFeatureExtractor(num_classes, cfg)
        self.tir_special = SpecialFeatureExtractor(num_classes, cfg)

        self.fusion_layer = nn.Sequential(nn.Linear(2048 * 4, 2048), nn.GELU(), nn.Linear(2048, 2048 * 4))  # 降维？？？？
        # 预测出三个权重值，和三个分支的预测真是标签的权重做损失，促使这个权重层关注当前模态可不可靠，作为一个置信度
        self.weight_layer = nn.Sequential(nn.Linear(2048 * 3, 2048), nn.GELU(), nn.Linear(2048, 3))

        # 最终的分类层
        self.in_planes = 2048 * 4  # 三个公共特征，三个特有模态特征!!!!!!!!
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.num_classes = num_classes

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        self.dropout = nn.Dropout(0.4)  # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!dropout !!!!!!!!!!!!!!!!!!!!

        # 判别器
        # self.discriminator = discriminator

    def forward(self, x1, x2, x3, mask):

        x1 = self.rgb_backbone(x1, mask[0])
        x2 = self.nir_backbone(x2, mask[1])
        x3 = self.tir_backbone(x3, mask[2])
        # 公共特征提取模块
        cm_x1_fm = self.common_feature_extractor(x1)  # !!!!! .detach() 不进行梯度反传，看看特有特征到底能不能学到东西!!!!!!!!!!!!!!
        cm_x2_fm = self.common_feature_extractor(x2)
        cm_x3_fm = self.common_feature_extractor(x3)

        cm_x1 = nn.functional.avg_pool2d(cm_x1_fm, cm_x1_fm.shape[2:4])
        cm_x2 = nn.functional.avg_pool2d(cm_x2_fm, cm_x2_fm.shape[2:4])
        cm_x3 = nn.functional.avg_pool2d(cm_x3_fm, cm_x3_fm.shape[2:4])
        cm_x1 = cm_x1.view(cm_x1.shape[0], -1)  # flatten to (bs, 2048)
        cm_x2 = cm_x2.view(cm_x2.shape[0], -1)  # flatten to (bs, 2048)
        cm_x3 = cm_x3.view(cm_x3.shape[0], -1)  # flatten to (bs, 2048)

        cm_x = (cm_x1 + cm_x2 + cm_x3) / 3

        # if self.training:
        #     # 生成器判别模态预测，用来计算损失 训练 生成器
        #     g_m_cls_1 = self.discriminator(cm_x1)
        #     g_m_cls_2 = self.discriminator(cm_x2)
        #     g_m_cls_3 = self.discriminator(cm_x3)
        #     gm_cls = (g_m_cls_1, g_m_cls_2, g_m_cls_3)
        cm_x_all = (cm_x1, cm_x2, cm_x3)

        # 每个模态特有特征
        cls_x1, sp_x1, sp_x1_fm = self.rgb_special(x1, mask)
        cls_x2, sp_x2, sp_x2_fm = self.nir_special(x2, mask)
        cls_x3, sp_x3, sp_x3_fm = self.tir_special(x3, mask)

        # 特征融合
        # 先给三个模态赋予自适应权重，然后再拼接
        fused_feature_3 = torch.cat((sp_x1, sp_x2, sp_x3), dim=1)
        # weight_3f = F.softmax(self.weight_layer(fused_feature_3), dim=-1)
        weight_3f = self.weight_layer(fused_feature_3)
        weight_3f_sf = F.softmax(weight_3f, dim=-1) + 1  # 加1，避免整体削弱信息？？？？？？？！！！！！！！！！！！！！！
        w1, w2, w3 = weight_3f_sf[:, 0].unsqueeze(1), weight_3f_sf[:, 1].unsqueeze(1), weight_3f_sf[:, 2].unsqueeze(1)

        fused_feature_3 = torch.cat((w1 * sp_x1[:], w2 * sp_x2[:], w3 * sp_x3[:]), dim=1)
        fused_feature = torch.cat((cm_x, fused_feature_3), dim=1)
        fused_feature = self.fusion_layer(fused_feature)

        # 特征分类
        fused_feature_bn = self.bottleneck(fused_feature)
        # fused_feature_bn = self.dropout(fused_feature_bn)  # ！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！
        cls_score = self.classifier(fused_feature_bn)

        # 训练阶段不止要返回特征，还要返回backbone的分类结果
        if self.training:
            # return (gm_cls, cm_x_all, sp_x1, sp_x2, sp_x3, fused_feature, cls_score, (cls_x1, cls_x2, cls_x3),
            #         weight_3f_sf)
            return (cm_x_all, sp_x1, sp_x2, sp_x3, fused_feature, cls_score, (cls_x1, cls_x2, cls_x3),
                    weight_3f_sf)
        return fused_feature_bn


def make_model(cfg, num_class, discriminator=None):
    model = Model_mm(num_class, cfg, discriminator)
    return model
