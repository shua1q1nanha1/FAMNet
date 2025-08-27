import cv2
import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt

# from .backbones.BoTNet import BoTNet, Bottleneck_
from .backbones.resnet import ResNet, BasicBlock, Bottleneck
from loss.arcface import ArcFace


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, model='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, model='fan_in')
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


class Backbone(nn.Module):
    def __init__(self, num_classes, cfg):
        super(Backbone, self).__init__()
        last_stride = cfg.LAST_STRIDE
        model_path = cfg.PRETRAIN_PATH

        model_name = cfg.MODEL_NAME
        pretrain_choice = cfg.PRETRAIN_CHOICE
        if model_name == 'resnet50':
            self.in_planes = 2048
            self.base = ResNet(last_stride=last_stride,
                               block=Bottleneck,
                               layers=[3, 4, 6, 3])
            if pretrain_choice == 'imagenet':
                self.base.load_param(model_path)
                print('Loading pretrained ImageNet model......')
        # elif model_name == 'botnet':
        #     self.in_planes = 2048
        #     self.base = BoTNet(block=Bottleneck_,
        #                        num_blocks=[3, 4, 6, 3], num_classes=num_classes, resolution=(128, 256), heads=4)
        #     if pretrain_choice == 'imagenet':
        #         checkpoint =torch.load(model_path)
        #         for name, param in self.base.named_parameters():
        #             if 'fc' in name:
        #                 continue
        #             if name in checkpoint:
        #                 param.data = checkpoint[name]
        #         print('Loading pretrained ImageNet model......')

        else:
            print('unsupported backbone! only support resnet50, but got {}'.format(model_name))


        self.gap = nn.AdaptiveAvgPool2d(1)
        self.num_classes = num_classes


        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

    def forward(self, x, label=None):  # label is unused if self.cos_layer == 'no'
        img = x
        x = self.base(x)
        global_feat = self.gap(x)
        global_feat = global_feat.view(global_feat.shape[0], -1)  # flatten to (bs, 2048)
        feat = self.bottleneck(global_feat)
        # show_feat_map(x[0], 'feat_map')
        # show_cam(self.classifier.weight, label, x, img)

        # 默认返回的是 bn 后的特征向量，用于三元组损失。
        if self.training:
            cls_score = self.classifier(feat)
            return cls_score, global_feat  # global feature for triplet loss  global_feat_才是 bs, 2048 维度
        else:
            return feat
        # return global_feat

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            if 'classifier' in i or 'arcface' in i:
                continue
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

class Model_mm(nn.Module):
    def __init__(self, num_classes, cfg):
        super(Model_mm, self).__init__()
        # 三个提取初级特征的模型
        self.rgb_backbone = Backbone(num_classes, cfg)
        self.nir_backbone = Backbone(num_classes, cfg)
        self.tir_backbone = Backbone(num_classes, cfg)


        # 分类层
        self.in_planes = 2048 * 3  # 三个公共特征，三个特有模态特征!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.num_classes = num_classes

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)


    def forward(self, x1, x2, x3, target=None):
        # show_imgs((x1[0], x2[0], x3[0]))
        if self.training:
            cls_x1, x1 = self.rgb_backbone(x1, target)  # cls_x1,
            cls_x2, x2 = self.nir_backbone(x2, target)
            cls_x3, x3 = self.tir_backbone(x3, target)
            # 直接特征融合
            feat_3m_v = torch.cat((x1, x2, x3), dim=1)
            fused_feature_v_bn = self.bottleneck(feat_3m_v)
            # cls_score = self.classifier(feat_3m_v)
            cls_score = self.classifier(fused_feature_v_bn)
            # (fused_feature_v_bn)
            return cls_x1, x1, cls_x2, x2, cls_x3, x3, feat_3m_v, cls_score
        else:
            x1 = self.rgb_backbone(x1)
            x2 = self.nir_backbone(x2)
            x3 = self.tir_backbone(x3)
            # 直接特征融合
            feat_3m_v = torch.cat((x1, x2, x3), dim=1)
            fused_feature_v_bn = self.bottleneck(feat_3m_v)
        return feat_3m_v  # fused_feature_v_bn
        # return fused_feature_v_bn



def show_feat_map(x, title=None):
    if x.shape[0] == 3:  # 三个模态的特征图
        for i in range(len(x)):
            plt.subplot(1, len(x), i+1)
            plt.imshow(torch.sum(x[i], dim=0).detach().cpu().numpy())
            if title is not None:
                plt.title(title[i])
            # plt.colorbar()
    else:  # 只有一个特征图
        plt.imshow(torch.sum(x, dim=0).detach().cpu().numpy())  # 裁剪之后
        plt.title(title)
        plt.colorbar()
    plt.show()

def show_imgs(imgs):  # 三张图  rgb, nir, tir
    for i in range(len(imgs)):
        # 标准化参数
        PIXEL_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)  # 转为 (C, 1, 1) 形状
        PIXEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)

        # 反标准化
        img_original = imgs[i].cpu() * PIXEL_STD + PIXEL_MEAN

        # 还原到 [0, 255] 范围内
        img_original = torch.clamp(img_original, 0, 1)  # 限制在 [0, 1] 范围内
        img_original = (img_original * 255).byte()  # 转为 uint8 类型

        # 转为 NumPy 数组 (H, W, C) 格式
        img_np = img_original.permute(1, 2, 0).numpy()

        # 显示图像
        plt.subplot(1, 3, i+1)

        plt.imshow(img_np)
    plt.show()


def show_cam(fc_weight, target, feature_map, img):
    img = img.cpu().numpy()[0]  # 每个 batch 取一个就够了，没必要看那么多

    img = img.transpose(1, 2, 0)
    restored_image = np.zeros_like(img)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    # for i in range(img[0].shape[0]):
    for j in range(3):  # 对每个通道进行还原
        restored_image[:, :, j] = img[:, :, j] * std[j] + mean[j]
    # 将像素值限制在 [0, 1] 范围内
    restored_image = np.clip(restored_image, 0, 1)

    b, c, h, w = feature_map.shape
    num_class = fc_weight.shape[0]
    # 遍历一个batch中的每个样本
    for k in range(b):  # 遍历每个样本
        weights_gt = fc_weight[target[k]].unsqueeze(0)  # 和gt 相同的  # .detach()
        # 计算CAM
        # 激活 gt 类别特征映射
        cam = torch.mm(weights_gt, feature_map[k].reshape(c, h * w)).reshape(h, w)
        # 归一化？？？
        cam = (cam - torch.min(cam)) / (torch.max(cam) - torch.min(cam))
        upsample = cv2.resize((cam.cpu().detach().numpy() * 255).astype("uint8"), (restored_image.shape[1], restored_image.shape[0]))
        heatmap = cv2.applyColorMap(upsample, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        result = heatmap * 0.4 + np.asarray(restored_image * 255) * 0.6
        plt.figure(1)
        plt.imshow(np.uint8(result))
        plt.show()
        break



def make_model(cfg, num_class):
    model = Model_mm(num_class, cfg)
    return model
