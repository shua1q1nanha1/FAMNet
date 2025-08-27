import random
from datetime import datetime

import cv2
import torch
import torchvision.transforms as T
from PIL import Image
from matplotlib import pyplot as plt
import torchvision.transforms.functional as TF
from datasets.preprocessing import RandomErasing
from torch.utils.data import DataLoader
from datasets.msvr310_mask import MSVR310_MASK
from datasets.RGBNT100_mask import RGBNT100_MASK
from datasets.bases import ImageDataset, ImageDataset_mask, ImageDataset_2, ImageDataset_mask_rgbnt100
from model.mask_predictor import UNet, ResNet50_Up
from solver import make_optimizer, WarmupMultiStepLR
from utils.logger import setup_logger
from torch.backends import cudnn


def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    msvr 有sceneid， rgbn 用 trackid随便弄一下，后面不管   训练阶段不需要 sceneid
    """
    imgs1, imgs2, imgs3, imgs1_mask, imgs2_mask, imgs3_mask, imgpaths, = zip(*batch)
    mask1_np = np.array(imgs1_mask)  # 转为 numpy 数组
    mask2_np = np.array(imgs2_mask)  # 转为 numpy 数组
    mask3_np = np.array(imgs3_mask)  # 转为 numpy 数组
    # 获取白色区域作为前景：255,255,255
    binary_mask1 = np.all(mask1_np == [255, 255, 255], axis=-1).astype(np.uint8)  # shape: (H, W)
    binary_mask2 = np.all(mask2_np == [255, 255, 255], axis=-1).astype(np.uint8)  # shape: (H, W)
    binary_mask3 = np.all(mask3_np == [255, 255, 255], axis=-1).astype(np.uint8)  # shape: (H, W)
    # 转为Tensor
    mask1_tensor = torch.from_numpy(binary_mask1).unsqueeze(1).float()  # shape: (1, H, W)
    mask2_tensor = torch.from_numpy(binary_mask2).unsqueeze(1).float()  # shape: (1, H, W)
    mask3_tensor = torch.from_numpy(binary_mask3).unsqueeze(1).float()  # shape: (1, H, W)
    return (torch.stack(imgs1, dim=0), torch.stack(imgs2, dim=0), torch.stack(imgs3, dim=0),
            mask1_tensor, mask2_tensor, mask3_tensor)  # path用来跟踪灰度图


def val_collate_fn(batch):
    imgs1, imgs2, imgs3, pids, camids, trackid, img_paths = zip(*batch)
    trackid = torch.LongTensor(trackid)
    return torch.stack(imgs1, dim=0), torch.stack(imgs2, dim=0), torch.stack(imgs3,
                                                                             dim=0), pids, camids, trackid, img_paths


class SegmentationTransform:
    def __init__(self, cfg):
        self.size = cfg.INPUT_SIZE
        self.mean = cfg.PIXEL_MEAN
        self.std = cfg.PIXEL_STD
        self.resize = T.Resize(self.size, interpolation=TF.InterpolationMode.BILINEAR)
        self.resize_m = T.Resize(self.size, interpolation=TF.InterpolationMode.NEAREST)  # for mask
        self.pad = T.Pad(10)
        self.crop = T.RandomCrop(self.size)
        # 我们不用 RandomHorizontalFlip 这个 Module，手动在 __call__ 里 flip，
        # 这样才能拿到同一个随机值。
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=self.mean, std=self.std)

    def __call__(self, image, mask):
        # 1) Resize
        image = self.resize(image)
        mask = self.resize_m(mask)

        # 2) RandomHorizontalFlip
        if random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # 3) Pad
        image = self.pad(image)
        mask = self.pad(mask)

        # 4) RandomCrop — 先拿随机参数
        i, j, h, w = T.RandomCrop.get_params(image, output_size=self.size)
        image = TF.crop(image, i, j, h, w)
        mask = TF.crop(mask, i, j, h, w)

        # 5) ToTensor + normalize
        image = self.to_tensor(image)
        image = self.normalize(image)

        # 6) mask 转为 LongTensor（假设你的 mask 上每个像素是类别编号）
        # mask = self.to_tensor(mask)
        # mask = torch.from_numpy(np.array(mask, copy=False)).long()

        return image, mask


def make_dataloader(cfg):
    # train_transforms = T.Compose([
    #     T.Resize(cfg.INPUT_SIZE),
    #     # T.RandomHorizontalFlip(p=0.5),
    #     T.Pad(10),
    #     T.RandomCrop(cfg.INPUT_SIZE),
    #     T.ToTensor(),
    #     T.Normalize(mean=cfg.PIXEL_MEAN, std=cfg.PIXEL_STD),
    #     # RandomErasing(probability=0.5, mean=cfg.PIXEL_MEAN)  # (0.4914, 0.4822, 0.4465)
    # ])

    train_transforms = SegmentationTransform(cfg)

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT_SIZE),
        T.ToTensor(),
        T.Normalize(mean=cfg.PIXEL_MEAN, std=cfg.PIXEL_STD),
    ])

    num_workers = cfg.DATALOADER_NUM_WORKERS
    dataset = MSVR310_MASK(root=cfg.DATA_DIR, verbose=True)
    # dataset = RGBNT100_MASK(root=cfg.DATA_DIR, verbose=True)

    if cfg.DATASETS_NAMES == "msvr310" or cfg.DATASETS_NAMES == "RGBNT201":
        train_set = ImageDataset_mask(dataset.train, train_transforms)
        val_set = ImageDataset_2(dataset.query + dataset.gallery, val_transforms)
    else:
        train_set = ImageDataset_mask_rgbnt100(dataset.train, train_transforms)
        val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)

    num_classes = dataset.num_train_pids

    train_loader = DataLoader(train_set,
                              batch_size=cfg.BATCH_SIZE,
                              shuffle=True,
                              num_workers=num_workers,
                              sampler=None,
                              collate_fn=train_collate_fn,  # customized batch sampler
                              drop_last=True
                              )

    val_loader = DataLoader(val_set,
                            batch_size=cfg.TEST_IMS_PER_BATCH,
                            shuffle=False, num_workers=num_workers,
                            collate_fn=val_collate_fn
                            )
    return train_loader, val_loader, len(dataset.query), num_classes


import logging
import numpy as np
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.meter import AverageMeter


def dice_loss(prediction, target):
    """Calculating the dice loss
    Args:
        prediction = predicted image
        target = Targeted image
    Output:
        dice_loss"""
    smooth = 1.0
    i_flat = prediction.view(-1)
    t_flat = target.view(-1)
    intersection = (i_flat * t_flat).sum()
    return 1 - ((2. * intersection + smooth) / (i_flat.sum() + t_flat.sum() + smooth))


def calc_loss(prediction, target, bce_weight=0.5):
    """Calculating the loss and metrics
    Args:
        prediction = predicted image
        target = Targeted image
        metrics = Metrics printed
        bce_weight = 0.5 (default)
    Output:
        loss : dice loss of the epoch """
    bce = F.binary_cross_entropy_with_logits(prediction, target)
    prediction = F.sigmoid(prediction)
    dice = dice_loss(prediction, target)
    loss = bce * bce_weight + dice * (1 - bce_weight)
    return loss

def generate_grad_cam(model, inputs, target_layer_name, target):
    model.train()

    def forward_hook_1(module, input, output):
        nonlocal feature_maps_1
        feature_maps_1 = output

    def backward_hook_1(module, grad_in, grad_out):
        nonlocal gradients_1
        gradients_1 = grad_out[0]

    feature_maps_1, gradients_1 = None, None

    target_layer = dict(model.named_modules())[target_layer_name]
    target_layer.register_forward_hook(forward_hook_1)
    target_layer.register_backward_hook(backward_hook_1)

    mask = model(inputs)

    loss = calc_loss(mask, target)

    # Backward pass
    model.zero_grad()
    loss.backward()

    cam1 = compute_grad_cam(gradients_1, feature_maps_1,
                            (inputs.shape[3], inputs.shape[2]))  # 如果不是想得到三个分支的热力图，而是一个分支不同阶段的热力图？
    return cam1


def compute_grad_cam(gradients, feature_maps, size):
    weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # Global average pooling on gradients
    cam = torch.sum(weights * feature_maps, dim=1, keepdim=True)  # Weighted sum of feature maps

    cam = F.relu(cam)  # ReLU to retain positive values only
    cam = cam[0].detach().cpu().numpy()  # Remove batch dimension and convert to numpy
    cam = cam[0]  # Remove channel dimension

    cam = cv2.resize(cam, (size[0], size[1]))  # Resize to match input dimensions
    cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam))  # Normalize to [0, 1]
    return cam


def restore_img(img):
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
    return restored_image


def visualize_grad_cam(cam, img):
    restored_img1 = restore_img(img)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    superimposed_img = heatmap * 0.4 + np.asarray(restored_img1 * 255) * 0.6
    plt.figure(1)
    plt.imshow(np.uint8(superimposed_img))
    plt.title('h1')

    # plt.axis('off')
    plt.show()

def visualize_grad_cam_(model, inputs, target_layer_name, target):
    cam = generate_grad_cam(model, inputs, target_layer_name, target)
    visualize_grad_cam(cam, inputs)

def do_train(epoch,
             model,
             train_loader,
             val_loader,
             optimizer,
             scheduler, output_dir):
    log_period = 20
    device = "cuda"
    epochs = epoch
    logger = logging.getLogger('predictor.train')
    logger.info('start training')

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    loss_meter = AverageMeter()
    loss_fn = nn.CrossEntropyLoss()

    # train
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        scheduler.step()
        model.train()
        # 训练阶段不需要 sceneid
        for n_iter, (imgs1, imgs2, imgs3, imgs1_mask, imgs2_mask, imgs3_mask) in enumerate(train_loader):
            optimizer.zero_grad()
            imgs1, imgs2, imgs3 = imgs1.to(device), imgs2.to(device), imgs3.to(device)

            target_1 = imgs1_mask.to(device)
            target_2 = imgs2_mask.to(device)
            target_3 = imgs3_mask.to(device)

            visualize_grad_cam_(model, imgs1, "bn1", target_1)
            visualize_grad_cam_(model, imgs1, "layer1", target_1)
            visualize_grad_cam_(model, imgs1, "layer2", target_1)
            visualize_grad_cam_(model, imgs1, "layer3", target_1)
            visualize_grad_cam_(model, imgs1, "layer4", target_1)
            visualize_grad_cam_(model, imgs1, "dec4", target_1)
            visualize_grad_cam_(model, imgs1, "dec3", target_1)
            visualize_grad_cam_(model, imgs1, "dec2", target_1)
            visualize_grad_cam_(model, imgs1, "dec1", target_1)
            visualize_grad_cam_(model, imgs1, "final", target_1)

            f1 = model(imgs1)
            f2 = model(imgs2)
            f3 = model(imgs3)
            loss = calc_loss(f1, target_1) + calc_loss(f2, target_2) + calc_loss(f3, target_3)
            # loss = F.mse_loss(f1, target_1) + F.mse_loss(f2, target_2) + F.mse_loss(f3, target_3)
            loss.backward()
            optimizer.step()
            loss_meter.update(loss.item(), imgs1.shape[0])

            if (n_iter + 1) % log_period == 0:
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader),
                                    loss_meter.avg, scheduler.get_lr()[0]))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch, train_loader.batch_size / time_per_batch))

        torch.save(model.state_dict(), os.path.join(output_dir, 'predictor_t.pth'))  # 只保存一个最新的模型吧


# 输入： 原图 + 蒙版 -》 输出： 图像最终结果（数组形式）
def show_mask(image, mask):
    imgs = image

    color_ = [255, 255, 255]  # 把mask做成 白色蒙版
    mask = mask.cpu().numpy()
    # plt.imshow(mask[0].squeeze(0))
    # plt.colorbar()
    # plt.show()
    mask = (mask > 0.2).astype(np.uint8)
    mask = mask.squeeze(1)
    image = np.stack([np.array(img, dtype=np.uint8) for img in image], axis=0)
    image[mask == 1] = color_  # [200, 255, 200]  # 将 mask 为 1 的区域设置为白色

    # for img, mask_img in zip(imgs, image):
    #     show_img = img*0.7 + (mask_img/255) * 0.3
    #     plt.imshow(show_img)
    #     plt.show()

    # b, h, w = mask.shape  # 从mask中 取出蒙版的 高 与 宽
    # for k in range(0, b):
    #     # mask 的形状是（1 X 图像高 X 图像宽）
    #     color_ = [255, 255, 255]  # 把mask做成 白色蒙版
    #     color = np.array(color_)  # 把mask做成 bai's色蒙版
    #     imageResult = mask[k].reshape(h, w, 1) * color.reshape(1, 1, -1)  # 把mask蒙版形状改为 （图像高 X 图像宽 X 3）
    #     # 便利原图像素点，将蒙版点更新到原图的
    #     for i in range(0, h):
    #         for j in range(0, w):
    #             # 判断mask蒙版中的rbg是否为绿色
    #             if color_[0] == imageResult[i][j][0] and color_[1] == imageResult[i][j][1] and color_[2] == \
    #                     imageResult[i][j][2]:
    #                 image[k][i][j] = color_  # 将image原图中对应mask蒙版的点，改为绿色
    return image


def restore_imgs(imgs):
    restore_imgs = []
    for img in imgs:
        img = img.cpu().numpy()  # 每个 batch 取一个就够了，没必要看那么多
        img = img.transpose(1, 2, 0)
        restored_image = np.zeros_like(img)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        # for i in range(img[0].shape[0]):
        for j in range(3):  # 对每个通道进行还原
            restored_image[:, :, j] = img[:, :, j] * std[j] + mean[j]
        # 将像素值限制在 [0, 1] 范围内
        restored_image = np.clip(restored_image, 0, 1)
        restore_imgs.append(restored_image)
    return restore_imgs


def do_inference(model, val_loader, output_dir):
    device = "cuda"
    logger = logging.getLogger('predictor.test')
    logger.info("Enter inferencing")

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    if not os.path.exists(output_dir + "vis"):
        os.mkdir(output_dir + "vis")
    if not os.path.exists(output_dir + "ni/"):
        os.mkdir(output_dir + "ni/")
    if not os.path.exists(output_dir + "th/"):
        os.mkdir(output_dir + "th/")

    model.eval()
    img_path_list = []
    for n_iter, (imgs1, imgs2, imgs3, pid, camid, trackid, imgpath) in enumerate(val_loader):
        with torch.no_grad():
            imgs1, imgs2, imgs3 = imgs1.to(device), imgs2.to(device), imgs3.to(device)

            feat1, _ = model(imgs1)
            feat2, _ = model(imgs2)
            feat3, _ = model(imgs3)

            img_path_list.extend(imgpath)
            res_imgs1 = restore_imgs(imgs1)
            res_imgs2 = restore_imgs(imgs2)
            res_imgs3 = restore_imgs(imgs3)

            mask1 = show_mask(res_imgs1, feat1.cpu())
            mask2 = show_mask(res_imgs2, feat2.cpu())
            mask3 = show_mask(res_imgs3, feat3.cpu())
            filenames = [os.path.basename(p) for p in imgpath]
            for idx, img_np in enumerate(mask1):  # img_np: np.ndarray
                img = Image.fromarray(img_np)
                img.save(output_dir + "vis/" + filenames[idx])
            for idx, img_np in enumerate(mask2):  # img_np: np.ndarray
                img = Image.fromarray(img_np)
                img.save(output_dir + "ni/" + filenames[idx])
            for idx, img_np in enumerate(mask3):  # img_np: np.ndarray
                img = Image.fromarray(img_np)
                img.save(output_dir + "th/" + filenames[idx])

            # plt.imsave(output_dir, mask1.astype(np.uint8))
            # plt.imsave(output_dir, mask2.astype(np.uint8))
            # plt.imsave(output_dir, mask3.astype(np.uint8))


from config import Config

cfg = Config()

if __name__ == '__main__':
    output_dir = "./log/predictor" + "/" + (str(datetime.now().year) + "-" + str(datetime.now().month)
                                            + "-" + str(datetime.now().day) + "-" + str(
                datetime.now().hour) + "_" + str(datetime.now().minute))
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    logger = setup_logger('{}'.format('predictor.train'), output_dir)
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

    cudnn.benchmark = True
    # This flag allows you to enable the inbuilt cudnn auto-tuner to find the best algorithm to use for your hardware.

    train_loader, val_loader, num_query, num_classes = make_dataloader(cfg)
    # model = make_model(cfg, num_class=num_classes)
    # model = UNet()
    model = ResNet50_Up(1)
    center_criterion = nn.Parameter(torch.zeros(1, num_classes))
    optimizer, optimizer_center = make_optimizer(cfg, model, center_criterion)
    scheduler = WarmupMultiStepLR(optimizer, cfg.STEPS, cfg.GAMMA,
                                  cfg.WARMUP_FACTOR,
                                  cfg.WARMUP_EPOCHS, cfg.WARMUP_METHOD)

    checkpoint = torch.load(
        'log/predictor/resnet_50_skip_up/predictor_t.pth')  # log/predictor/2025-4-25-17_26/predictor_t.pth     _rgbnt100
    model.load_state_dict(checkpoint)
    # do_inference(model, val_loader, output_dir+"/result/")
    do_train(100, model, train_loader, val_loader, optimizer, scheduler, output_dir)



