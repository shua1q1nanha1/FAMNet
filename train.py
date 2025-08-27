import os
from datetime import datetime

import torch
from torch.backends import cudnn

from config import Config
from loss.contrastive_loss import MultiModalContrastiveLoss, MultiModalContrastiveLoss_2
from model.gan import Discriminator
from utils.logger import setup_logger
from datasets import make_dataloader
from model import make_model
from solver import make_optimizer, WarmupMultiStepLR
from loss import make_loss
from processor import do_train

if __name__ == '__main__':
    cfg = Config()
    output_dir = cfg.LOG_DIR + "/" + (str(datetime.now().year) + "-" + str(datetime.now().month)
                                      + "-" + str(datetime.now().day) + "-" + str(datetime.now().hour) + "_" + str(
                datetime.now().minute))
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    cfg.OUTPUT_DIR = output_dir
    logger = setup_logger('{}'.format(cfg.PROJECT_NAME), output_dir)
    logger.info("Running with config:\n{}".format(cfg.CFG_NAME))
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.DEVICE_ID

    cudnn.benchmark = True
    # This flag allows you to enable the inbuilt cudnn auto-tuner to find the best algorithm to use for your hardware.

    train_loader, val_loader, num_query, num_classes = make_dataloader(cfg)
    # model = make_model(cfg, num_class=num_classes)
    discriminator = Discriminator(2048)
    model = make_model(cfg, num_class=num_classes)  # , discriminator=discriminator)

    loss_func, center_criterion = make_loss(cfg, num_classes=num_classes)
    # loss_contrast = ContrastiveLoss()
    loss_contrast = MultiModalContrastiveLoss()  # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    # loss_contrast = MultiModalContrastiveLoss_2()
    optimizer, optimizer_center = make_optimizer(cfg, model, center_criterion)
    if cfg.PRETRAIN_CHOICE == 'self':
        start_epoch = 100
        checkpoint = torch.load(cfg.PRETRAIN_PATH)
        model.load_state_dict(checkpoint)
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to('cuda')  # 将张量移到相同的设备
        scheduler = WarmupMultiStepLR(optimizer, cfg.STEPS, cfg.GAMMA, cfg.WARMUP_FACTOR,
                                      cfg.WARMUP_EPOCHS, cfg.WARMUP_METHOD)  # , start_epoch)
    elif cfg.PRETRAIN_CHOICE == 'imagenet':
        scheduler = WarmupMultiStepLR(optimizer, cfg.STEPS, cfg.GAMMA, cfg.WARMUP_FACTOR,
                                      cfg.WARMUP_EPOCHS, cfg.WARMUP_METHOD)
    do_train(
        cfg,
        model,
        center_criterion,
        train_loader,
        val_loader,
        optimizer,
        optimizer_center,
        scheduler,  # modify for using self trained model
        loss_func,
        loss_contrast,
        num_query, num_classes, discriminator
    )
