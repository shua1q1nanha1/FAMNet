import logging
import numpy as np
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt

from model.mask_predictor import UNet, ResNet50_Up
from utils.meter import AverageMeter
from utils.metrics import R1_mAP, R1_mAP_msvr
from loss.softmax_loss import CrossEntropyLabelSmooth
from loss.triplet_loss import TripletLoss
from visual.grad_cam_ import generate_grad_cam, visualize_grad_cam
from loss.modality_center_loss import ModalityCenterLoss
from model.gan import Discriminator
from loss.softmax_loss import negative_entropy_loss

from utils.visualize_embed import visualize_embeddings

def do_train(cfg,
             model,
             center_criterion,
             train_loader,
             val_loader,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             loss_contrast,
             num_query, num_classes, discriminator=None):
    log_period = cfg.LOG_PERIOD
    checkpoint_period = cfg.CHECKPOINT_PERIOD
    eval_period = cfg.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.MAX_EPOCHS

    logger = logging.getLogger('{}.train'.format(cfg.PROJECT_NAME))
    logger.info('start training')

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    if cfg.DATASETS_NAMES == 'msvr310':
        evaluator = R1_mAP_msvr(num_query, max_rank=50, feat_norm=cfg.FEAT_NORM)
        mask_pre_pt = './log/predictor/resnet_50_skip_up/predictor_t.pth'
    elif cfg.DATASETS_NAMES == 'WMVEID863':
        evaluator = R1_mAP(num_query, max_rank=50, feat_norm=cfg.FEAT_NORM)
        mask_pre_pt = './log/predictor/resnet_50_skip_up/predictor_t.pth'  # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    else:
        evaluator = R1_mAP(num_query, max_rank=50, feat_norm=cfg.FEAT_NORM)
        mask_pre_pt = './log/predictor/resnet_50_skip_up_rgbnt100/predictor_t.pth'
    best_mAP = best_Rank_1 = 0
    ce_loss = CrossEntropyLabelSmooth(num_classes=num_classes)

    # 判别器的优化器：
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.0001, betas=(0.5, 0.999), weight_decay=0.0005)

    # 加载mask predictor
    mask_predictor = ResNet50_Up(1)  # UNet()
    mask_predictor.to(device)
    checkpoint = torch.load(mask_pre_pt)  # log/predictor/resnet_50_skip_up/predictor_t.pth   _rgbnt100
    mask_predictor.load_state_dict(checkpoint)

    # train
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()
        scheduler.step()
        model.train()
        # 训练阶段不需要 sceneid
        for n_iter, (imgs1, imgs2, imgs3, vid, camids, sids, imgpaths) in enumerate(train_loader):
            optimizer.zero_grad()
            optimizer_center.zero_grad()
            discriminator_optimizer.zero_grad()  # 判别器优化器
            imgs1, imgs2, imgs3 = imgs1.to(device), imgs2.to(device), imgs3.to(device)
            target = vid.to(device)
            camids = camids.to(device)
            sids = sids.to(device)
            target_modality_0 = torch.zeros_like(target).to(device)
            target_modality_1 = torch.ones_like(target).to(device)
            target_modality_2 = (torch.ones_like(target)*2).to(device)

            with torch.no_grad():
                mask_predictor.eval()
                mask1, dm1 = mask_predictor(imgs1)  # 输出mask和解码器的几个特征图
                mask2, dm2 = mask_predictor(imgs2)
                mask3, dm3 = mask_predictor(imgs3)
                mask = (dm1, dm2, dm3)

            # visualize_grad_cam_(model, mask_predictor, imgs1, imgs2, imgs3, target, camids, sids, ce_loss, loss_contrast)  # ce_loss  loss_fn
            # 多了个预测置信度的 全连接层输出
            # gm_cls, cm_x_all, x1, x2, x3, fused_feature, cls_f, (cls_x1, cls_x2, cls_x3), w_3f = model(imgs1, imgs2, imgs3, mask)  #
            cm_x_all, x1, x2, x3, fused_feature, cls_f, (cls_x1, cls_x2, cls_x3), w_3f = model(imgs1, imgs2, imgs3, mask)  #
            # 三个分支的特征向量计算损失
            loss_3b = loss_fn(cls_x1, x1, target) + loss_fn(cls_x2, x2, target) + loss_fn(cls_x3, x3, target)
            # 融合后的特征向量计算损失
            loss_f = loss_fn(cls_f, fused_feature, target)
            # # 生成器的损失
            # loss_generator = negative_entropy_loss(gm_cls[0]) + negative_entropy_loss(gm_cls[1]) + negative_entropy_loss(gm_cls[2])
            # 只有对比损失
            loss_common = loss_contrast(torch.cat((cm_x_all[0], cm_x_all[1], cm_x_all[2]), dim=0), target, camids)

            # 分配权重层的预测损失  !!
            # 如果分类错误，
            probs_rgb = F.softmax(cls_x1, dim=1)  # (B, C)
            conf_rgb = probs_rgb.gather(1, target.unsqueeze(1)).squeeze(1).detach()  # shape: (B,)
            probs_nir = F.softmax(cls_x2, dim=1)  # (B, C)
            conf_nir = probs_nir.gather(1, target.unsqueeze(1)).squeeze(1).detach()  # shape: (B,)
            probs_tir = F.softmax(cls_x3, dim=1)  # (B, C)
            conf_tir = probs_tir.gather(1, target.unsqueeze(1)).squeeze(1).detach()  # shape: (B,)

            # 判断每个模态是否预测正确
            # 判断是否预测正确，如果错误则将置信度置为 0.1
            correct_rgb = probs_rgb.argmax(dim=1).eq(target).float()
            correct_nir = probs_nir.argmax(dim=1).eq(target).float()
            correct_tir = probs_tir.argmax(dim=1).eq(target).float()

            # 若正确，保留原置信度；若错误，则置为 0.1（或更小的 epsilon）
            scale = 0.3
            conf_rgb = conf_rgb * (correct_rgb + scale * (1 - correct_rgb))
            conf_nir = conf_nir * (correct_nir + scale * (1 - correct_nir))
            conf_tir = conf_tir * (correct_tir + scale * (1 - correct_tir))

            conf_sf = F.softmax(torch.stack([conf_rgb, conf_nir, conf_tir], dim=1), dim=1)
            conf_rgb, conf_nir, conf_tir = conf_sf[:, 0], conf_sf[:, 1], conf_sf[:, 2]
            loss_w3 = F.mse_loss(conf_rgb, w_3f[:, 0]) + F.mse_loss(conf_nir, w_3f[:, 1]) + F.mse_loss(conf_tir, w_3f[:, 2])

            # 总损失
            loss = loss_3b + loss_f + loss_common + loss_w3  # + 0.001*loss_generator + loss_m_c
            loss.backward()
            optimizer.step()

            # # 单独优化判别器
            # # 判别器损失
            # loss_d = ce_loss(discriminator(cm_x_all[0].detach()), target_modality_0) + ce_loss(discriminator(cm_x_all[1].detach()), target_modality_1) + ce_loss(discriminator(cm_x_all[2].detach()), target_modality_2)
            # loss_d.backward()
            # discriminator_optimizer.step()


            if 'center' in cfg.LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.CENTER_LOSS_WEIGHT)
                optimizer_center.step()

            acc = (cls_f.max(1)[1] == target).float().mean()  # !!!!!!!!!!!!!!!!!!
            loss_meter.update(loss.item(), imgs1.shape[0])
            acc_meter.update(acc, 1)

            if (n_iter + 1) % log_period == 0:
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader),
                                    loss_meter.avg, acc_meter.avg, scheduler.get_lr()[0]))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch, train_loader.batch_size / time_per_batch))

        if not os.path.exists(cfg.OUTPUT_DIR):
            os.mkdir(cfg.OUTPUT_DIR)

        torch.save(model.state_dict(), os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME + '_t.pth'))  # 只保存一个最新的模型吧
        if epoch % eval_period == 0 or epoch == 1:
            model.eval()
            # 只有测试阶段才需要用上 sceneid！！！！！！！
            for n_iter, (imgs1, imgs2, imgs3, vid, camid, trackid, _) in enumerate(val_loader):
                with torch.no_grad():
                    imgs1, imgs2, imgs3 = imgs1.to(device), imgs2.to(device), imgs3.to(device)
                    trackid = trackid.to(device)

                    mask_predictor.eval()
                    mask1, dm1 = mask_predictor(imgs1)  # 输出mask和解码器的几个特征图
                    mask2, dm2 = mask_predictor(imgs2)
                    mask3, dm3 = mask_predictor(imgs3)
                    mask = (dm1, dm2, dm3)
                    feat = model(imgs1, imgs2, imgs3, mask)
                    if cfg.DATASETS_NAMES == 'msvr310':  # or cfg.DATASETS_NAMES == 'WMVEID863':  # ????????????!!!!!
                        evaluator.update((feat, vid, camid, trackid, _))
                    else:
                        evaluator.update((feat, vid, camid))

            cmc, mAP, _, _, _, _, _ = evaluator.compute()
            if best_mAP < mAP:
                best_mAP = mAP
                torch.save(model.state_dict(), os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME + '_best.pth'))
            if best_Rank_1 < cmc[0]:
                best_Rank_1 = cmc[0]
                torch.save(model.state_dict(), os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME + '_best_rank1.pth'))
            logger.info("Validation Results - Epoch: {}".format(epoch))
            logger.info("mAP: {:.2%}".format(mAP))
            for r in [1, 5, 10]:
                logger.info("CMC curve, Rank-{:<3}:{:.2%}".format(r, cmc[r - 1]))
            logger.info('best mAP:{:.2%}, best Rank-1:{:.2%}'.format(best_mAP, best_Rank_1))


def do_inference(cfg,
                 model,
                 val_loader,
                 num_query, output_dir):
    device = "cuda"
    logger = logging.getLogger('{}.test'.format(cfg.PROJECT_NAME))
    logger.info("Enter inferencing")

    if cfg.DATASETS_NAMES == 'msvr310':
        evaluator = R1_mAP_msvr(num_query, max_rank=50, feat_norm=cfg.FEAT_NORM)
        mask_pre_pt = './log/predictor/resnet_50_skip_up/predictor_t.pth'
    elif cfg.DATASETS_NAMES == 'WMVEID863':
        evaluator = R1_mAP(num_query, max_rank=50, feat_norm=cfg.FEAT_NORM)
        mask_pre_pt = './log/predictor/resnet_50_skip_up/predictor_t.pth'  # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    else:
        evaluator = R1_mAP(num_query, max_rank=50, feat_norm=cfg.FEAT_NORM)
        mask_pre_pt = './log/predictor/resnet_50_skip_up_rgbnt100/predictor_t.pth'

    evaluator.reset()
    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    # 加载mask predictor
    mask_predictor = ResNet50_Up(1)  # UNet()
    mask_predictor.to(device)
    checkpoint = torch.load(mask_pre_pt)  # log/predictor/resnet_50_skip_up/predictor_t.pth   _rgbnt100
    mask_predictor.load_state_dict(checkpoint)
    model.eval()
    img_path_list = []
    for n_iter, (imgs1, imgs2, imgs3, pid, camid, trackid, imgpath) in enumerate(val_loader):
        with torch.no_grad():
            imgs1, imgs2, imgs3 = imgs1.to(device), imgs2.to(device), imgs3.to(device)

            mask_predictor.eval()
            mask1, dm1 = mask_predictor(imgs1)  # 输出mask和解码器的几个特征图
            mask2, dm2 = mask_predictor(imgs2)
            mask3, dm3 = mask_predictor(imgs3)
            mask = (dm1, dm2, dm3)

            if cfg.FLIP_FEATS == 'on':
                feat = torch.FloatTensor(img.size(0), 2048).zero_().cuda()
                for i in range(2):
                    if i == 1:
                        inv_idx = torch.arange(img.size(3) - 1, -1, -1).long().cuda()
                        img = img.index_select(3, inv_idx)
                    f = model(img)
                    feat = feat + f
            else:
                feat = model(imgs1, imgs2, imgs3, mask)

            # 可视化 t-SNE
            # visualize_embeddings(feat, pid)  # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

            if cfg.DATASETS_NAMES == 'msvr310':
                evaluator.update((feat, pid, camid, trackid, imgpath))
            else:
                evaluator.update((feat, pid, camid))
            # evaluator.update((feat, pid, camid))
            img_path_list.extend(imgpath)

    cmc, mAP, distmat, pids, camids, qfeats, gfeats = evaluator.compute()

    np.save(os.path.join(output_dir, cfg.DIST_MAT), distmat)
    np.save(os.path.join(output_dir, cfg.PIDS), pids)
    np.save(os.path.join(output_dir, cfg.CAMIDS), camids)
    np.save(os.path.join(output_dir, cfg.IMG_PATH), img_path_list[num_query:])
    torch.save(qfeats, os.path.join(output_dir, cfg.Q_FEATS))
    torch.save(gfeats, os.path.join(output_dir, cfg.G_FEATS))

    logger.info("Validation Results")
    logger.info("mAP: {:.2%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.2%}".format(r, cmc[r - 1]))

def visualize_grad_cam_(model, mask_predictor, imgs1, imgs2, imgs3, target, camids, sids, loss_fn, loss_contrast):
    # gd_cam = generate_grad_cam(model, (imgs1, imgs2, imgs3), ('common_feature_extractor', 'tir_special.layer4', 'tir_special.large_kernel_attention'), target, camids, sids, loss_fn, loss_contrast)  # rgb_backbone.base.layer4
    # gd_cam_2 = generate_grad_cam(model, (imgs1, imgs2, imgs3), ('common_feature_extractor', 'nir_special.layer4', 'nir_special.large_kernel_attention'), target, camids, sids, loss_fn, loss_contrast)
    # gd_cam_3 = generate_grad_cam(model, (imgs1, imgs2, imgs3), ('common_feature_extractor', 'rgb_special.layer4', 'rgb_special.large_kernel_attention'), target, camids, sids, loss_fn, loss_contrast)
    # gd_cam = generate_grad_cam(model, (imgs1, imgs2, imgs3), 'common_feature_extractor', target, camids, sids, loss_fn, loss_contrast, mask_predictor=mask_predictor)  # rgb_backbone.base.layer4
    # gd_cam_2 = generate_grad_cam(model, (imgs1, imgs2, imgs3), ('rgb_backbone.layer1', 'nir_backbone.layer1', 'tir_backbone.layer1'), target, camids, sids, loss_fn, loss_contrast, mask_predictor=mask_predictor)
    # gd_cam_3 = generate_grad_cam(model, (imgs1, imgs2, imgs3), ('rgb_backbone.cross_attention_2', 'nir_backbone.cross_attention_2', 'tir_backbone.cross_attention_2'), target, camids, sids, loss_fn, loss_contrast, mask_predictor=mask_predictor)
    gd_cam = generate_grad_cam(model, (imgs1, imgs2, imgs3), ('rgb_special.layer4', 'nir_special.layer4', 'tir_special.layer4'), target, camids, sids, loss_fn, loss_contrast, mask_predictor=mask_predictor)  # rgb_backbone.base.layer4
    # if isinstance(gd_cam, tuple):
    #     visualize_grad_cam(gd_cam[0], imgs1)
    #     visualize_grad_cam(gd_cam[1], imgs1)
    #     visualize_grad_cam(gd_cam[2], imgs1)
    # else:
    visualize_grad_cam(gd_cam, (imgs1, imgs2, imgs3), no_tir=(True, True, False))
    # visualize_grad_cam(gd_cam_2, (imgs1, imgs2, imgs3), no_tir=(True, True, False))
    # visualize_grad_cam(gd_cam_3, (imgs1, imgs2, imgs3), no_tir=(True, True, False))
