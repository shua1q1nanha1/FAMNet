import logging
import numpy as np
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.meter import AverageMeter
from utils.metrics import R1_mAP, R1_mAP_msvr
from loss.softmax_loss import CrossEntropyLabelSmooth
from loss.triplet_loss import TripletLoss
from utils.visualize_embed import visualize_embeddings
from visual.grad_cam_ import generate_grad_cam, visualize_grad_cam
from loss.modality_center_loss import ModalityCenterLoss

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
             num_query, num_classes):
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
    else:
        evaluator = R1_mAP(num_query, max_rank=50, feat_norm=cfg.FEAT_NORM)
    best_mAP = best_Rank_1 = 0
    ce_loss = CrossEntropyLabelSmooth(num_classes=num_classes)
    tri_loss = TripletLoss(cfg.MARGIN, cfg.HARD_FACTOR)
    m_center_loss = ModalityCenterLoss(0.3)  # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!调整margin!!!!!!!!!!!!!!!!!!!!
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
            # optimizer_center.zero_grad()
            imgs1, imgs2, imgs3 = imgs1.to(device), imgs2.to(device), imgs3.to(device)
            target = vid.to(device)
            camids = camids.to(device)
            visualize_grad_cam_(model, imgs1, imgs2, imgs3, target, camids, sids, ce_loss, loss_contrast)  # ce_loss  loss_fn
            # cls_x1, x1, cls_x2, x2, cls_x3, x3, fused_feature, cls_f = model(imgs1, imgs2, imgs3)
            # cm_x1, cm_x2, cm_x3, x1, x2, x3, fused_feature, cls_f, (cls_x1, cls_x2, cls_x3) = model(imgs1, imgs2, imgs3, epoch)  # 穿个epoch限制AAW的 FC 层
            cm_x_all, x1, x2, x3, (cls_x1, cls_x2, cls_x3), fused_feature, cls_f = model(imgs1, imgs2, imgs3)  # ！！！！！！！！！！！！！
            loss_3b = loss_fn(cls_x1, x1, target) + loss_fn(cls_x2, x2, target) + loss_fn(cls_x3, x3, target)  # 三个分支的特征向量计算损失
            # 融合后的特征向量计算损失
            loss_f = loss_fn(cls_f, fused_feature, target)
            # 计算模态中心损失
            # loss_modality_center = m_center_loss((x1, x2, x3), target)
            # 计算对比损失   训练公共特征提取模块
            contras_loss = loss_contrast(torch.cat((cm_x_all[0], cm_x_all[1], cm_x_all[2]), dim=0), target, camids)  # 考虑同一样本同一camid的不同模态为正样本，其他的都判为负样本

            loss = loss_3b + loss_f + contras_loss
            # loss = loss_3b + loss_modality_center + loss_f
            loss.backward()
            optimizer.step()
            if 'center' in cfg.LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.CENTER_LOSS_WEIGHT)
                optimizer_center.step()

            acc = (cls_x1.max(1)[1] == target).float().mean()  # cls_f !!!!!!!!!!!!!!!!!!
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

        # if epoch % checkpoint_period == 0:
        #     torch.save(model.state_dict(), os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME + '_{}.pth'.format(epoch)))  # 只保存一个最新的模型吧

        torch.save(model.state_dict(), os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME + '_t.pth'))  # 只保存一个最新的模型吧
        if epoch % eval_period == 0: # or epoch == 1:
            model.eval()
            # 只有测试阶段才需要用上 sceneid！！！！！！！
            for n_iter, (imgs1, imgs2, imgs3, vid, camid, trackid, _) in enumerate(val_loader):
                with torch.no_grad():
                    imgs1, imgs2, imgs3 = imgs1.to(device), imgs2.to(device), imgs3.to(device)
                    feat = model(imgs1, imgs2, imgs3)
                    if cfg.DATASETS_NAMES == 'msvr310':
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
    else:
        evaluator = R1_mAP(num_query, max_rank=50, feat_norm=cfg.FEAT_NORM, method=cfg.TEST_METHOD, reranking=cfg.RERANKING)

    evaluator.reset()
    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()
    img_path_list = []
    for n_iter, (imgs1, imgs2, imgs3, pid, camid, trackid, imgpath) in enumerate(val_loader):
        with torch.no_grad():
            imgs1, imgs2, imgs3 = imgs1.to(device), imgs2.to(device), imgs3.to(device)

            if cfg.FLIP_FEATS == 'on':
                feat = torch.FloatTensor(img.size(0), 2048).zero_().cuda()
                for i in range(2):
                    if i == 1:
                        inv_idx = torch.arange(img.size(3) - 1, -1, -1).long().cuda()
                        img = img.index_select(3, inv_idx)
                    f = model(img)
                    feat = feat + f
            else:
                feat = model(imgs1, imgs2, imgs3)

            # 可视化 t-SNE
            visualize_embeddings(feat, pid)
            if cfg.DATASETS_NAMES == 'msvr310':
                evaluator.update((feat, pid, camid, trackid, imgpath))
            else:
                evaluator.update((feat, pid, camid))
            # evaluator.update((feat, pid, camid))
            img_path_list.extend(imgpath)

    cmc, mAP, distmat, pids, camids, qfeats, gfeats = evaluator.compute()

    np.save(os.path.join(output_dir, cfg.DIST_MAT) , distmat)
    np.save(os.path.join(output_dir, cfg.PIDS), pids)
    np.save(os.path.join(output_dir, cfg.CAMIDS), camids)
    np.save(os.path.join(output_dir, cfg.IMG_PATH), img_path_list[num_query:])
    torch.save(qfeats, os.path.join(output_dir, cfg.Q_FEATS))
    torch.save(gfeats, os.path.join(output_dir, cfg.G_FEATS))

    logger.info("Validation Results")
    logger.info("mAP: {:.2%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.2%}".format(r, cmc[r - 1]))

def visualize_grad_cam_(model, imgs1, imgs2, imgs3, target, camids, sids, loss_fn, loss_contrast):
    gd_cam = generate_grad_cam(model, (imgs1, imgs2, imgs3), ('rgb_backbone.base.layer4', 'nir_backbone.base.layer4', 'tir_backbone.base.layer4'), target, camids, sids, loss_fn, loss_contrast)  # rgb_backbone.base.layer4
    # gd_cam = generate_grad_cam(model, (imgs1, imgs2, imgs3), 'common_feature_extractor', target, camids, loss_contrast)  # rgb_backbone.base.layer4
    # if isinstance(gd_cam, tuple):
    #     visualize_grad_cam(gd_cam[0], imgs1)
    #     visualize_grad_cam(gd_cam[1], imgs1)
    #     visualize_grad_cam(gd_cam[2], imgs1)
    # else:
    visualize_grad_cam(gd_cam, (imgs1, imgs2, imgs3), no_tir=[True, True, False])