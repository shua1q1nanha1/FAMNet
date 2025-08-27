from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    def __init__(self, device):
        super(SupConLoss, self).__init__()
        self.device = device
        self.temperature = 1.0
        self.loss = nn.CrossEntropyLoss()

    def forward(self, feat, targets):
        batch_size = feat.shape[0]
        # 生成掩码矩阵，表示哪些文本标签和图像标签是相匹配的
        # 但实际上传进来的两个label都是车辆的label, 对于掩码矩阵,只有对角线是1 其他都是0,
        mask = torch.eq(targets.unsqueeze(1).expand(batch_size, batch_size), \
                        targets.unsqueeze(0).expand(batch_size, batch_size)).float().to("cuda")

        logits = torch.div(torch.matmul(feat, feat.T), self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()
        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(
            exp_logits.sum(1, keepdim=True))  # log (e^logits / exp_logits.sum) = logits - log exp_logtis.sum
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = - mean_log_prob_pos.mean()
        return loss
        # return self.loss(logits, targets)

    # 传入一个batch 的图像特征，然后从中选取相同 id 但view不同的 作为正样本， 一定要view不同吗，相同view的不也可以做正样本吗???
    # def forward(self, projections, targets):
    #     """
    #     :param projections: torch.Tensor, shape [batch_size, projection_dim]
    #     :param targets: torch.Tensor, shape [batch_size]
    #     :return: torch.Tensor, scalar
    #
    #     https://arxiv.org/pdf/2004.11362
    #     """
    #     device = torch.device("cuda") if projections.is_cuda else torch.device("cpu")
    #
    #     dot_product_tempered = torch.mm(projections, projections.T) / self.temperature
    #     # Minus max for numerical stability with exponential. Same done in cross entropy. Epsilon added to avoid log(0)
    #     exp_dot_tempered = (
    #             torch.exp(dot_product_tempered - torch.max(dot_product_tempered, dim=1, keepdim=True)[0]) + 1e-5
    #     )  # ????????
    #     # exp_dot_tempered = torch.exp(dot_product_tempered)
    #     mask_similar_class = (targets.unsqueeze(1).repeat(1, targets.shape[0]) == targets).to(device)  # 找到id相同的类
    #     mask_anchor_out = (1 - torch.eye(exp_dot_tempered.shape[0])).to(device)  # 除去本身  eye: 单位矩阵
    #     mask_combined = mask_similar_class * mask_anchor_out
    #     cardinality_per_samples = torch.sum(mask_combined, dim=1)
    #
    #     log_prob = -torch.log(exp_dot_tempered / (torch.sum(exp_dot_tempered * mask_anchor_out, dim=1, keepdim=True)))
    #     supervised_contrastive_loss_per_sample = torch.sum(log_prob * mask_combined, dim=1) / cardinality_per_samples  # 论文中说在取对数之前取平均 效果更好
    #     supervised_contrastive_loss = torch.mean(supervised_contrastive_loss_per_sample)
    #
    #     return supervised_contrastive_loss


# 对比损失
class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=1.0):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, z1, z2, z3):
        """
        参数:
        z1: Tensor, 模态 1 的特征表示 (batch_size, feature_dim)
        z2: Tensor, 模态 2 的特征表示 (batch_size, feature_dim)
        z3: Tensor, 模态 3 的特征表示 (batch_size, feature_dim)

        输出:
        loss: 对比学习损失标量
        """
        batch_size = z1.shape[0]
        # 归一化特征向量
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        z3 = F.normalize(z3, dim=1)

        # 计算所有模态之间的相似度矩阵
        sim_12 = torch.matmul(z1, z2.T)  # RGB 和 红外 (batch_size, batch_size)
        sim_13 = torch.matmul(z1, z3.T)  # RGB 和 深度 (batch_size, batch_size)
        sim_23 = torch.matmul(z2, z3.T)  # 红外 和 深度 (batch_size, batch_size)

        # 构建正样本对标签
        positive_mask = torch.eye(batch_size, device=z1.device)  # 对角线为正样本
        negative_mask = 1 - positive_mask  # 非对角线为负样本

        # 计算正样本对的相似度
        pos_sim_12 = (sim_12 * positive_mask).sum(dim=1)  # RGB-红外正样本对
        pos_sim_13 = (sim_13 * positive_mask).sum(dim=1)  # RGB-深度正样本对
        pos_sim_23 = (sim_23 * positive_mask).sum(dim=1)  # 红外-深度正样本对

        # 计算负样本相似度的分母项
        exp_sim_12 = torch.exp(sim_12 / self.temperature)  # RGB-红外的 e^(sim / T)
        exp_sim_13 = torch.exp(sim_13 / self.temperature)  # RGB-深度的 e^(sim / T)
        exp_sim_23 = torch.exp(sim_23 / self.temperature)  # 红外-深度的 e^(sim / T)

        denom_12 = exp_sim_12.sum(dim=1)  # 分母: RGB 和红外的所有相似度
        denom_13 = exp_sim_13.sum(dim=1)  # 分母: RGB 和深度的所有相似度
        denom_23 = exp_sim_23.sum(dim=1)  # 分母: 红外 和深度的所有相似度

        # 计算对比损失
        loss_12 = -torch.log(pos_sim_12 / denom_12)  # RGB 和 红外的对比损失
        loss_13 = -torch.log(pos_sim_13 / denom_13)  # RGB 和 深度的对比损失
        loss_23 = -torch.log(pos_sim_23 / denom_23)  # 红外 和 深度的对比损失

        # 总损失：所有模态的损失平均
        loss = (loss_12 + loss_13 + loss_23) / 3
        return loss.mean()

'''
    修改对比损失
    将camid考虑进来，因为同一视角下的图像非常相似，
    所以把相同视角的都看作正样本，
    不同id和不同camid的都是负样本
    这样的话，传的参数就要包括 target和 cam_id 了
    能不能获取到？
'''


class MultiModalContrastiveLoss(nn.Module):
    def __init__(self, temperature=1.0):  # 1.0
        super(MultiModalContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, targets, camids, miss_m = False):
        """
        计算基于标签和摄像头 ID 的多模态对比损失。

        Args:
            features: Tensor, 样本特征向量，形状为 [batch_size*3, feature_dim]，3 表示 3 个模态。
            targets: Tensor, 样本标签，形状为 [batch_size]。
            camids: Tensor, 摄像头 ID，形状为 [batch_size]。
            temperature: float, 温度参数，用于调整相似性分布。

        Returns:
            loss: 对比损失的标量。
        """
        # batch_size, num_modalities, feature_dim = features.shape
        features = F.normalize(features, dim=-1)  # 对每个模态的特征向量进行归一化????????一起归一化还是每个向量的归一化

        # 展平模态维度以便于相似性计算
        # features = features.view(-1, feature_dim)  # [batch_size * num_modalities, feature_dim]
        # 生成标签对：每个样本的模态有相同的标签和 camid
        # targets_repeat = targets.repeat_interleave(num_modalities)  # [batch_size * num_modalities]
        if miss_m:
            targets_repeat = torch.cat([targets, targets], dim=0)
            camids_repeat = torch.cat([camids, camids], dim=0)
        else:
            targets_repeat = torch.cat([targets, targets, targets], dim=0)
            camids_repeat = torch.cat([camids, camids, camids], dim=0)
        # camids_repeat = camids.repeat_interleave(num_modalities)  # [batch_size * num_modalities]

        # 计算余弦相似度
        sim_matrix = torch.matmul(features, features.T)  # [batch_size * num_modalities, batch_size * num_modalities]
        sim_matrix = sim_matrix / self.temperature  # 调整相似性分布

        # 构建正负样本掩码
        target_mask = targets_repeat.unsqueeze(1) == targets_repeat.unsqueeze(0)
        camid_mask = camids_repeat.unsqueeze(1) == camids_repeat.unsqueeze(0)
        positive_mask = target_mask & camid_mask  # 正样本条件：标签相同且 camid 相同
        negative_mask = ~positive_mask  # 负样本为其补集

        # 排除自身对比
        identity_mask = torch.eye(sim_matrix.shape[0], dtype=torch.bool, device=sim_matrix.device)
        positive_mask = positive_mask & ~identity_mask

        # 计算对比损失
        exp_sim = torch.exp(sim_matrix)  # 计算相似性指数
        positive_sum = torch.sum(exp_sim * positive_mask, dim=1)  # 正样本相似性和
        denominator = torch.sum(exp_sim * negative_mask, dim=1) + positive_sum  # 全部相似性和（除自身）

        loss = -torch.log(positive_sum / denominator)  # 对比损失
        loss = loss.mean()  # 平均损失
        return loss


'''
    不考虑camid, 只要相同id的都是正样本
    那就相当于直接提取车辆的所有模态的特征了，和模态公共特征没有关系
'''

class MultiModalContrastiveLoss_2(nn.Module):
    def __init__(self, temperature=1.0):  # 1.0
        super(MultiModalContrastiveLoss_2, self).__init__()
        self.temperature = temperature

    def forward(self, features, targets, camids):
        """
        计算基于标签和摄像头 ID 的多模态对比损失。

        Args:
            features: Tensor, 样本特征向量，形状为 [batch_size*3, feature_dim]，3 表示 3 个模态。
            targets: Tensor, 样本标签，形状为 [batch_size]。
            camids: Tensor, 摄像头 ID，形状为 [batch_size]。
            temperature: float, 温度参数，用于调整相似性分布。

        Returns:
            loss: 对比损失的标量。
        """
        # batch_size, num_modalities, feature_dim = features.shape
        features = F.normalize(features, dim=-1)  # 对每个模态的特征向量进行归一化????????一起归一化还是每个向量的归一化

        # 展平模态维度以便于相似性计算
        # features = features.view(-1, feature_dim)  # [batch_size * num_modalities, feature_dim]
        # 生成标签对：每个样本的模态有相同的标签和 camid
        # targets_repeat = targets.repeat_interleave(num_modalities)  # [batch_size * num_modalities]
        targets_repeat = torch.cat([targets, targets, targets], dim=0)
        # camids_repeat = camids.repeat_interleave(num_modalities)  # [batch_size * num_modalities]
        # camids_repeat = torch.cat([camids, camids, camids], dim=0)

        # 计算余弦相似度
        sim_matrix = torch.matmul(features, features.T)  # [batch_size * num_modalities, batch_size * num_modalities]
        sim_matrix = sim_matrix / self.temperature  # 调整相似性分布

        # 构建正负样本掩码
        target_mask = targets_repeat.unsqueeze(1) == targets_repeat.unsqueeze(0)
        # camid_mask = camids_repeat.unsqueeze(1) == camids_repeat.unsqueeze(0)
        positive_mask = target_mask  # 正样本条件：标签相同
        negative_mask = ~positive_mask  # 负样本为其补集

        # 排除自身对比
        identity_mask = torch.eye(sim_matrix.shape[0], dtype=torch.bool, device=sim_matrix.device)
        positive_mask = positive_mask & ~identity_mask

        # 计算对比损失
        exp_sim = torch.exp(sim_matrix)  # 计算相似性指数
        positive_sum = torch.sum(exp_sim * positive_mask, dim=1)  # 正样本相似性和
        denominator = torch.sum(exp_sim * negative_mask, dim=1) + positive_sum  # 全部相似性和（除自身）

        loss = -torch.log(positive_sum / denominator)  # 对比损失
        loss = loss.mean()  # 平均损失
        return loss




