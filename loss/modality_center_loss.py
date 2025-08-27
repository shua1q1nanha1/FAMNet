import torch
import torch.nn as nn
import torch.nn.functional as F

class ModalityCenterLoss(nn.Module):
    def __init__(self, margin=0.1):
        super(ModalityCenterLoss, self).__init__()
        self.margin = margin


    def forward(self, f_list, label):  # CdC-M loss
        uni_label_num = len(label.unique())  # .unique()  除去重复的类别   有多少类别
        chunk_f_list = [f.chunk(uni_label_num, 0) for f in f_list]  # 按类别划分不同模态的特征？？  3,8
        l = len(f_list)

        # pdb.set_trace()
        dist = 0
        dist_func = nn.MSELoss(reduction='sum')  # 均方差损失
        # 余弦距离  torch.matmul(features, features.T)
        center_list = []
        for l_idx in range(uni_label_num):  # 遍历每个类别
            center_list = []
            # print(l_idx)
            for f in chunk_f_list:  # 遍历每个模态的类别组特征
                center_list.append(torch.mean(f[l_idx], 0))  # 计算l_idx 类别，f 模态的均值  作为模态中心
            for i in range(l):
                for j in range(i + 1, l):
                    # dist += max(0, dist_func(center_list[i], center_list[j]) - self.margin)  # 计算l_idx类别中，不同模态之间均方差至少要小于margin
                    # dist += max(0, (1+F.cosine_similarity(center_list[i], center_list[j], dim=-1)) - self.margin)  # 计算l_idx类别中，不同模态之间均方差至少要小于margin
                    # 1+F.cosine_similarity(center_list[i]   余弦相似度的话是越相似，值就是1，越不相似，就是0， 1+F.cosine_similarity(center_list[i] 岂不是让越来越不相似？？
                    dist += max(0, (1-F.cosine_similarity(center_list[i], center_list[j], dim=-1)) - self.margin)  # 计算l_idx类别中，不同模态之间均方差至少要小于margin

        return 2 * dist / ((l * (l - 1)) * uni_label_num)
