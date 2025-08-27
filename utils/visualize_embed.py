import re

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

from utils.metrics import eval_func_msrv


def visualize_embeddings(features, labels, title="Embedding Visualization"):

    # 1. 假设 features 是一个 (N, D) 的 tensor，N 是样本数，D 是特征维度
    #    labels 是 (N,) 的 tensor，代表每个样本的类别或模态
    #    如果有模态信息，也可以用不同 marker 或颜色区分
    features = features.cpu().detach().numpy()  # 转为 NumPy 格式用于 sklearn
    # labels = labels.cpu().numpy()               # 标签也转为 NumPy
    labels = np.array(labels)
    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)  # 映射成 0 ~ n-1

    # 2. 对特征进行标准化（t-SNE 对数据范围较敏感）
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # 3. 初始化 t-SNE，并降维到 2 维
    tsne = TSNE(n_components=2, perplexity=5, n_iter=1000, init='pca', random_state=42)
    features_tsne = tsne.fit_transform(features_scaled)  # 得到 (N, 2) 的二维坐标

    # 4. 可视化
    plt.figure(figsize=(10, 8))

    # 设置不同颜色的标签，用于可视化（按类或模态）
    num_classes = len(np.unique(labels))
    colors = plt.cm.get_cmap("tab10", 10)

    for i in range(10):
        idx = labels_encoded == i  # 选择标签为 i 的样本
        plt.scatter(features_tsne[idx, 0], features_tsne[idx, 1], s=30, alpha=0.9,
                    color=colors(i))  # , label=f'Class {i}')

    # plt.legend()
    plt.title('t-SNE Visualization of Extracted Features')
    # plt.xlabel('Dim 1')
    # plt.ylabel('Dim 2')
    # plt.grid(True)
    # plt.tight_layout()
    plt.show()


def plot_multi_cmc(cmc_lists, labels, title='CMC Curve Comparison'):
    """
    绘制多条 CMC 曲线并列对比。

    参数
    ----
    cmc_lists : list of list of float
        每个子列表为一条 CMC 曲线的数据，长度相同。
    labels : list of str
        每条曲线对应的标签，用于图例显示。
    title : str
        图表标题。
    """
    ranks = list(range(1, len(cmc_lists[0]) + 1))
    plt.figure(figsize=(6, 4))
    for cmc, label in zip(cmc_lists, labels):
        plt.plot(ranks, cmc, marker='o', linestyle='-', label=label)
    plt.xticks(ranks)
    plt.xlabel('Rank-k')
    plt.ylabel('Recognition Rate')
    plt.title(title)
    plt.ylim(0, 1.0)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()



