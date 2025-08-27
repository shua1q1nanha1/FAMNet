from torch.utils.data.sampler import Sampler
from collections import defaultdict
import copy
import random
import numpy as np


class RandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list)  # dict with list value
        # {783: [0, 5, 116, 876, 1554, 2041],...,}
        for index, (_, pid, _, _) in enumerate(self.data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]  # pid 类的样本数
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances  # 舍弃多余的，看有参与训练的样本有多少，如果不足num_instance 也是算一个

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        # 确定一个id 内，哪些样本被选取
        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances,
                                        replace=True)  # 对于样本数量不足的，随机重复选取num_instances个idxs
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)  # 添加到dict中
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        # 确定一个batch 里 有哪些id被选中
        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)  # 每个batch 随机选取id
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length

    '''
    按view来采样，每个id采样几个不同view？
    采样一个，然后其他不同的当正样本？？？  严格来说，一个标签下的各个样本都算是不同view 的
    '''


class RandomIdentitySampler_view(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances from different views (cameras),
    therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(lambda: defaultdict(list))  # {pid: {camid: [idx1, idx2, ...]}}

        for index, (_, pid, cam_id, view_id) in enumerate(self.data_source):
            self.index_dic[pid][view_id].append(index)
        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            camid_dict = self.index_dic[pid]
            num = sum(len(idxs) for idxs in camid_dict.values())
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        # 确定一个id 内，哪些样本被选取
        for pid in self.pids:
            viewid_dict = copy.deepcopy(self.index_dic[pid])  # pid 标签下有多少 view
            all_idxs = []
            for viewid, idxs in viewid_dict.items():  # 遍历每个view_id，每个view选取num_instance个样本
                if len(idxs) < self.num_instances:
                    idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
                all_idxs.extend(idxs)  # append？？
            random.shuffle(all_idxs)
            batch_idxs = []
            for idx in all_idxs:  # 遍历 view_id
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        # 确定一个batch 里 有哪些id被选中
        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length
