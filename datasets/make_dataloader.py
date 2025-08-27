from PIL import Image
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .Market1501 import Market1501
from .WMVEID863 import WMVEID863
from .veri import VeRi
from .RGBNT100 import RGBNT100
from .RGBN300 import RGBN300
from .msvr310 import MSVR310
from .RGBNT201 import RGBNT201
from .bases import ImageDataset, ImageDataset_2
from .preprocessing import RandomErasing
from .sampler import RandomIdentitySampler


__factory = {
    'RGBNT201': RGBNT201,
    'RGBNT100': RGBNT100,
    'MSVR310': MSVR310,
    'RGBNT300': RGBN300,
}
def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    msvr 有sceneid， rgbn 用 trackid随便弄一下，后面不管   训练阶段不需要 sceneid
    """
    imgs1, imgs2, imgs3, pids, camids, trackid, imgpaths, = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    trackid = torch.LongTensor(trackid)
    return torch.stack(imgs1, dim=0), torch.stack(imgs2, dim=0), torch.stack(imgs3, dim=0), pids, camids, trackid, imgpaths  # path用来跟踪灰度图


def val_collate_fn(batch):
    imgs1, imgs2, imgs3, pids, camids, trackid, img_paths = zip(*batch)
    trackid = torch.LongTensor(trackid)
    return torch.stack(imgs1, dim=0), torch.stack(imgs2, dim=0), torch.stack(imgs3, dim=0), pids, camids, trackid, img_paths


def make_dataloader(cfg):
    train_transforms = T.Compose([
        T.Resize(cfg.INPUT_SIZE),
        T.RandomHorizontalFlip(p=0.5),
        T.Pad(10),
        T.RandomCrop(cfg.INPUT_SIZE),
        T.ToTensor(),
        T.Normalize(mean=cfg.PIXEL_MEAN, std=cfg.PIXEL_STD),
        RandomErasing(probability=0.5, mean=cfg.PIXEL_MEAN)  # (0.4914, 0.4822, 0.4465)
    ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT_SIZE),
        T.ToTensor(),
        T.Normalize(mean=cfg.PIXEL_MEAN, std=cfg.PIXEL_STD),
    ])

    num_workers = cfg.DATALOADER_NUM_WORKERS
    # dataset = Market1501(data_dir=cfg.DATA_DIR, verbose=True)
    # dataset = VeRi(root=cfg.DATA_DIR, verbose=True)
    if cfg.DATASETS_NAMES == "RGBN300":
        dataset = RGBN300(root=cfg.DATA_DIR, verbose=True)
    elif cfg.DATASETS_NAMES == "RGBNT100":
        dataset = RGBNT100(root=cfg.DATA_DIR, verbose=True)
    elif cfg.DATASETS_NAMES == "msvr310":
        dataset = MSVR310(root=cfg.DATA_DIR, verbose=True)
    elif cfg.DATASETS_NAMES == "RGBNT201":
        dataset = RGBNT201(root=cfg.DATA_DIR, verbose=True)
    elif cfg.DATASETS_NAMES == "WMVEID863":
        dataset = WMVEID863(root=cfg.DATA_DIR, print_info=True)

    if cfg.DATASETS_NAMES == "msvr310" or cfg.DATASETS_NAMES == "RGBNT201" or cfg.DATASETS_NAMES == "WMVEID863":
        train_set = ImageDataset_2(dataset.train, train_transforms)
        val_set = ImageDataset_2(dataset.query + dataset.gallery, val_transforms)
    else:
        train_set = ImageDataset(dataset.train, train_transforms)
        val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)

    num_classes = dataset.num_train_pids

    if cfg.SAMPLER == 'triplet':
        print('using triplet sampler')
        train_loader = DataLoader(train_set,
                                  batch_size=cfg.BATCH_SIZE,
                                  num_workers=num_workers,
                                  sampler=RandomIdentitySampler(dataset.train, cfg.BATCH_SIZE, cfg.NUM_IMG_PER_ID),
                                  collate_fn=train_collate_fn  # customized batch sampler
                                  )
    elif cfg.SAMPLER == 'softmax':
        print('using softmax sampler')
        train_loader = DataLoader(train_set,
                                  batch_size=cfg.BATCH_SIZE,
                                  shuffle=True,
                                  num_workers=num_workers,
                                  sampler=None,
                                  collate_fn=train_collate_fn,  # customized batch sampler
                                  drop_last=True
                                  )
    else:
        print('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))

    val_loader = DataLoader(val_set,
                            batch_size=cfg.TEST_IMS_PER_BATCH,
                            shuffle=False, num_workers=num_workers,
                            collate_fn=val_collate_fn
                            )
    return train_loader, val_loader, len(dataset.query), num_classes
