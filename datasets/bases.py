from PIL import Image, ImageFile

from torch.utils.data import Dataset
import os.path as osp

ImageFile.LOAD_TRUNCATED_IMAGES = True


def read_image(img_path):
    """Keep reading image until succeed.
    This can avoid IOError incurred by heavy IO process."""
    got_img = False
    if not osp.exists(img_path):
        raise IOError("{} does not exist".format(img_path))
    while not got_img:
        try:
            img = Image.open(img_path).convert('RGB')
            # img1 = img.crop((0, 0, 256, 128))
            # img2 = img.crop((256, 0, 512, 128))
            # img3 = img.crop((512, 0, 768, 128))
            got_img = True
        except IOError:
            print("IOError incurred when reading '{}'. Will redo. Don't worry. Just chill.".format(img_path))
            pass
    return img  # img1, img2, img3


class BaseDataset(object):
    """
    Base class of reid dataset
    """

    def get_imagedata_info(self, data):
        pids, cams, trackids = [], [], []
        for _, pid, camid, trackid in data:
            pids += [pid]
            cams += [camid]
            trackids += [trackid]
        pids = set(pids)
        cams = set(cams)
        trackids = set(trackids)
        num_pids = len(pids)
        num_cams = len(cams)
        num_imgs = len(data)
        num_trackids = len(trackids)
        return num_pids, num_imgs, num_cams, num_trackids

    def print_dataset_statistics(self):
        raise NotImplementedError


class BaseImageDataset(BaseDataset):
    """
    Base class of image reid dataset
    """

    def print_dataset_statistics(self, train, query, gallery):
        num_train_pids, num_train_imgs, num_train_cams, num_train_tracks = self.get_imagedata_info(train)
        num_query_pids, num_query_imgs, num_query_cams, num_query_tracks = self.get_imagedata_info(query)
        num_gallery_pids, num_gallery_imgs, num_gallery_cams, num_gallery_tracks = self.get_imagedata_info(gallery)

        print("Dataset statistics:")
        print("  ----------------------------------------")
        print("  subset   | # ids | # images | # cameras")
        print("  ----------------------------------------")
        print("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_cams))
        print("  query    | {:5d} | {:8d} | {:9d}".format(num_query_pids, num_query_imgs, num_query_cams))
        print("  gallery  | {:5d} | {:8d} | {:9d}".format(num_gallery_pids, num_gallery_imgs, num_gallery_cams))
        print("  ----------------------------------------")


class ImageDataset(Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, pid, camid, trackid = self.dataset[index]
        img = read_image(img_path)
        img1 = img.crop((0, 0, 256, 128))
        img2 = img.crop((256, 0, 512, 128))
        img3 = img.crop((512, 0, 768, 128))

        if self.transform is not None:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            img3 = self.transform(img3)

        return img1, img2, img3, pid, camid, trackid, img_path



class ImageDataset_2(Dataset):
    """For msvr310 and veri_mm"""

    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, pid, camid, sceneid = self.dataset[index]  # , sceneid
        img1 = read_image(img_path[0])
        img2 = read_image(img_path[1])
        img3 = read_image(img_path[2])
        # img1.show()
        if self.transform is not None:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            img3 = self.transform(img3)
        return img1, img2, img3, pid, camid, sceneid, '/'.join(img_path[0].split('/')[-2:])

class ImageDataset_mask(Dataset):
    """For msvr310 and veri_mm"""

    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, img1_mask_path, img2_mask_path, img3_mask_path = self.dataset[index]  # , sceneid
        img1 = read_image(img_path[0])
        img2 = read_image(img_path[1])
        img3 = read_image(img_path[2])
        img1_mask = read_image(img1_mask_path)
        img2_mask = read_image(img1_mask_path)
        img3_mask = read_image(img1_mask_path)
        # img1.show()
        if self.transform is not None:
            img1, img1_mask = self.transform(img1, img1_mask)
            img2, img2_mask = self.transform(img2, img2_mask)
            img3, img3_mask = self.transform(img3, img3_mask)
        return img1, img2, img3, img1_mask, img2_mask, img3_mask, '/'.join(img_path[0].split('/')[-2:])


class ImageDataset_mask_rgbnt100(Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, img_mask_path, camid, trackid = self.dataset[index]
        img = read_image(img_path)
        img1 = img.crop((0, 0, 256, 128))
        img2 = img.crop((256, 0, 512, 128))
        img3 = img.crop((512, 0, 768, 128))
        img_mask = read_image(img_mask_path)
        img1_mask = img_mask.crop((0, 0, 256, 128))
        img2_mask = img_mask.crop((256, 0, 512, 128))
        img3_mask = img_mask.crop((512, 0, 768, 128))

        if self.transform is not None:
            img1, img1_mask = self.transform(img1, img1_mask)
            img2, img2_mask = self.transform(img2, img2_mask)
            img3, img3_mask = self.transform(img3, img3_mask)

        return img1, img2, img3, img1_mask, img2_mask, img3_mask, img_path

