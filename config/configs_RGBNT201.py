from .default import DefaultConfig


# class Config(DefaultConfig):
#     """
#     mAP 85.8, Rank1 94.1, @epoch 175
#     """
#     def __init__(self):
#         super(Config, self).__init__()
#         self.CFG_NAME = 'baseline'
#         self.DATA_DIR = '/nfs/public/datasets/person_reid/Market-1501-v15.09.15'
#         self.PRETRAIN_CHOICE = 'imagenet'
#         self.PRETRAIN_PATH = '/nfs/public/pretrained_models/resnet50-19c8e357.pth'
#
#         self.LOSS_TYPE = 'triplet+softmax+center'
#         self.TEST_WEIGHT = './output/resnet50_175.pth'
#         self.FLIP_FEATS = 'on'


class Config(DefaultConfig):
    """
    RGBNT201

    """

    def __init__(self):
        super(Config, self).__init__()
        self.CFG_NAME = 'mm_RGBNT201'
        self.DATASETS_NAMES = 'RGBNT201'
        self.DATA_DIR = '../datasets/RGBNT201'
        self.OUTPUT_DIR = "./output"  # saved model directory
        self.DEVICE_ID = "2"  # GPU IDs, i.e. "0,1,2" for multiple GPUs
        self.INPUT_SIZE = [256, 128]  # HxW

        self.LOG_DIR = "./log/rgbnt201"  # log directory
        self.LOG_PERIOD = 50  # iteration of displaying training log
        self.CHECKPOINT_PERIOD = 5  # saving model period
        self.EVAL_PERIOD = 5  # validation period
        self.MAX_EPOCHS = 120  # max training epochs

        self.MODEL_NAME = "resnet50"  # backbone name, option: 'resnet50',  resnet101
        self.LAST_STRIDE = 1  # the stride of the last layer of resnet50
        self.PRETRAIN_CHOICE = 'imagenet'
        self.PRETRAIN_PATH = '../models/resnet50-19c8e357.pth'

        self.BATCH_SIZE = 18  # 64  # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        self.NUM_IMG_PER_ID = 6  # 4 N, number of images of per person

        self.LOSS_TYPE = 'triplet+softmax'  # supcontrastive  triplet+softmax+centersupcontrastive+softmax
        self.TEST_WEIGHT = './log/2024-12-16-20_58/resnet50_t.pth'
        self.FLIP_FEATS = 'off'
        self.HARD_FACTOR = 0.2
        self.RERANKING = False  # True

        self.MARGIN = 0.3  # triplet loss margin

        self.OPTIMIZER = 'Adam'  # optimizer
        self.BASE_LR = 0.00035  # base learning rate  3.5e-4  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

        self.STEPS = [20, 30, 50]
        self.GAMMA = 0.1  # decay factor of learning rate
        self.WARMUP_FACTOR = 0.01
        self.WARMUP_EPOCHS = 10  # warm up epochs
        self.WARMUP_METHOD = "linear"  # option: 'linear','constant'

        self.MOMENTUM = 0.1
        self.USE_HARD = False  # False  True
        self.TEMP = 0.05


# class Config(DefaultConfig):
#     def __init__(self):
#         super(Config, self).__init__()
#         self.CFG_NAME = 'baseline'
#         self.DATA_DIR = '/nfs/public/datasets/person_reid/Market-1501-v15.09.15'
#         self.PRETRAIN_CHOICE = 'imagenet'
#         self.PRETRAIN_PATH = '/nfs/public/pretrained_models/resnet50-19c8e357.pth'
#         self.COS_LAYER = True
#         self.LOSS_TYPE = 'softmax'
#         self.TEST_WEIGHT = './output/resnet50_185.pth'
#         self.FLIP_FEATS = 'off'
#         self.RERANKING = True
