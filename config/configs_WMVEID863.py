from .default import DefaultConfig



class Config(DefaultConfig):
    """
    MSVR310

    """

    def __init__(self):
        super(Config, self).__init__()
        self.CFG_NAME = 'mm_WMVEID863'
        self.DATASETS_NAMES = 'WMVEID863'
        self.DATA_DIR = '../datasets/WMVEID863'
        self.OUTPUT_DIR = "./output"  # saved model directory
        self.DEVICE_ID = "0"  # GPU IDs, i.e. "0,1,2" for multiple GPUs
        self.INPUT_SIZE = [128, 256]  # HxW

        self.LOG_DIR = "./log/WMVEID863"  # log directory
        self.LOG_PERIOD = 20  # iteration of displaying training log
        self.CHECKPOINT_PERIOD = 5  # saving model period
        self.EVAL_PERIOD = 5  # validation period
        self.MAX_EPOCHS = 150  # max training epochs
        self.DATALOADER_NUM_WORKERS = 1  # local  用1！！！！！！！！！！！！

        self.MODEL_NAME = "resnet50"  # backbone name, option: 'resnet50',  resnet101
        self.LAST_STRIDE = 1  # the stride of the last layer of resnet50
        self.PRETRAIN_CHOICE = 'imagenet'  # 'self'  'imagenet'
        self.PRETRAIN_PATH = '../models/resnet50-19c8e357.pth'  # '../models/resnet50-19c8e357.pth'

        self.BATCH_SIZE = 32  # 64  16  # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        self.NUM_IMG_PER_ID = 8  # 4 N, number of images of per person

        self.LOSS_TYPE = 'triplet+softmax'  # supcontrastive  triplet+softmax+center supcontrastive+softmax
        self.TEST_WEIGHT = './log/msvr/common_GAN_contrast_0.001_g_loss_MLP_w3+1_cls_sv_mse_detach/resnet50_best.pth'  # './log/msvr/common_GAN_contrast_0.1_g_loss/resnet50_best.pth'
        self.FLIP_FEATS = 'off'
        self.HARD_FACTOR = 0.2
        self.RERANKING = False  # True

        self.MARGIN = 0.3  # triplet loss margin

        self.OPTIMIZER = 'AdamW'  # optimizer    Adam
        self.BASE_LR = 0.0001  # base learning rate  3.5e-4  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

        self.STEPS = [40, 80, 100]  # 40, 80, 120     40, 90, 120    30 60 100
        self.GAMMA = 0.1  # decay factor of learning rate
        self.WARMUP_FACTOR = 0.01
        self.WARMUP_EPOCHS = 10  # warm up epochs
        self.WARMUP_METHOD = "linear"  # option: 'linear','constant'

        self.MOMENTUM = 0.1
        self.USE_HARD = False  # False  True
        self.TEMP = 0.05

        self.TEST_IMS_PER_BATCH = 128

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
